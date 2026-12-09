"""Tests for the evaluation-protocol decisions that published comparisons depend on."""

import math

import pytest
import torch

from data import reindex_and_split, split_sequence
from sasrec.evaluate import evaluate, hit_rate_and_ndcg, rank_held_out


def test_split_sorts_by_time_and_keeps_file_order_on_ties():
    # u1's last two interactions share a timestamp. File order (d, then c) must decide
    # which is valid and which is test, not the item id. Users are interleaved in the
    # file, and u2 has too few interactions to split.
    interactions = [
        ("u1", "b", 2),
        ("u2", "x", 5),
        ("u1", "a", 1),
        ("u1", "d", 3),
        ("u2", "y", 6),
        ("u1", "c", 3),
    ]
    split = reindex_and_split(interactions)

    # ids start at 1 (0 is padding) and follow sorted raw ids: a=1 b=2 c=3 d=4 x=5 y=6
    assert split.num_users == 2
    assert split.num_items == 6
    assert split.user_train[1] == [1, 2]
    assert split.user_valid[1] == [4]  # d
    assert split.user_test[1] == [3]  # c
    assert split.user_train_ts[1] == [1, 2]
    assert split.user_valid_ts[1] == [3]
    assert split.user_test_ts[1] == [3]
    assert split.user_train[2] == [5, 6]
    assert split.user_valid[2] == []
    assert split.user_test[2] == []


def test_each_split_holds_out_the_most_recent_items():
    seq = [1, 2, 3, 4, 5]
    assert split_sequence(seq) == ([1, 2, 3], [4], [5])  # train-valid-test, the default
    assert split_sequence(seq, "train-test") == ([1, 2, 3, 4], [], [5])
    assert split_sequence(seq, "train") == ([1, 2, 3, 4, 5], [], [])
    # a history with nothing left to train on after the held-out items goes entirely to training
    assert split_sequence([1, 2], "train-valid-test") == ([1, 2], [], [])
    assert split_sequence([1], "train-test") == ([1], [], [])
    with pytest.raises(ValueError, match="split must be one of"):
        split_sequence(seq, "train-valid")


def test_split_cuts_timestamps_where_it_cuts_items():
    interactions = [("u1", "a", 1), ("u1", "b", 2), ("u1", "c", 3), ("u1", "d", 4)]
    split = reindex_and_split(interactions, "train-test")
    assert split.split == "train-test"
    assert (split.user_train[1], split.user_valid[1], split.user_test[1]) == ([1, 2, 3], [], [4])
    assert (split.user_train_ts[1], split.user_valid_ts[1], split.user_test_ts[1]) == ([1, 2, 3], [], [4])


class FixedScoreModel(torch.nn.Module):
    """A 1-d "model" whose score for item i is exactly item_scores[i - 1]."""

    def __init__(self, item_scores):
        super().__init__()
        weights = torch.tensor([[0.0]] + [[s] for s in item_scores])  # row 0 = padding
        self.item_embedding_table = torch.nn.Embedding.from_pretrained(weights)

    def forward(self, input_seqs):
        return torch.ones(input_seqs.shape[0], input_seqs.shape[1], 1)


def test_evaluate_ranks_against_full_catalog_and_masks_history():
    # One user: train = [1, 2], valid = [3], test = [4]. Items 1-3 outscore everything,
    # so unless the history is masked they push the ground truth down the ranking.
    # Items 5 and 6 are the only unseen items that beat the test item.
    scores = [100, 99, 90, 50, 60, 55, 1, 2, 3, 4, 5, 6]
    model = FixedScoreModel(scores)
    split = dict(user_train={1: [1, 2]}, user_valid={1: [3]}, user_test={1: [4]}, num_users=1)
    kwargs = dict(num_items=len(scores), max_len=5, device=torch.device("cpu"), topk=3)

    with torch.no_grad():
        # valid: train items masked, so item 3 ranks first
        assert evaluate(model, **split, **kwargs, mode="valid") == (1.0, 1.0)
        # test: train and valid items masked, so items 5 and 6 are the only ones above item 4
        hr, ndcg = evaluate(model, **split, **kwargs, mode="test")
        assert hr == 1.0
        assert math.isclose(ndcg, 1 / math.log2(2 + 2))
        # same ranking, but rank 2 falls outside the top 2
        assert evaluate(model, **split, **{**kwargs, "topk": 2}, mode="test") == (0.0, 0.0)


def test_evaluate_scores_a_nan_model_as_a_miss():
    # A model that diverged outputs NaN. Every comparison with NaN is False, so counting
    # "items that score higher" would rank its targets first and report HR@10 = 1.
    model = FixedScoreModel([float("nan")] * 6)
    split = dict(user_train={1: [1, 2]}, user_valid={1: [3]}, user_test={1: [4]}, num_users=1)
    kwargs = dict(num_items=6, max_len=5, device=torch.device("cpu"), topk=3)
    with torch.no_grad():
        assert evaluate(model, **split, **kwargs, mode="valid") == (0.0, 0.0)
        assert evaluate(model, **split, **kwargs, mode="test") == (0.0, 0.0)


def test_evaluate_averages_over_users_with_an_item_to_rank():
    # User 2's history was too short to hold out a validation item, so it is skipped,
    # not counted as a miss: user 1's hit alone makes HR@3 = 1.
    model = FixedScoreModel([100, 99, 90, 50, 60, 55])
    split = dict(user_train={1: [1, 2], 2: [5]}, user_valid={1: [3], 2: []}, user_test={1: [4], 2: []}, num_users=2)
    kwargs = dict(num_items=6, max_len=5, device=torch.device("cpu"), topk=3)
    with torch.no_grad():
        assert evaluate(model, **split, **kwargs, mode="valid") == (1.0, 1.0)
        with pytest.raises(ValueError, match="no user has a valid item"):
            evaluate(model, **{**split, "user_valid": {1: [], 2: []}}, **kwargs, mode="valid")


class RecordingModel(FixedScoreModel):
    """Records the timestamps evaluate() passes in."""

    def forward(self, input_seqs, timestamps=None, query_timestamps=None):
        self.seen = (timestamps, query_timestamps)
        return super().forward(input_seqs)


def test_evaluate_measures_time_from_the_ranked_item_with_time_bias_from_next():
    # --time-bias-from next: each position's query time is the next item's timestamp, and the
    # last position's is the timestamp of the item being ranked (HSTU's ts[i + 1] - ts[j])
    model = RecordingModel([1.0] * 6)
    split = dict(user_train={1: [1, 2]}, user_valid={1: [3]}, user_test={1: [4]}, num_users=1)
    times = dict(user_train_ts={1: [10, 20]}, user_valid_ts={1: [30]}, user_test_ts={1: [40]})
    kwargs = dict(num_items=6, max_len=5, device=torch.device("cpu"), topk=3)
    with torch.no_grad():
        evaluate(model, **split, **times, **kwargs, mode="valid", time_bias_from="next")
        ts, query = model.seen
        assert ts.tolist() == [[0, 0, 10, 20]] and query.tolist() == [[0, 10, 20, 30]]
        evaluate(model, **split, **times, **kwargs, mode="test", time_bias_from="next")
        ts, query = model.seen
        assert ts.tolist() == [[0, 10, 20, 30]] and query.tolist() == [[10, 20, 30, 40]]
        # the default measures from each position's own item
        evaluate(model, **split, **times, **kwargs, mode="test")
        assert model.seen[1] is None


def test_rank_held_out_gives_each_users_rank_and_takes_a_request_time():
    # evaluate() is rank_held_out() averaged. With time_bias_from="next", request_ts replaces
    # the ranked item's timestamp at the last position: a live system knows when the request
    # arrived, not when the user will act on the answer.
    model = RecordingModel([100, 99, 90, 50, 60, 55])
    split = dict(user_train={1: [1, 2], 2: [5]}, user_valid={1: [3], 2: []}, user_test={1: [4], 2: []}, num_users=2)
    times = dict(user_train_ts={1: [10, 20], 2: [5]}, user_valid_ts={1: [30], 2: []}, user_test_ts={1: [40], 2: []})
    kwargs = dict(num_items=6, max_len=5, device=torch.device("cpu"))
    with torch.no_grad():
        ranks = rank_held_out(model, **split, **times, **kwargs, mode="valid", time_bias_from="next")
        assert ranks == {1: 0}  # user 2 has no validation item; item 3 tops user 1's unseen items
        assert model.seen[1].tolist() == [[0, 10, 20, 30]]
        assert hit_rate_and_ndcg(ranks.values(), topk=3) == evaluate(model, **split, **kwargs, mode="valid", topk=3)
        rank_held_out(model, **split, **times, **kwargs, mode="valid", time_bias_from="next", request_ts={1: 25})
        assert model.seen[1].tolist() == [[0, 10, 20, 25]]


def test_hit_rate_and_ndcg_from_ranks():
    # ranks 0 and 2 are in the top 3, rank 3 is not
    hr, ndcg = hit_rate_and_ndcg([0, 2, 3], topk=3)
    assert hr == pytest.approx(2 / 3)
    assert ndcg == pytest.approx((1 / math.log2(2) + 1 / math.log2(4)) / 3)

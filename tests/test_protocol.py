"""Tests for the evaluation-protocol decisions that published comparisons depend on."""

import math

import pytest
import torch

import train_v4
from data import reindex_and_split, split_sequence
from sasrec.evaluate import evaluate

# v4 and v5 are scored by train_v4.py's own copy of evaluate(); v6+ by the shared one
EVALUATES = pytest.mark.parametrize("evaluate", [evaluate, train_v4.evaluate], ids=["sasrec", "train_v4"])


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


@EVALUATES
def test_evaluate_ranks_against_full_catalog_and_masks_history(evaluate):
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


@EVALUATES
def test_evaluate_scores_a_nan_model_as_a_miss(evaluate):
    # A model that diverged outputs NaN. Every comparison with NaN is False, so counting
    # "items that score higher" would rank its targets first and report HR@10 = 1.
    model = FixedScoreModel([float("nan")] * 6)
    split = dict(user_train={1: [1, 2]}, user_valid={1: [3]}, user_test={1: [4]}, num_users=1)
    kwargs = dict(num_items=6, max_len=5, device=torch.device("cpu"), topk=3)
    with torch.no_grad():
        assert evaluate(model, **split, **kwargs, mode="valid") == (0.0, 0.0)
        assert evaluate(model, **split, **kwargs, mode="test") == (0.0, 0.0)


@EVALUATES
def test_evaluate_counts_tied_scores_against_the_model(evaluate):
    # A model that gives every item the same score has learned nothing. Counting only the items
    # that score strictly higher would rank every target first and report HR@10 = 1.
    split = dict(user_train={1: [1, 2]}, user_valid={1: [3]}, user_test={1: [4]}, num_users=1)
    kwargs = dict(num_items=8, max_len=5, device=torch.device("cpu"), topk=3)
    with torch.no_grad():
        assert evaluate(FixedScoreModel([1.0] * 8), **split, **kwargs, mode="test") == (0.0, 0.0)
        # the test item (4) ties with items 5 and 6, so it ranks third: below both, above 7 and 8
        hr, ndcg = evaluate(FixedScoreModel([9, 9, 9, 5, 5, 5, 1, 1]), **split, **kwargs, mode="test")
        assert hr == 1.0
        assert math.isclose(ndcg, 1 / math.log2(2 + 2))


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

    def forward(self, input_seqs, timestamps=None):
        self.seen = timestamps
        return super().forward(input_seqs)


def test_evaluate_passes_the_ranked_items_time_as_now_ts():
    # The model gets the input items' timestamps plus now_ts, the time it predicts at. MovieLens
    # has no request log, so now_ts is the timestamp of the item being ranked.
    model = RecordingModel([1.0] * 6)
    split = dict(user_train={1: [1, 2]}, user_valid={1: [3]}, user_test={1: [4]}, num_users=1)
    times = dict(user_train_ts={1: [10, 20]}, user_valid_ts={1: [30]}, user_test_ts={1: [40]})
    kwargs = dict(num_items=6, max_len=5, device=torch.device("cpu"), topk=3)
    with torch.no_grad():
        evaluate(model, **split, **times, **kwargs, mode="valid")
        assert model.seen.tolist() == [[0, 0, 10, 20, 30]]  # 4 input positions, then the validation item's time
        evaluate(model, **split, **times, **kwargs, mode="test")
        assert model.seen.tolist() == [[0, 10, 20, 30, 40]]  # then the test item's time

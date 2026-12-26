"""Tests for the evaluation-protocol decisions that published comparisons depend on."""

import math

import pytest
import torch

import train_v1
import train_v2
import train_v3
import train_v4
from data import kcore_filter, reindex_and_split, split_sequence
from sasrec.evaluate import demo, evaluate

# v4 and v5 are scored by train_v4.py's own copy of evaluate(); v6+ by the shared one
EVALUATES = pytest.mark.parametrize("evaluate", [evaluate, train_v4.evaluate], ids=["sasrec", "train_v4"])
# v1-v3 each have their own too, which ranks the held-out item against 100 sampled items
SAMPLED_EVALUATES = pytest.mark.parametrize(
    "evaluate", [train_v1.evaluate, train_v2.evaluate, train_v3.evaluate], ids=["train_v1", "train_v2", "train_v3"]
)
EVERY_EVALUATE = pytest.mark.parametrize(
    "evaluate",
    [evaluate, train_v4.evaluate, train_v1.evaluate, train_v2.evaluate, train_v3.evaluate],
    ids=["sasrec", "train_v4", "train_v1", "train_v2", "train_v3"],
)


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


def test_kcore_filter_repeats_until_every_user_and_item_has_k_interactions():
    # Dropping item x (1 interaction) leaves u1 with one, so u1 goes; that leaves item a with one, so
    # a goes too. A single pass would stop after x.
    interactions = [("u1", "a", 1), ("u1", "x", 2), ("u2", "a", 3), ("u2", "b", 4), ("u2", "c", 5)]
    interactions += [("u3", "b", 6), ("u3", "c", 7)]
    assert kcore_filter(interactions, k=2) == [("u2", "b", 4), ("u2", "c", 5), ("u3", "b", 6), ("u3", "c", 7)]
    assert kcore_filter(interactions, k=1) == interactions
    assert kcore_filter(interactions, k=3) == []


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


class InputRecordingModel(FixedScoreModel):
    """Records every batch of item IDs evaluate() passes in."""

    def __init__(self, item_scores):
        super().__init__(item_scores)
        self.inputs = []

    def forward(self, input_seqs, timestamps=None):
        self.inputs.extend(input_seqs.tolist())
        return super().forward(input_seqs)


@EVERY_EVALUATE
def test_evaluate_reads_the_history_before_the_ranked_item_and_never_the_item(evaluate):
    # Validation reads the training items and ranks the validation item. Test reads training +
    # validation and ranks the test item. Reading more would leak the answer; reading less would
    # test a shorter history than the one the model is deployed on. A history longer than the
    # window (max_len - 1 = 4 items) keeps its newest items.
    split = dict(
        user_train={1: [1, 2], 2: [3, 4, 5, 6, 7, 8]}, user_valid={1: [9], 2: [10]}, user_test={1: [11], 2: [12]}
    )
    kwargs = dict(num_users=2, num_items=20, max_len=5, device=torch.device("cpu"), topk=3)
    with torch.no_grad():
        model = InputRecordingModel([1.0] * 20)
        evaluate(model, **split, **kwargs, mode="valid")
        assert sorted(model.inputs) == [[0, 0, 1, 2], [5, 6, 7, 8]]
        model = InputRecordingModel([1.0] * 20)
        evaluate(model, **split, **kwargs, mode="test")
        assert sorted(model.inputs) == [[0, 1, 2, 9], [6, 7, 8, 10]]


@EVALUATES
def test_evaluate_masks_each_users_own_history_in_every_batch(evaluate):
    # With one user per batch, the second batch must mask the second user's history, not the first's.
    # Items 4 and 5 outscore everything: masked for user 2, whose history they are, they leave item 6
    # on top. For user 1 they stay, and push item 3 out of the top 1.
    model = FixedScoreModel([10, 10, 5, 100, 100, 50, 1, 1])
    split = dict(user_train={1: [1, 2], 2: [4, 5]}, user_valid={1: [3], 2: [6]}, user_test={1: [7], 2: [8]})
    kwargs = dict(num_users=2, num_items=8, max_len=5, device=torch.device("cpu"), topk=1)
    with torch.no_grad():
        assert evaluate(model, **split, **kwargs, mode="valid", eval_batch_size=1) == (0.5, 0.5)
        assert evaluate(model, **split, **kwargs, mode="valid", eval_batch_size=2) == (0.5, 0.5)


def test_evaluate_with_l2_norm_ranks_by_cosine_similarity():
    # In one dimension every positive item has cosine similarity 1 with the output, so the items tie
    # and the target counts as a miss. By dot product item 3 has the top score.
    model = FixedScoreModel([1, 2, 9, 3, 4, 5])
    split = dict(user_train={1: [1, 2]}, user_valid={1: [3]}, user_test={1: [4]}, num_users=1)
    kwargs = dict(num_items=6, max_len=5, device=torch.device("cpu"), topk=3, mode="valid")
    with torch.no_grad():
        assert evaluate(model, **split, **kwargs) == (1.0, 1.0)
        assert evaluate(model, **split, **kwargs, l2_norm=True) == (0.0, 0.0)


@SAMPLED_EVALUATES
def test_sampled_evaluate_draws_only_unseen_items_and_ranks_the_right_item(evaluate):
    # One user: train = items 1-8, valid = [9], test = [10]; items 11 and 12 are the only others.
    # The history outscores everything, so a seen item drawn as a negative would push the target down.
    # Validation ranks item 9 (above 10, 11 and 12: a hit). Test ranks item 10, which every unseen item
    # outscores (a miss); ranking the validation item there by mistake would be a hit.
    model = FixedScoreModel([100] * 8 + [50, 0.5, 1, 1])
    split = dict(user_train={1: list(range(1, 9))}, user_valid={1: [9]}, user_test={1: [10]}, num_users=1)
    kwargs = dict(num_items=12, max_len=5, device=torch.device("cpu"), topk=3)
    with torch.no_grad():
        assert evaluate(model, **split, **kwargs, mode="valid") == (1.0, 1.0)
        assert evaluate(model, **split, **kwargs, mode="test") == (0.0, 0.0)


@SAMPLED_EVALUATES
def test_sampled_evaluate_counts_tied_scores_against_the_model(evaluate):
    # as test_evaluate_counts_tied_scores_against_the_model, for the 100 sampled items of v1-v3
    split = dict(user_train={1: [1, 2]}, user_valid={1: [3]}, user_test={1: [4]}, num_users=1)
    kwargs = dict(num_items=8, max_len=5, device=torch.device("cpu"), topk=10)
    with torch.no_grad():
        assert evaluate(FixedScoreModel([1.0] * 8), **split, **kwargs, mode="valid") == (0.0, 0.0)
        assert evaluate(FixedScoreModel([float("nan")] * 8), **split, **kwargs, mode="test") == (0.0, 0.0)


def test_evaluate_keeps_the_newest_timestamps_of_a_long_history():
    # as the items: a history longer than the window (max_len - 1 = 4) keeps its last 4 timestamps
    model = RecordingModel([1.0] * 12)
    split = dict(user_train={1: [1, 2, 3, 4, 5, 6]}, user_valid={1: [7]}, user_test={1: [8]}, num_users=1)
    times = dict(user_train_ts={1: [10, 20, 30, 40, 50, 60]}, user_valid_ts={1: [70]}, user_test_ts={1: [80]})
    kwargs = dict(num_items=12, max_len=5, device=torch.device("cpu"), topk=3)
    with torch.no_grad():
        evaluate(model, **split, **times, **kwargs, mode="valid")
        assert model.seen.tolist() == [[30, 40, 50, 60, 70]]
        evaluate(model, **split, **times, **kwargs, mode="test")
        assert model.seen.tolist() == [[40, 50, 60, 70, 80]]


@pytest.mark.parametrize(
    "demo",
    [demo, train_v4.demo, train_v1.demo, train_v2.demo, train_v3.demo],
    ids=["sasrec", "train_v4", "train_v1", "train_v2", "train_v3"],
)
def test_demo_lists_the_top_items_the_user_has_not_seen(demo, capsys):
    # the history (items 1-3) outscores everything and must not be listed; item 4 is the test item
    model = FixedScoreModel([100, 99, 90, 50, 60, 55, 1, 2, 3, 4, 5, 6])
    demo(1, model, {1: [1, 2]}, {1: [3]}, {1: [4]}, 12, 5, torch.device("cpu"), titles={2: "Heat"})
    out = capsys.readouterr().out
    assert "Recent history:  item_1, Heat, item_3" in out
    assert "Ground truth:    item_4" in out
    assert "1. item_5\n       2. item_6\n       3. item_4 <- hit\n" in out

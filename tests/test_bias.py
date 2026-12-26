"""Tests for the relative attention bias (sasrec/model/bias.py), shared by v7's SASRec and v8+'s HSTU."""

import math

import pytest
import torch

from sasrec.model import HSTU, SASRec
from sasrec.model.bias import (
    RelativeAttentionBias,
    bucket_log_time,
    bucket_time,
    time_gaps,
)

DAY = 86_400


def test_log128_time_keeps_long_gaps_apart():
    # the examples in CURRICULUM v7, and a few more
    gaps = torch.tensor([60, 3_600, DAY, 30 * DAY, 365 * DAY, 20 * 365 * DAY])
    assert bucket_log_time(gaps).tolist() == [13, 27, 37, 49, 57, 67]
    assert bucket_log_time(torch.tensor([0, 1, -5])).tolist() == [0, 0, 0]  # 0 s, 1 s and future keys share 0


def test_log128_is_floor_of_ln_gap_over_0_301():
    # the bucket formula of HSTU's time bias (Zhai et al. 2024), one gap at a time in plain Python
    gaps = torch.randint(0, 10**10, (2_000,))
    by_hand = [min(128, int(math.log(max(gap, 1)) / 0.301)) for gap in gaps.tolist()]
    got = bucket_log_time(gaps).tolist()
    # the module works in float32 and Python in float64, so a gap whose ln(gap) / 0.301 is almost a
    # whole number may land one bucket apart
    assert all(abs(g - h) <= 1 for g, h in zip(got, by_hand))
    assert sum(g != h for g, h in zip(got, by_hand)) <= 5


def test_per_distance_learns_one_value_per_distance():
    bias = RelativeAttentionBias(max_seq_len=9, num_heads=2, position_bias="per-distance", time_bias="none")
    # 8 positions: distances 0..7, one row each
    assert bias.position_table.num_embeddings == 8
    distances = torch.arange(8).unsqueeze(1) - torch.arange(8).unsqueeze(0)
    assert torch.equal(bias.position_buckets, distances.clamp(min=0))


def test_bias_is_one_position_value_plus_one_time_value_per_pair():
    # HSTU's relative attention bias (Zhai et al. 2024): for query position i and an earlier key j,
    #     bias[i, j] = position_value[i - j] + time_value[bucket(ts[i + 1] - ts[j])]
    # Here that is computed one pair at a time and compared with the module.
    torch.manual_seed(0)
    N = 8
    bias = RelativeAttentionBias(
        max_seq_len=N + 1, num_heads=4, position_bias="per-distance", time_bias="log128", per_head=False
    )
    with torch.no_grad():
        bias.position_table.weight.normal_()
        bias.time_table.weight.normal_()
    timestamps = torch.cumsum(torch.randint(0, 10**6, (3, N + 1)), dim=1)  # N items' times, then now_ts
    with torch.no_grad():
        got = bias(N, bucket_time(time_gaps(timestamps), "log128"))[:, 0]  # one value shared by all heads

    position_value = bias.position_table.weight[:, 0]
    time_value = bias.time_table.weight[:, 0]
    for user in range(3):
        for i in range(N):
            for j in range(i + 1):  # the keys position i may attend to: itself and earlier items
                gap = timestamps[user, i + 1] - timestamps[user, j]  # from position i's "now" back to item j
                bucket = bucket_log_time(gap)  # the formula itself is checked in the test above
                expected = position_value[i - j] + time_value[bucket]
                assert torch.isclose(got[user, i, j], expected)


def test_bias_shapes_per_head_and_shared():
    timestamps = torch.cumsum(torch.randint(0, 1000, (2, 9)), dim=1)  # 8 items' times, then now_ts
    buckets = bucket_time(time_gaps(timestamps), "log128")
    per_head = RelativeAttentionBias(max_seq_len=9, num_heads=4)
    shared = RelativeAttentionBias(max_seq_len=9, num_heads=4, per_head=False)
    assert per_head(8, buckets).shape == (2, 4, 8, 8)
    assert shared(8, buckets).shape == (2, 1, 8, 8)
    assert per_head(8).shape == (1, 4, 8, 8)  # position bias only when there are no timestamps
    with pytest.raises(ValueError):
        RelativeAttentionBias(max_seq_len=9, num_heads=4, position_bias="bucket32")  # not a layout this module has


@pytest.mark.parametrize(
    "model, get_bias",
    [
        (
            lambda: SASRec(
                30, 200, 0.0, 16, num_blocks=1, num_heads=2, abs_pos_emb=False, rel_pos_bias="per-distance"
            ),
            lambda m: m.relative_bias,
        ),
        (lambda: HSTU(30, 200, 0.0, 16, num_blocks=1, num_heads=2), lambda m: m.hstu_layers[0].relative_bias),
    ],
)
def test_models_bucket_positions_once_up_front(model, get_bias):
    bias = get_bias(model())
    assert bias.position_buckets.shape == (199, 199)  # max_len 200: 199 positions, distances up to 198
    assert bias.position_buckets.max() == bias.position_table.num_embeddings - 1
    assert "position_buckets" not in "".join(model().state_dict())  # rebuilt on load, so checkpoints don't change


def test_time_gaps_measure_back_from_each_positions_now():
    # three items at 10, 20 and 40, and now_ts = 70. Position i's "now" is the next timestamp,
    # so row i holds ts[i + 1] - ts[j]. Above the diagonal are future keys, which attention masks.
    ts = torch.tensor([[10, 20, 40, 70]])
    assert time_gaps(ts).tolist() == [[[10, 0, -20], [30, 20, 0], [60, 50, 30]]]


@pytest.mark.parametrize(
    "model",
    [
        lambda: SASRec(30, 9, 0.0, 16, num_blocks=2, num_heads=2, rel_pos_bias="per-distance", rel_time_bias="log128"),
        lambda: HSTU(30, 9, 0.0, 16, num_blocks=2, num_heads=2),
    ],
)
def test_now_ts_reaches_only_the_last_position_and_later_items_stay_hidden(model):
    torch.manual_seed(0)
    m = model().eval()
    for p in m.parameters():
        p.data.normal_(0, 0.5)
    items = torch.randint(1, 31, (2, 8))
    ts = torch.cumsum(torch.randint(1, 100_000, (2, 9)), dim=1)  # 8 items' times, then now_ts
    with torch.no_grad():
        out = m(items, ts)
        # a request 3 weeks later instead: only the last position, which predicts at now_ts, changes
        later = ts.clone()
        later[:, -1] += 21 * 86_400
        assert not torch.allclose(out[:, -1], m(items, later)[:, -1])
        assert torch.allclose(out[:, :-1], m(items, later)[:, :-1], atol=1e-6)
        # each position reads the next item's time, but a later item's identity still can't reach it
        changed = items.clone()
        changed[:, -1] = items[:, -1] % 30 + 1
        assert torch.allclose(out[:, :-1], m(changed, ts)[:, :-1], atol=1e-6)


def test_each_model_builds_its_own_bias_layout():
    # v7 (SASRec): one bias for the whole model, with a value per head. v8+ (HSTU): one bias per
    # layer, shared by that layer's heads.
    size = dict(dropout_rate=0.0, embedding_dim=16, num_blocks=3, num_heads=2)
    sasrec = SASRec(30, 9, **size, rel_pos_bias="per-distance", rel_time_bias="log128")
    assert sasrec.relative_bias.position_table.weight.shape == (8, 2)  # 8 distances x 2 heads
    assert sasrec.relative_bias.time_table.weight.shape == (129, 2)
    assert sum(isinstance(m, RelativeAttentionBias) for m in sasrec.modules()) == 1
    hstu = HSTU(30, 9, **size)
    biases = [layer.relative_bias for layer in hstu.hstu_layers]
    assert len({id(bias) for bias in biases}) == 3  # a separate one in every layer
    assert all(bias.position_table.weight.shape == (8, 1) for bias in biases)
    assert all(bias.time_table.weight.shape == (129, 1) for bias in biases)

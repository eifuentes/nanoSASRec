"""Tests for the relative attention bias (sasrec/model/bias.py), shared by v7's SASRec and v8+'s HSTU."""

import pytest
import torch
import torch.nn.functional as F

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


def test_log128_matches_hstu_bucketization():
    # HSTU's time bucketing (Zhai et al. 2024), written out
    def reference(x):
        return torch.clamp((torch.log(torch.abs(x).clamp(min=1)) / 0.301).long(), min=0, max=128)

    gaps = torch.randint(0, 10**10, (5_000,))
    assert torch.equal(bucket_log_time(gaps), reference(gaps))


def test_per_distance_learns_one_value_per_distance_with_a_spillover_row():
    bias = RelativeAttentionBias(max_seq_len=9, num_heads=2, position_bias="per-distance", time_bias="none")
    # 8 positions: distances 0..7, one row each
    assert bias.position_table.num_embeddings == 8
    distances = torch.arange(8).unsqueeze(1) - torch.arange(8).unsqueeze(0)
    assert torch.equal(bias.position_buckets, distances.clamp(min=0))


def _reference_relative_bias(pos_w, ts_w, all_timestamps):
    """HSTU's relative position and time bias (Zhai et al. 2024), written out as a reference."""
    B = all_timestamps.size(0)
    N = all_timestamps.size(1)
    t = F.pad(pos_w[: 2 * N - 1], [0, N]).repeat(N)
    t = t[..., :-N].reshape(1, N, 3 * N - 2)
    r = (2 * N - 1) // 2
    ext_timestamps = torch.cat([all_timestamps, all_timestamps[:, N - 1 : N]], dim=1)
    bucketed_timestamps = torch.clamp(
        (
            torch.log(torch.abs(ext_timestamps[:, 1:].unsqueeze(2) - ext_timestamps[:, :-1].unsqueeze(1)).clamp(min=1))
            / 0.301
        ).long(),
        min=0,
        max=128,
    ).detach()
    rel_pos_bias = t[:, :, r:-r]
    rel_ts_bias = torch.index_select(ts_w, dim=0, index=bucketed_timestamps.view(-1)).view(B, N, N)
    return rel_pos_bias + rel_ts_bias


def test_per_distance_and_log128_reproduce_hstus_bias():
    # HSTU's position bias is a vector of 2N - 1 values indexed by j - i; on the causal side
    # (i >= j) that's one value per distance d = i - j, stored at w[N - 1 - d].
    torch.manual_seed(0)
    N = 8
    pos_w, ts_w = torch.randn(2 * N - 1), torch.randn(129)
    timestamps = torch.cumsum(torch.randint(0, 10**6, (3, N)), dim=1)

    ours = RelativeAttentionBias(
        max_seq_len=N + 1, num_heads=4, position_bias="per-distance", time_bias="log128", per_head=False
    )
    with torch.no_grad():
        ours.position_table.weight[:, 0] = pos_w[N - 1 - torch.arange(N)]
        ours.time_table.weight[:, 0] = ts_w
    # HSTU measures each gap from the item being predicted, ts[i + 1] - ts[j], as time_gaps() does.
    # The reference has no time after the last item, so it repeats the last timestamp as "now".
    with_now = torch.cat([timestamps, timestamps[:, -1:]], dim=1)
    with torch.no_grad():
        got = ours(N, bucket_time(time_gaps(with_now), "log128"))[:, 0]  # one value shared by all heads
    expected = _reference_relative_bias(pos_w, ts_w, timestamps)
    causal = torch.tril(torch.ones(N, N, dtype=torch.bool))
    assert torch.allclose(got[:, causal], expected[:, causal])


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

"""Tests for the relative attention bias (sasrec/model/bias.py), shared by v7's SASRec and v8+'s HSTU."""

import pytest
import torch
import torch.nn.functional as F

from sasrec.model import HSTU, SASRec
from sasrec.model.bias import (
    RelativeAttentionBias,
    bucket_log_time,
    bucket_relative_positions,
    bucket_temporal_distances,
    bucket_time,
)

DAY = 86_400


def test_position_buckets_are_exact_up_to_15_then_log_spaced():
    distances = torch.arange(199)
    buckets = bucket_relative_positions(distances, max_distance=198)
    assert torch.equal(buckets[:16], torch.arange(16))  # distances 0-15 get their own bucket
    assert torch.all(buckets[1:] >= buckets[:-1])  # never decreasing
    assert buckets[16] == 16 and buckets[-1] == 31  # log buckets span 16..31
    assert bucket_relative_positions(torch.tensor([-3]), max_distance=198) == 0  # future keys clamp to 0


def test_bucket32_time_covers_seconds_to_about_two_weeks():
    seconds = torch.tensor([0, 1, 15, 60, 3_600, DAY, 13 * DAY, 15 * DAY, 365 * DAY])
    buckets = bucket_temporal_distances(seconds).tolist()
    assert buckets[:3] == [0, 1, 15]  # gaps under 16 seconds get their own bucket
    assert buckets == sorted(buckets)
    # The cap is set to 30 days, but rounding down means the last bucket starts at ~14.2 days
    assert buckets[-3] == 30
    assert buckets[-2] == buckets[-1] == 31


def test_log128_time_keeps_long_gaps_apart():
    # the table in issue #37
    gaps = torch.tensor([60, 3_600, DAY, 30 * DAY, 365 * DAY, 20 * 365 * DAY])
    assert bucket_log_time(gaps).tolist() == [13, 27, 37, 49, 57, 67]
    assert bucket_log_time(torch.tensor([0, 1, -5])).tolist() == [0, 0, 0]  # 0 s, 1 s and future keys share 0


def test_log128_matches_metas_bucketization():
    # generative-recommenders, research/modeling/sequential/hstu.py: the lambda HSTU passes to its bias module
    def meta(x):
        return torch.clamp((torch.log(torch.abs(x).clamp(min=1)) / 0.301).long(), min=0, max=128)

    gaps = torch.randint(0, 10**10, (5_000,))
    assert torch.equal(bucket_log_time(gaps), meta(gaps))


def test_per_distance_learns_one_value_per_distance_with_a_spillover_row():
    bias = RelativeAttentionBias(max_seq_len=9, num_heads=2, position_bias="per-distance", time_bias="none")
    # 8 positions: distances 0..7, one row each
    assert bias.position_table.num_embeddings == 8
    distances = torch.arange(8).unsqueeze(1) - torch.arange(8).unsqueeze(0)
    assert torch.equal(bias.position_buckets, distances.clamp(min=0))


def _meta_relative_bias(pos_w, ts_w, all_timestamps):
    """Meta's RelativeBucketedTimeAndPositionBasedBias.forward, copied from research/modeling/sequential/hstu.py."""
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


def test_per_distance_and_log128_reproduce_metas_bias():
    # Meta's position bias is a vector of 2N - 1 values indexed by j - i; on the causal side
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
    # Meta measures each gap from the item being predicted, ts[i + 1] - ts[j]. Feed ours the same gaps
    # here; the models themselves use ts[i] - ts[j] on purpose (bias.py).
    ext = torch.cat([timestamps, timestamps[:, -1:]], dim=1)
    next_item_gaps = ext[:, 1:].unsqueeze(2) - ext[:, :-1].unsqueeze(1)
    with torch.no_grad():
        got = ours(N, bucket_time(next_item_gaps, "log128"))[:, 0]  # one value shared by all heads
    expected = _meta_relative_bias(pos_w, ts_w, timestamps)
    causal = torch.tril(torch.ones(N, N, dtype=torch.bool))
    assert torch.allclose(got[:, causal], expected[:, causal])


def test_bias_shapes_per_head_and_shared():
    timestamps = torch.cumsum(torch.randint(0, 1000, (2, 8)), dim=1)
    buckets = bucket_time(timestamps.unsqueeze(2) - timestamps.unsqueeze(1), "bucket32")
    per_head = RelativeAttentionBias(max_seq_len=9, num_heads=4)
    shared = RelativeAttentionBias(max_seq_len=9, num_heads=4, per_head=False)
    assert per_head(8, buckets).shape == (2, 4, 8, 8)
    assert shared(8, buckets).shape == (2, 1, 8, 8)
    assert per_head(8).shape == (1, 4, 8, 8)  # position bias only when there are no timestamps
    with pytest.raises(ValueError):
        RelativeAttentionBias(max_seq_len=9, num_heads=4, position_bias="t5")


@pytest.mark.parametrize(
    "model, get_bias",
    [
        (
            lambda: SASRec(30, 200, 0.0, 16, num_blocks=1, num_heads=2, abs_pos_emb=False, rel_pos_bias="bucket32"),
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

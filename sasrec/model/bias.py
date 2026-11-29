"""
bias.py - relative attention bias for nanoSASRec v7+ (SASRec in v7, HSTU in v8+)

Instead of telling the model which slot an item sits in, a relative bias adds a learned number
to each attention score based on how far apart the query and key items are: in steps
(position) and in seconds (time). Each kind has its own option:

    position ("--rel-pos-bias")
        bucket32      32 buckets: distances 0-15 exact, then 16 log-spaced buckets up to the
                      longest distance (T5's layout, Raffel et al. 2020)
        per-distance  one learned value per distance, 0 to max_seq_len - 2 (Meta's HSTU code)
    time ("--rel-time-bias")
        bucket32      32 buckets: gaps of 0-15 seconds exact, then 16 log-spaced buckets toward
                      a 30-day cap (T5's layout applied to seconds)
        log128        129 log-spaced buckets, each about 1.35x wider than the one before, with
                      no practical cap (Meta's HSTU code)

The time gap is measured from the query's own item: ts[i] - ts[j]. Meta's code measures it from
the item being predicted, ts[i + 1] - ts[j], which at test time reads the test item's own
timestamp. nanoSASRec keeps that out on purpose (CURRICULUM v8).

References:
    - Raffel et al., 2020 (arxiv: 1910.10683) - T5 relative position bias
    - Zhai et al., ICML 2024 (arxiv: 2402.17152) - HSTU relative attention bias (position + time)
"""

import math
from typing import Literal, Optional

import torch
import torch.nn as nn

PositionBias = Literal["none", "bucket32", "per-distance"]
TimeBias = Literal["none", "bucket32", "log128"]
POSITION_BIASES = ("none", "bucket32", "per-distance")
TIME_BIASES = ("none", "bucket32", "log128")

# bucket32: half the buckets are exact (distances 0-15, or gaps of 0-15 seconds), the other half
# log-spaced. Both numbers come from T5, a language model; no recommendation paper we know of tuned them.
NUM_BIAS_BUCKETS = 32
# Time gaps are in seconds. The log buckets stretch toward this cap, but because bucket
# indices round down, the last bucket starts at about 14.2 days, not 30.
MAX_TIME_GAP = 86400 * 30
# log128: bucket = floor(ln(gap) / 0.301), so each bucket is e**0.301 ≈ 1.35x wider than the one
# before. 0.301 and 128 are the values in Meta's HSTU code. On ML-20M about 66 buckets get used.
NUM_LOG_TIME_BUCKETS = 128
LOG_TIME_BUCKET_WIDTH = 0.301


def bucket_relative_positions(
    relative_positions: torch.Tensor, max_distance: int, num_buckets: int = NUM_BIAS_BUCKETS
) -> torch.Tensor:
    """Convert relative position distances to bucket indices (bucket32).

    First half of buckets are linear (one per distance for fine-grained recency).
    Second half are logarithmically spaced (coarse for distant items), up to
    max_distance, the largest distance the model will see (max_seq_len - 2).
    """
    # with num_buckets=32, this is 16.
    # Distances 0-15 each get their own dedicated bucket.
    # Distance 0 → bucket 0, distance 1 → bucket 1, ..., distance 15 → bucket 15
    max_exact = num_buckets // 2
    # guard for short sequences where max_distance is less than max_exact
    max_distance = max(max_distance, max_exact + 1)
    # only care about non-negative distances (causal: i attends to j where j <= i)
    # negative distances mean "future positions" which causal masking blocks anyway.
    # clamp them to 0 so we don't get negative indices or log-of-negative errors.
    # example: the matrix [[0,-1,-2],[1,0,-1],[2,1,0]] becomes [[0,0,0],[1,0,0],[2,1,0]]
    relative_positions = relative_positions.clamp(min=0)
    # small distances: linear bucket (one per distance)
    # create boolean mask.
    # True wherever the distance is small enough for a linear bucket.
    is_small = relative_positions < max_exact
    # avoid log(0) in the computation even though torch.where won't select it
    safe_positions = relative_positions.clamp(min=1)
    # large distances: logarithmic bucket
    log_buckets = (
        max_exact
        + (  # offset past the linear buckets
            # normalize distances relative to where the log region starts
            # then applies a log transform
            torch.log(safe_positions.float() / max_exact)
            # normalize so that max_distance maps to 1.0
            / math.log(max_distance / max_exact)
            # scale to fill the remaining N buckets
            * (num_buckets - max_exact)
        ).long()
    )
    # caps at num_buckets - 1 (the last valid bucket index)
    log_buckets = log_buckets.clamp(max=num_buckets - 1)
    # selects linear where small, log where large
    buckets = torch.where(is_small, relative_positions, log_buckets)
    return buckets


def bucket_temporal_distances(
    relative_timestamps: torch.Tensor, num_buckets: int = NUM_BIAS_BUCKETS, max_timedelta: int = MAX_TIME_GAP
) -> torch.Tensor:
    """Convert relative timestamp timedeltas (seconds) to bucket indices (bucket32).

    First half of buckets are linear (one per timedelta for fine-grained recency).
    Second half are logarithmically spaced (coarse for larger timedeltas). Every gap
    from about 14 days up (see MAX_TIME_GAP) shares the last bucket.
    """
    # with num_buckets=32, this is 16.
    # Gaps of 0-15 seconds each get their own dedicated bucket.
    # 0 s → bucket 0, 1 s → bucket 1, ..., 15 s → bucket 15
    max_exact = num_buckets // 2
    # only care about non-negative timedeltas (causal: i attends to j where j <= i)
    # negative timedeltas mean "future timestamps" which causal masking blocks anyway.
    # clamp them to 0 so we don't get negative indices or log-of-negative errors.
    relative_timedelta = relative_timestamps.clamp(min=0)
    # small timedeltas: linear bucket (one per timedelta)
    is_small = relative_timedelta < max_exact
    # avoid log(0) in the computation even though torch.where won't select it
    safe_positions = relative_timedelta.clamp(min=1)
    # large timedeltas: logarithmic bucket
    log_buckets = (
        max_exact
        + (  # offset past the linear buckets
            torch.log(safe_positions.float() / max_exact)
            # normalize so that max_timedelta maps to 1.0
            / math.log(max_timedelta / max_exact)
            # scale to fill the remaining N buckets
            * (num_buckets - max_exact)
        ).long()
    )
    # caps at num_buckets - 1 (the last valid bucket index)
    log_buckets = log_buckets.clamp(max=num_buckets - 1)
    # selects linear where small, log where large
    buckets = torch.where(is_small, relative_timedelta, log_buckets)
    return buckets


def bucket_log_time(relative_timestamps: torch.Tensor, num_buckets: int = NUM_LOG_TIME_BUCKETS) -> torch.Tensor:
    """Convert time gaps (seconds) to log128 bucket indices: floor(ln(gap) / 0.301).

    Gaps of 0 and 1 second share bucket 0. 1 minute is bucket 13, 1 hour 27, 1 day 37,
    30 days 49, 1 year 57 and 20 years 67, so long gaps stay apart instead of sharing
    one capped bucket. Indices are clamped to num_buckets, so the table has num_buckets + 1 rows.
    """
    # clamp(min=1) maps 0 s and negative (future, masked anyway) gaps to bucket 0, avoiding log(0)
    buckets = torch.log(relative_timestamps.clamp(min=1).float()) / LOG_TIME_BUCKET_WIDTH
    return buckets.long().clamp(min=0, max=num_buckets)


def bucket_time(relative_timestamps: torch.Tensor, time_bias: TimeBias) -> torch.Tensor:
    """Bucket time gaps with the chosen layout. Models call this once and share it across blocks."""
    if time_bias == "bucket32":
        return bucket_temporal_distances(relative_timestamps)
    if time_bias == "log128":
        return bucket_log_time(relative_timestamps)
    raise ValueError(f"no time buckets for time_bias={time_bias!r}")


def time_gaps(timestamps: torch.Tensor) -> torch.Tensor:
    """Pairwise time gaps ts[i] - ts[j] in seconds, from each query item i back to each key item j.

    Unlike positional distances (the same for every user), time gaps are per user,
    so the shape is (batch_size, seq_len, seq_len), not (seq_len, seq_len).
    """
    return timestamps.unsqueeze(2) - timestamps.unsqueeze(1)


class RelativeAttentionBias(nn.Module):
    """Learned relative position and/or time bias, added to the attention scores.

    per_head=True learns a separate value for every attention head, as nanoSASRec's v7 does.
    per_head=False learns one value shared by all heads, as Meta's HSTU code does.
    """

    def __init__(
        self,
        max_seq_len: int,
        num_heads: int,
        position_bias: PositionBias = "bucket32",
        time_bias: TimeBias = "bucket32",
        per_head: bool = True,
    ):

        super().__init__()

        if position_bias not in POSITION_BIASES:
            raise ValueError(f"position_bias must be one of {POSITION_BIASES}, got {position_bias!r}")
        if time_bias not in TIME_BIASES:
            raise ValueError(f"time_bias must be one of {TIME_BIASES}, got {time_bias!r}")
        self.position_bias = position_bias
        self.time_bias = time_bias
        # one column per head, or a single column broadcast over every head
        bias_dim = num_heads if per_head else 1

        # models see max_seq_len - 1 positions (the shifted input/target split drops one),
        # so the farthest a key can be from its query is max_seq_len - 2 steps
        max_distance = max_seq_len - 2
        if position_bias == "bucket32":
            self.position_table = nn.Embedding(num_embeddings=NUM_BIAS_BUCKETS, embedding_dim=bias_dim)
        elif position_bias == "per-distance":
            # one row per distance 0..max_distance. Distances are clamped to max_distance, so the
            # last row also covers "this far back or further" if a longer sequence ever shows up.
            self.position_table = nn.Embedding(num_embeddings=max_distance + 1, embedding_dim=bias_dim)
        if time_bias == "bucket32":
            # learns how time gaps between interactions affect attention. Items consumed minutes
            # apart (same session) get a different bias than items months apart (behavior drift).
            self.time_table = nn.Embedding(num_embeddings=NUM_BIAS_BUCKETS, embedding_dim=bias_dim)
        elif time_bias == "log128":
            self.time_table = nn.Embedding(num_embeddings=NUM_LOG_TIME_BUCKETS + 1, embedding_dim=bias_dim)

        if position_bias != "none":
            # Bucket the distance between every query and key position once, here, rather than
            # in every forward pass. Distance i - j counts how many steps back key j is from query i.
            # persistent=False keeps it out of saved checkpoints, since it can always be rebuilt.
            positions = torch.arange(max_seq_len - 1)
            distances = positions.unsqueeze(1) - positions.unsqueeze(0)  # (max_seq_len - 1, max_seq_len - 1)
            if position_bias == "bucket32":
                buckets = bucket_relative_positions(distances, max_distance, NUM_BIAS_BUCKETS)
            else:
                # negative distances are future keys, masked anyway; clamp them to row 0
                buckets = distances.clamp(min=0, max=max_distance)
            self.register_buffer("position_buckets", buckets, persistent=False)

    def forward(self, seq_len: int, time_buckets: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        """Bias for every (query, key) pair.

        Args:
            seq_len: number of positions in the batch
            time_buckets: (batch_size, seq_len, seq_len) bucketed time gaps from bucket_time(), or None

        Returns:
            (1 or batch_size, num_heads or 1, seq_len, seq_len), broadcastable to the attention
            scores, or None when both biases are off
        """
        bias = None
        if self.position_bias != "none":
            # every (query, key) distance was bucketed once in __init__, so just slice
            buckets = self.position_buckets[:seq_len, :seq_len]  # (seq_len, seq_len)
            # (seq_len, seq_len, bias_dim) -> (1, bias_dim, seq_len, seq_len) to broadcast over the batch
            bias = self.position_table(buckets).permute(2, 0, 1).unsqueeze(0)
        if self.time_bias != "none" and time_buckets is not None:
            # (batch_size, seq_len, seq_len, bias_dim) -> (batch_size, bias_dim, seq_len, seq_len)
            # NOTE: one bias per user, because each user has different timestamps
            time = self.time_table(time_buckets).permute(0, 3, 1, 2)
            bias = time if bias is None else bias + time  # broadcast: (1,h,s,s) + (b,h,s,s)
        return bias

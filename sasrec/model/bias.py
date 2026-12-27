"""
bias.py - relative attention bias for nanoSASRec v7+ (SASRec in v7, HSTU in v8+)

An absolute position embedding tells the model which position an item sits in. A relative bias
adds a learned number to each attention score, read from how far back the key item is: in steps
from the query (position) and in seconds from the query's "now" (time, explained below). Both use
HSTU's layouts (Zhai et al. 2024), and each can be turned off with "none" (a dataset without
timestamps has no time bias):

    position ("--rel-pos-bias")
        per-distance  one learned value per distance, 0 to max_seq_len - 2
    time ("--rel-time-bias")
        log128        129 log-spaced buckets, each about 1.35x wider than the one before, with
                      no practical cap

T5 (Raffel et al. 2020) buckets distances instead: in its causal form, 16 exact buckets, then
16 log-spaced. nanoSASRec tried that layout for both biases and it tied with these (CURRICULUM v7).

Time gaps are measured from "now", the moment a prediction is made, not from the query's own
item. Position i predicts item i + 1, so its gap to item j is ts[i + 1] - ts[j], as in HSTU. In
training, "now" is the next item's timestamp. When serving, it is the time of the request
(now_ts): whether the user is back after 10 seconds or 3 weeks changes what to recommend.
MovieLens has no request log, so evaluation uses the held-out item's own timestamp, which is
more exact than a live system gets (CURRICULUM v7).

References:
    - Raffel et al., JMLR 2020 (arxiv: 1910.10683) - T5 relative position bias (bucketed distances)
    - Zhai et al., ICML 2024 (arxiv: 2402.17152) - HSTU relative attention bias (position + time)
"""

from typing import Literal, Optional, get_args

import torch
import torch.nn as nn

# the bias layouts, as type hints; the tuples (for argparse choices) come from the same lists
PositionBias = Literal["none", "per-distance"]
TimeBias = Literal["none", "log128"]
POSITION_BIASES = get_args(PositionBias)
TIME_BIASES = get_args(TimeBias)

# log128: bucket = floor(ln(gap) / 0.301), so each bucket is e**0.301 ≈ 1.35x wider than the one
# before. 0.301 and 128 are HSTU's values. On ML-20M about 66 buckets get used.
NUM_LOG_TIME_BUCKETS = 128
LOG_TIME_BUCKET_WIDTH = 0.301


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
    if time_bias == "log128":
        return bucket_log_time(relative_timestamps)
    raise ValueError(f"no time buckets for time_bias={time_bias!r}")


def time_gaps(timestamps: torch.Tensor) -> torch.Tensor:
    """Pairwise time gaps in seconds, from each query position's "now" back to each key item j.

    timestamps has one more column than the model has positions: every item's timestamp, then
    now_ts, the time the last position predicts at.

        items:       a    b    c
        timestamps:  ta   tb   tc   now_ts
        "now" for:        a    b    c

    Position i predicts item i + 1, so its "now" is ts[i + 1] and its gap to key j is
    ts[i + 1] - ts[j]. In training now_ts is the last target's timestamp, so the batch's
    timestamps are simply those of the whole sequence. When serving it is the time of the request.

    Unlike positional distances (the same for every user), time gaps are per user,
    so the shape is (batch_size, seq_len, seq_len), not (seq_len, seq_len).

    A padding position's timestamp is a filler 0, so a gap to or from it means nothing. No output
    depends on one. No item attends to a padding position. A padding position attends only to
    itself in SASRec, and a softmax over one score is 1 whatever bias is added to it. In HSTU it
    attends to nothing.

    Args:
        timestamps: (batch_size, seq_len + 1)
    """
    # column i of `now` is position i's "now", the next timestamp; column j of `keys` is item j's time
    now, keys = timestamps[:, 1:], timestamps[:, :-1]  # each (batch_size, seq_len)
    # (batch_size, seq_len, 1) - (batch_size, 1, seq_len) broadcasts to every (query i, key j) pair
    return now.unsqueeze(2) - keys.unsqueeze(1)  # (batch_size, seq_len, seq_len)


class RelativeAttentionBias(nn.Module):
    """Learned relative position and/or time bias, added to the attention scores.

    Args:
        max_seq_len: the training max_len; the model reads max_seq_len - 1 positions
        num_heads: attention heads in the model
        position_bias: "per-distance" or "none"
        time_bias: "log128" or "none"
        per_head: True learns a separate value for every head, as v7 (SASRec) does. False learns
            one value shared by all heads, as HSTU (v8+) does.
    """

    def __init__(
        self,
        max_seq_len: int,
        num_heads: int,
        position_bias: PositionBias = "per-distance",
        time_bias: TimeBias = "log128",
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
        if position_bias == "per-distance":
            # one row per distance 0..max_distance, the farthest a key can be at the training length
            self.position_table = nn.Embedding(num_embeddings=max_distance + 1, embedding_dim=bias_dim)
        if time_bias == "log128":
            # one learned value per time bucket: an item rated minutes before the prediction (the same
            # session) gets a different bias from one rated months before
            self.time_table = nn.Embedding(num_embeddings=NUM_LOG_TIME_BUCKETS + 1, embedding_dim=bias_dim)

        if position_bias != "none":
            # Look up the distance between every query and key position once, here, rather than
            # in every forward pass. Distance i - j counts how many steps back key j is from query i.
            # persistent=False keeps it out of saved checkpoints, since it can always be rebuilt.
            positions = torch.arange(max_seq_len - 1)
            distances = positions.unsqueeze(1) - positions.unsqueeze(0)  # (max_seq_len - 1, max_seq_len - 1)
            # negative distances are future keys, masked anyway; clamp them to row 0
            buckets = distances.clamp(min=0)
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
            # every (query, key) distance was computed once in __init__, so just slice
            buckets = self.position_buckets[:seq_len, :seq_len]  # (seq_len, seq_len)
            # (seq_len, seq_len, bias_dim) -> (1, bias_dim, seq_len, seq_len) to broadcast over the batch
            bias = self.position_table(buckets).permute(2, 0, 1).unsqueeze(0)
        if self.time_bias != "none" and time_buckets is not None:
            # (batch_size, seq_len, seq_len, bias_dim) -> (batch_size, bias_dim, seq_len, seq_len)
            # NOTE: one bias per user, because each user has different timestamps
            time = self.time_table(time_buckets).permute(0, 3, 1, 2)
            bias = time if bias is None else bias + time  # broadcast: (1,h,s,s) + (b,h,s,s)
        return bias

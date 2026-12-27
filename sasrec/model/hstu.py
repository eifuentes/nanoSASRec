"""
hstu.py - Hierarchical Sequential Transduction Unit for nanoSASRec v8+

The HSTU layer (Zhai et al. 2024), as used for the paper's ML-20M numbers:

    normed = LayerNorm(x)                             no learned scale or shift
    U, V, Q, K = split(SiLU(normed @ W_uvqk))         one projection, then SiLU, cut into four
    A = SiLU(Q K^T + bias) / n                        each score through SiLU on its own, no softmax
    y = Linear(Dropout(U * LayerNorm(A V))) + x       U gates the attention output, feature by feature

Q, K and V are attention's queries, keys and values, U is a gate, and n is the sequence length. The
paper calls the nonlinearity on the projection φ1.

Compared with SASRec's block:
    - SiLU replaces softmax, so attention weights don't have to sum to 1
    - a LayerNorm after attention keeps the unnormalized output in range
    - the U gate replaces the feed-forward network. U is computed from the block's input, like
      the gate in eSASRec's layer (CURRICULUM v6), and there is no ReZero by default
    - the absolute positions count forward from the oldest item, where SASRec's count back
      from the newest, and the relative bias (bias.py) is learned per layer and shared across heads

Five details are arguments, so each can be switched to an alternative and tested on its own
(CURRICULUM v8, which also lists four more that made no difference and have no argument). The
defaults are HSTU's, except that the model ends in a LayerNorm until v9 replaces it with L2
normalization.

References:
    - Zhai et al., ICML 2024 (arxiv: 2402.17152) - HSTU architecture
    - Guo et al., 2024 (arxiv: 2412.00714) - Scaling New Frontiers, which compares HSTU and SASRec at depth
    - Bachlechner et al., UAI 2021 (arxiv: 2003.04887) - ReZero residual scaling
"""

import math
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bias import PositionBias, RelativeAttentionBias, TimeBias, bucket_time, time_gaps
from .initialization import HSTU_INIT_STD, init_embeddings, init_relative_bias

# HSTU's LayerNorm epsilon
HSTU_NORM_EPS = 1e-6


class HSTULayer(nn.Module):
    """One HSTU layer: pointwise SiLU attention whose output is gated by U(X).

    Takes the place of a whole Transformer block, attention and feed-forward network together.
    The arguments past relative_bias switch single details to an alternative, for the ablations
    in CURRICULUM v8; their defaults are HSTU's.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        dropout_rate: float,
        relative_bias: Optional[RelativeAttentionBias] = None,
        input_norm: bool = True,
        residual_gate: Literal["none", "rezero"] = "none",
        norm_affine: bool = False,
        phi1: Literal["silu", "swish-layernorm"] = "silu",
    ):

        super().__init__()

        # hyper-parameters
        self.num_heads = num_heads
        self.residual_gate = residual_gate
        self.phi1 = phi1

        # LayerNorm on the block's input, so the projections never read the raw residual stream
        # (the wiring that breaks SASRec in v5). HSTU's has no learned scale or shift.
        # input_norm=False projects the raw stream instead.
        self.input_norm = (
            nn.LayerNorm(embedding_dim, eps=HSTU_NORM_EPS, elementwise_affine=norm_affine)
            if input_norm
            else nn.Identity()
        )
        # one projection for the gate (U), value (V), query (Q) and key (K), split apart after φ1. No bias, as
        # in the setup behind the paper's ML-20M numbers. The paper defines f1 with one, f_i(X) = W_i(X) + b_i;
        # adding it ties on ML-20M (DETAILS.md, "Biases and the output projection in attention")
        self.uvqk_proj = nn.Linear(in_features=embedding_dim, out_features=4 * embedding_dim, bias=False)
        if phi1 == "swish-layernorm":
            # the alternative φ1: h * sigmoid(LayerNorm(h)) over all four projections together
            self.uvqk_norm = nn.LayerNorm(4 * embedding_dim)
        # this layer's own relative bias, shared by its heads, as in HSTU (None for no bias)
        self.relative_bias = relative_bias
        # LayerNorm on the attention output: SiLU attention isn't normalized like softmax
        self.attn_norm = nn.LayerNorm(embedding_dim, eps=HSTU_NORM_EPS, elementwise_affine=norm_affine)
        self.dropout = nn.Dropout(p=dropout_rate)
        # output projection, with a bias as in HSTU
        self.out_proj = nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=True)
        if residual_gate == "rezero":
            # one learnable scalar on the residual branch, starting at 0 (ReZero, v6)
            self.residual_scalar = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        time_buckets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One HSTU layer.

        Args:
            x: (batch_size, seq_len, embedding_dim) residual stream
            mask: (batch_size, 1, seq_len, seq_len) True where a query may not attend to a key
                (a future position, or padding)
            time_buckets: (batch_size, seq_len, seq_len) bucketed time gaps, for the time bias

        Returns:
            (batch_size, seq_len, embedding_dim)
        """
        batch_size, seq_len, embedding_dim = x.size()
        head_dim = embedding_dim // self.num_heads

        # φ1: project the normalized input once into 4 * embedding_dim, then a nonlinearity,
        # so Q, K, V and U are nonlinear functions of the input before they interact
        uvqk = self.uvqk_proj(self.input_norm(x))  # (batch_size, seq_len, 4 * embedding_dim)
        if self.phi1 == "silu":
            uvqk = F.silu(uvqk)
        else:
            uvqk = uvqk * torch.sigmoid(self.uvqk_norm(uvqk))
        # HSTU's order: gate, value, query, key
        gate, value, query, key = uvqk.chunk(4, dim=-1)  # each (batch_size, seq_len, embedding_dim)

        # split heads: (batch_size, num_heads, seq_len, head_dim)
        query = query.view(batch_size, seq_len, self.num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, seq_len, self.num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, seq_len, self.num_heads, head_dim).transpose(1, 2)

        # affinity between every query and key position. No 1/sqrt(head_dim), as in HSTU: there is no
        # softmax for large scores to saturate
        attn_scores = torch.matmul(query, key.transpose(-2, -1))  # (batch_size, num_heads, seq_len, seq_len)
        # relative position and time bias
        if self.relative_bias is not None:
            attn_scores = attn_scores + self.relative_bias(seq_len, time_buckets)

        # SiLU self-gates each score: strong positive scores pass through, weak or negative
        # ones are pushed toward zero. Unlike softmax, the weights don't sum to 1, so the
        # model can attend strongly to several items at once.
        attn_weights = F.silu(attn_scores)
        # HSTU divides by the sequence length n, a constant here (seq_len), to keep the sum of
        # up to n weights in range. The LayerNorm after attention undoes a constant scale, and
        # leaving it out made no difference (CURRICULUM v8)
        attn_weights = attn_weights / seq_len
        # zero out future and padding keys, so they add nothing to the weighted sum. Softmax
        # attention masks before the activation (a score of -inf becomes a weight of 0); SiLU has
        # no such trick, so the weights themselves are set to 0 after it
        attn_weights = attn_weights.masked_fill(mask, 0.0)

        # weighted combination of each position's value, then merge the heads back
        attn = torch.matmul(attn_weights, value)  # (batch_size, num_heads, seq_len, head_dim)
        attn = attn.transpose(1, 2).contiguous().view(batch_size, seq_len, embedding_dim)

        # U(X) gating: multiply the normalized attention output by the gate, feature by feature
        y = gate * self.attn_norm(attn)  # (batch_size, seq_len, embedding_dim)
        # HSTU: dropout on the gated output, before the output projection, and none on the
        # attention weights
        y = self.out_proj(self.dropout(y))

        # residual connection
        if self.residual_gate == "rezero":
            return x + self.residual_scalar * y
        return x + y


class HSTU(nn.Module):
    """HSTU: scaled item embeddings plus forward absolute positions, through num_blocks HSTU layers.

    Args:
        num_items: catalog size; item IDs run 1..num_items and 0 is padding
        max_seq_len: the training max_len; the model reads max_seq_len - 1 positions
        dropout_rate: dropout on the embeddings and on each layer's gated output
        embedding_dim: size of every item and position vector
        num_blocks, num_heads: depth and number of attention heads
        rel_pos_bias, rel_time_bias: the relative bias (bias.py), learned per layer and shared by
            its heads; "none" turns either off
        abs_pos_emb: add learned absolute position embeddings to the input
        input_norm, residual_gate, norm_affine, phi1: single details that can be switched
            to an alternative (train_v8.py flags, CURRICULUM v8)
        final_norm: end in a LayerNorm (v8). v9 turns it off and L2-normalizes in the loss instead.
    """

    # The release in which this model last changed what it computes or how it starts, so checkpoints
    # from before the change aren't resumed or scored as if they came after it (see SASRec in sasrec.py).
    # 0.5.0: time gaps are measured from "now".
    weights_version = "0.5.0"

    def __init__(
        self,
        num_items: int,
        max_seq_len: int,
        dropout_rate: float,
        embedding_dim: int,
        num_blocks: int = 2,
        num_heads: int = 1,
        rel_pos_bias: PositionBias = "per-distance",
        rel_time_bias: TimeBias = "log128",
        abs_pos_emb: bool = True,
        input_norm: bool = True,
        residual_gate: Literal["none", "rezero"] = "none",
        norm_affine: bool = False,
        phi1: Literal["silu", "swish-layernorm"] = "silu",
        final_norm: bool = True,
    ):

        super().__init__()

        # hyper-parameters
        self.embedding_dim = embedding_dim
        self.rel_time_bias = rel_time_bias
        self.abs_pos_emb = abs_pos_emb

        # item embeddings: +1 because item IDs are 1-indexed and index 0 is reserved for padding
        self.item_embedding_table = nn.Embedding(
            num_embeddings=num_items + 1, embedding_dim=embedding_dim, padding_idx=0
        )
        # absolute position embeddings, counted forward from the oldest item the model reads
        if abs_pos_emb:
            self.position_embedding_table = nn.Embedding(num_embeddings=max_seq_len - 1, embedding_dim=embedding_dim)
        self.dropout_embedding = nn.Dropout(p=dropout_rate)

        # relative bias: every layer learns its own, shared by its heads, as in HSTU
        def make_bias() -> Optional[RelativeAttentionBias]:
            if rel_pos_bias == "none" and rel_time_bias == "none":
                return None
            return RelativeAttentionBias(
                max_seq_len=max_seq_len,
                num_heads=num_heads,
                position_bias=rel_pos_bias,
                time_bias=rel_time_bias,
                per_head=False,
            )

        self.hstu_layers = nn.ModuleList(
            [
                HSTULayer(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    dropout_rate=dropout_rate,
                    relative_bias=make_bias(),
                    input_norm=input_norm,
                    residual_gate=residual_gate,
                    norm_affine=norm_affine,
                    phi1=phi1,
                )
                for _ in range(num_blocks)
            ]
        )
        # final LayerNorm, as SASRec has. HSTU has none: it L2-normalizes the output
        # instead, which v9 adopts (final_norm=False).
        self.final_norm = nn.LayerNorm(embedding_dim) if final_norm else nn.Identity()

        self._init_weights()
        # causal mask: each position may only attend to itself and the positions before it
        mask = torch.triu(torch.ones((max_seq_len - 1, max_seq_len - 1)), diagonal=1).bool()
        self.register_buffer("causal_mask", mask)

    def _init_weights(self):
        # HSTU's init (the module defaults cover the LayerNorms and the output projection's bias).
        # The embedding and bias tables start through initialization.py, the functions SASRec uses too:
        # items at std 0.02 cut at 2 std, positions at Xavier normal, bias tables at std 0.02
        init_embeddings(self.item_embedding_table, self.position_embedding_table if self.abs_pos_emb else None)
        for module in self.modules():
            if isinstance(module, HSTULayer):
                nn.init.normal_(module.uvqk_proj.weight, std=HSTU_INIT_STD)
                nn.init.xavier_uniform_(module.out_proj.weight)
            elif isinstance(module, RelativeAttentionBias):
                init_relative_bias(module)

    def forward(
        self,
        x: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the model on a batch of item sequences.

        Args:
            x: (batch_size, seq_len) item IDs, oldest first, left-padded with 0
            timestamps: (batch_size, seq_len + 1) for the time bias, in seconds: each item's
                timestamp, then now_ts, the time the last position predicts at (bias.py, time_gaps)

        Returns:
            (batch_size, seq_len, embedding_dim): at each position, the model's guess at the next
            item's embedding
        """
        batch_size, seq_len = x.size()
        if self.rel_time_bias != "none" and timestamps is None:
            # without this, the time bias would be left out silently and the scores would differ
            raise ValueError(
                "this model has a time bias, so it needs timestamps (or build it with rel_time_bias='none')"
            )
        # True for real items, False for padding (sequences are padded on the left)
        valid = x != 0  # (batch_size, seq_len)

        # convert item IDs to dense vectors
        h = self.item_embedding_table(x)  # (batch_size, seq_len, embedding_dim)
        # HSTU scales the item embeddings by sqrt(d), as v1-v7 do: with std 0.02 (0.018 after the
        # cut at 2 std) and d = 256 they enter the residual stream at about 0.28 per feature, large
        # next to each layer's first outputs
        h = h * math.sqrt(self.embedding_dim)
        if self.abs_pos_emb:
            # forward positions: 0 is the oldest item the model reads. HSTU's sequences are padded
            # on the right, so counting from the first real item gives the same positions.
            # cumsum counts the real items up to each column: for [0, 0, a, b], valid.cumsum is
            # [0, 0, 1, 2], and minus 1 numbers a and b as 0 and 1. Padding comes out at -1 and is
            # clamped to 0; its embedding is zeroed two lines down, so the row it reads doesn't matter.
            positions = (valid.cumsum(dim=1) - 1).clamp(min=0)  # (batch_size, seq_len)
            h = h + self.position_embedding_table(positions)
        h = self.dropout_embedding(h)
        # padding stays exactly zero going in
        h = h * valid.unsqueeze(-1)

        # A query may not attend to future keys or to padding. [:, None, :] puts the padding flags on
        # the key (column) axis, so they apply to every query row: (1, seq_len, seq_len) |
        # (batch_size, 1, seq_len). Unlike SASRec's mask, a padding position doesn't keep itself: with
        # no softmax, a row with nothing to attend to sums to 0, not 0 / 0.
        mask = self.causal_mask[:seq_len, :seq_len].unsqueeze(0) | ~valid[:, None, :]
        mask = mask.unsqueeze(1)  # (batch_size, 1, seq_len, seq_len)

        # bucket the time gaps once, shared by every layer's bias
        time_buckets = None
        if self.rel_time_bias != "none":
            assert timestamps.size(1) == seq_len + 1, "timestamps needs each item's time, then now_ts"
            time_buckets = bucket_time(time_gaps(timestamps), self.rel_time_bias)  # (batch_size, seq_len, seq_len)

        for hstu_layer in self.hstu_layers:
            h = hstu_layer(h, mask=mask, time_buckets=time_buckets)
        return self.final_norm(h)  # (batch_size, seq_len, embedding_dim)

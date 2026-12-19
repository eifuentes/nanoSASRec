"""
sasrec.py - SASRec model architecture for nanoSASRec v6+

The SASRec model used by train_v6.py and train_v7.py (train_v4.py keeps its own copy, so it
stays a single file like v1-v3). Each item attends to the items before it through a stack of
pre-LayerNorm Transformer blocks:

    x = x + Dropout(SelfAttention(LayerNorm(x)))     softmax attention over earlier items
    x = x + Dropout(FFN(LayerNorm(x)))               a two-layer network applied per position

On top of v1-v3's model (Kang & McAuley 2018):
    - Weight init: one normal with std 1/sqrt(d) for every weight, and no scale on the item embeddings (v4)
    - Reversed position embeddings: position 0 is the most recent item (v4, after Huang 2025)
    - Dropout on the attention weights, as most Transformer implementations do (v4)
    - A configurable feed-forward size and activation (v4)
    - ReZero residual gates for stable depth (Bachlechner et al. UAI 2021, v6)
    - Relative position and time bias on the attention scores (Zhai et al. 2024, bias.py, v7)

References:
    - Kang & McAuley, ICDM 2018 (arxiv: 1808.09781) - SASRec
    - Huang, 2025 (arxiv: 2504.09596) - positions counted back from the predicted item
    - Bachlechner et al., UAI 2021 (arxiv: 2003.04887) - ReZero
"""

import math
from typing import Literal, Optional

import torch
import torch.nn as nn

from .bias import PositionBias, RelativeAttentionBias, TimeBias, bucket_time, time_gaps


def init_weights(module: nn.Module, embedding_dim: int):
    """Normal init with std 1/sqrt(d), for embeddings and linear layers.

    One rule for every weight, where v1-v3 follow the SASRec authors' code (Glorot uniform, item
    embeddings scaled by sqrt(d)). For a d x d linear layer the two give the same std; the
    embedding tables start larger here, and nothing is scaled going in. On ML-1M the two score
    the same (CURRICULUM v4); on ML-20M, v7 started the authors' way ends half a point of HR@10
    behind (DETAILS.md, "v7 with the SASRec authors' init"). This rule is neither SASRec's init
    nor HSTU's: the std is the Transformer's for its embedding table, without that paper's
    sqrt(d) scale going in (CURRICULUM, Differences). Both inits are far below PyTorch's default
    for an embedding table, N(0, 1), which trains much more slowly (DETAILS.md, "Why embedding
    tables start small"). LayerNorm weights start at 1 and biases at 0; the padding row stays
    zero.

    The call is trunc_normal_, but nothing is cut: its default cutoffs, a=-2 and b=2, are absolute
    values, not multiples of std. At std 1/sqrt(50) = 0.14 they sit 14 std out, so this is a plain
    N(0, 1/d) in effect. (To cut at 2 std, pass a=-2 * std, b=2 * std, as hstu.py does.) One
    exception: about one draw in 20 million lands exactly on the lower cutoff, so a model with
    millions of weights can start with a single weight at -2 (DETAILS.md, "A stray weight in the
    v4-v7 init").
    """
    std = 1.0 / (embedding_dim**0.5)
    if isinstance(module, nn.Embedding):
        nn.init.trunc_normal_(module.weight, std=std)
        if module.padding_idx is not None:
            module.weight.data[module.padding_idx].zero_()
    elif isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm) and module.elementwise_affine:
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class SelfAttention(nn.Module):
    """Multi-head scaled dot-product self-attention, with an optional relative bias on the scores.

    Every position asks a question (query), advertises what it holds (key) and carries content
    (value). softmax(Q Kᵀ / sqrt(head_dim) + bias) decides how much of each earlier position's
    value each position takes in. Each head does this in its own head_dim-sized slice.

    Only later positions are masked. Padding slots before a short history stay visible as keys:
    they hold a position embedding and no item, as in v1-v4. HSTU masks them (hstu.py).
    """

    def __init__(self, embedding_dim: int, dropout_rate: float, num_heads: int = 1):

        super().__init__()

        # args
        self.num_heads = num_heads

        # setup the attention projections. No biases: the SASRec paper's Eq. 3 has none here, and its Eq. 4 gives
        # the feed-forward layers theirs. (The SASRec authors' code has them here too, TensorFlow's default.)
        # out_proj is the Transformer's output projection (Vaswani et al. 2017), which mixes the heads back
        # together. The paper and the authors' code don't have one (CURRICULUM, Differences).
        self.query_proj = nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=False)
        self.key_proj = nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=False)
        self.value_proj = nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=False)
        self.out_proj = nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=False)
        # add attention dropout
        self.attn_dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Scaled Dot-Product Self-Attention.

        Args:
            x (torch.Tensor): input tensor of size(batch_size, seq_len, embedding_dim)
            mask (torch.Tensor): (seq_len, seq_len) boolean, True where a query may not see a key
                (a later position)
            bias (torch.Tensor, optional): relative bias, (1 or batch_size, num_heads, seq_len, seq_len)

        Returns:
            torch.Tensor: attended input tensor of size(batch_size, seq_len, embedding_dim)
        """
        # input tensor x is of shape (batch_size, seq_len, embedding_dim)
        batch_size, seq_len, embedding_dim = x.size()

        # infer attention head dimensions from argument num_heads, should be cleanly divisible
        head_dim = embedding_dim // self.num_heads

        # project query, key, value and calculate attention scores
        # each linear layer contains all weights for all heads for efficiency and later breaks them out via reshaping

        # query linear layer transforms each position into "what am I looking for?"
        query = self.query_proj(x)  # (batch_size, seq_len, embedding_dim)
        query = query.view(batch_size, seq_len, self.num_heads, head_dim).transpose(
            1, 2
        )  # (batch_size, num_heads, seq_len, head_dim)

        # key linear layer transforms each position into "what do I offer that queries can match?"
        key = self.key_proj(x)  # (batch_size, seq_len, embedding_dim)
        key = key.view(batch_size, seq_len, self.num_heads, head_dim).transpose(
            1, 2
        )  # (batch_size, num_heads, seq_len, head_dim)
        # transpose key for future matrix multiply so dimensions line up with query tensor
        key = key.transpose(-2, -1)  # (batch_size, num_heads, head_dim, seq_len)

        # value linear layer transforms each position into "what do I pass along when attended to?"
        value = self.value_proj(x)  # (batch_size, seq_len, embedding_dim)
        value = value.view(batch_size, seq_len, self.num_heads, head_dim).transpose(
            1, 2
        )  # (batch_size, num_heads, seq_len, head_dim)

        # matrix multiply aka dot product produces scores between each position and all others showing affinity
        # this creates a square matrix where each position pair generates a score, the diagonal being with itself
        # large values in each signed direction mean position pairs are compatible or incompatible
        # NOTE: sqrt is used to keep values not too extreme for softmax, preventing saturation
        attn_scores = torch.matmul(query, key) / math.sqrt(head_dim)  # (batch_size, num_heads, seq_len, seq_len)

        # optionally add relative position and/or temporal bias to attention scores.
        # unlike absolute position embeddings (added to item embeddings before attention),
        # this injects position information directly into the attention score matrix.
        # this keeps content signal (Q·K similarity) separate from position signal,
        # letting the model independently learn "how similar are these items" and
        # "how far apart are they in the sequence."
        # (Raffel et al. 2020 - T5, Zhai et al. 2024 - HSTU)
        if bias is not None:
            attn_scores = attn_scores + bias

        # apply boolean mask to protect causality
        # aka each position not having scores associated with positions to the right of it
        causal_mask = mask[:seq_len, :seq_len]
        # negative infinity on the tensor entries marked as true means softmax later will turn these into virtually 0
        attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))

        # softmax converts raw attention scores to be a normalized probability distribution over all positions
        # it normalizes across the "key" dimension so each "query" position's attention weight sums to 1
        attn_weights = torch.softmax(attn_scores, dim=-1)  # (batch_size, num_heads, seq_len, seq_len)
        # apply dropout to further regularize attention task
        attn_weights = self.attn_dropout(attn_weights)

        # Given the attention weights, does a weighted combination of each position's "value" representation
        attn_output = torch.matmul(attn_weights, value)  # (batch_size, num_heads, seq_len, head_dim)
        # Recombine heads by reshaping, making data layout contiguous first then condensing head_dim back to embedding_dim
        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, embedding_dim)
        )  # (batch_size, seq_len, embedding_dim)

        # Produce and return the projection of the heads through the linear layer
        # as a combined final output back to the original embedding_dim
        attn = self.out_proj(attn_output)  # (batch_size, seq_len, embedding_dim)
        return attn


class AttentionBlock(nn.Module):
    """One pre-LayerNorm Transformer block: self-attention, then a feed-forward network.

    Each sublayer reads LayerNorm(x) and adds its output back onto x, the residual stream, so
    the stream itself is never normalized and gradients reach early blocks directly.
    """

    def __init__(
        self,
        dropout_rate: float,
        embedding_dim: int,
        num_heads: int = 1,
        ffn_dim: Optional[int] = None,
        ffn_activation: Literal["relu", "gelu"] = "relu",
        residual_gate: Literal["none", "rezero"] = "none",
    ):

        super().__init__()

        # Residual gate (CURRICULUM v6): what multiplies each sublayer's output before it is
        # added back onto the residual stream x.
        #   "none":   x + F(LayerNorm(x)), the plain pre-LN block of v4 and v5.
        #   "rezero": x + alpha * F(LayerNorm(x)), one learned scalar per sublayer that starts at 0
        #             (ReZero, Bachlechner et al. UAI 2021), so every block starts as a pass-through.
        # eSASRec's layer uses a third kind, a gate computed from the input, sigmoid(W x), which
        # this repo doesn't implement (CURRICULUM v6).
        self.residual_gate = residual_gate

        # determine feed-forward network arguments
        ffn_hidden_dim = ffn_dim or embedding_dim
        ffn_activation_module = nn.GELU() if ffn_activation == "gelu" else nn.ReLU()

        # setup learnable parameters
        if self.residual_gate == "rezero":
            # one learnable scalar per residual connection
            self.residual_scalar_attn = nn.Parameter(torch.zeros(1))
            self.residual_scalar_ffn = nn.Parameter(torch.zeros(1))

        # setup layers
        # attention layers
        self.norm_attn = nn.LayerNorm(normalized_shape=embedding_dim)
        self.attn = SelfAttention(embedding_dim=embedding_dim, dropout_rate=dropout_rate, num_heads=num_heads)
        self.dropout_attn = nn.Dropout(p=dropout_rate)
        # feed-forward network layers
        self.norm_ffn = nn.LayerNorm(normalized_shape=embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(in_features=embedding_dim, out_features=ffn_hidden_dim, bias=True),
            ffn_activation_module,
            nn.Linear(in_features=ffn_hidden_dim, out_features=embedding_dim, bias=True),
        )
        self.dropout_ffn = nn.Dropout(p=dropout_rate)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (batch_size, seq_len, embedding_dim) -> the same shape. mask and bias as in SelfAttention."""
        # forward attention (with relative position and/or temporal bias if provided)
        y = self.norm_attn(x)
        y = self.attn(y, mask=mask, bias=bias)
        # dropout on the attention sublayer's output (the dropout on the attention weights, new in
        # v4, is inside SelfAttention)
        y = self.dropout_attn(y)
        # residual connection: add original input back so gradients
        # can flow without having to go through attention
        if self.residual_gate == "rezero":
            x = x + (self.residual_scalar_attn * y)
        else:
            x = x + y
        # forward feed forward network with norm and dropout
        y = self.norm_ffn(x)
        y = self.ffn(y)
        y = self.dropout_ffn(y)
        # residual connections
        if self.residual_gate == "rezero":
            x = x + (self.residual_scalar_ffn * y)
        else:
            x = x + y
        return x


class SASRec(nn.Module):
    """SASRec: item embeddings plus position information, through num_blocks attention blocks.

    Args:
        num_items: catalog size; item IDs run 1..num_items and 0 is padding
        max_seq_len: the training max_len; the model reads max_seq_len - 1 positions
        dropout_rate: dropout on the embeddings, attention weights and sublayer outputs
        embedding_dim: size of every item and position vector
        num_blocks, num_heads: depth and number of attention heads
        ffn_dim, ffn_activation: feed-forward hidden size (default embedding_dim) and activation
        residual_gate: "none" for a plain residual, "rezero" for v6's learned scalar
        abs_pos_emb: add learned absolute position embeddings to the input
        rel_pos_bias, rel_time_bias: v7's relative bias (bias.py), "none" to turn either off
    """

    def __init__(
        self,
        num_items: int,
        max_seq_len: int,
        dropout_rate: float,
        embedding_dim: int,
        num_blocks: int = 2,
        num_heads: int = 1,
        ffn_dim: Optional[int] = None,
        ffn_activation: Literal["relu", "gelu"] = "relu",
        residual_gate: Literal["none", "rezero"] = "none",
        abs_pos_emb: bool = True,
        rel_pos_bias: PositionBias = "none",
        rel_time_bias: TimeBias = "none",
    ):

        super().__init__()

        # arguments
        self.abs_pos_emb = abs_pos_emb
        self.rel_time_bias = rel_time_bias

        # setup item and position embeddings tables to convert integers to dense vectors
        # +1 because item IDs are 1-indexed and index 0 is reserved for padding
        self.item_embedding_table = nn.Embedding(
            num_embeddings=num_items + 1, embedding_dim=embedding_dim, padding_idx=0
        )
        # absolute position embeddings, one learned vector per slot, added to the item embeddings
        if abs_pos_emb:
            # max_seq_len - 1 because the shifted input/target split reduces sequence length by 1
            self.position_embedding_table = nn.Embedding(num_embeddings=max_seq_len - 1, embedding_dim=embedding_dim)
        # relative position and/or time bias (v7), added to the attention scores instead (see bias.py)
        self.relative_bias = None
        if rel_pos_bias != "none" or rel_time_bias != "none":
            self.relative_bias = RelativeAttentionBias(
                max_seq_len=max_seq_len,
                num_heads=num_heads,
                position_bias=rel_pos_bias,
                time_bias=rel_time_bias,
                per_head=True,
            )
        self.dropout_embedding = nn.Dropout(p=dropout_rate)
        self.final_norm = nn.LayerNorm(embedding_dim)
        # Build attention blocks
        self.attn_blocks = nn.ModuleList(
            [
                AttentionBlock(
                    dropout_rate=dropout_rate,
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    ffn_activation=ffn_activation,
                    residual_gate=residual_gate,
                )
                for _ in range(num_blocks)
            ]
        )
        # normal init with std 1/sqrt(d) (init_weights explains why nothing is truncated)
        self.apply(lambda m: init_weights(m, embedding_dim))
        # create boolean mask to protect causality in forward pass
        # aka each position not having scores associated with positions to the right of it
        # NOTE: do not need to add other 2 dimensions to `ones` creation due to broadcasting in masked_fill later
        mask = torch.triu(torch.ones((max_seq_len - 1, max_seq_len - 1)), diagonal=1).bool()
        self.register_buffer("causal_mask", mask)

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
        # convert item IDs to dense vectors
        x = self.item_embedding_table(x)  # (batch_size, seq_len, embedding_dim)

        if self.abs_pos_emb:
            # convert item positions to dense vectors
            # NOTE: Reversed positional indexing: index 0 is the most recent position, the one
            # that predicts. Huang (2025, arxiv: 2504.09596) argues positions should count back
            # from the item being predicted; reversing the window does that for the last position.
            # Here every sequence is left-padded to the same length, so forward indexing already
            # gives the prediction a fixed slot (the last), and the two schemes are the same table
            # with its rows relabeled. Reversal matters when sequence lengths vary, e.g. with right
            # padding or unpadded batches.
            positions = torch.arange(seq_len - 1, -1, -1, device=x.device)
            position_embeddings = self.position_embedding_table(positions)  # (seq_len, embedding_dim)
            # add them together
            x = x + position_embeddings  # automatic broadcast
        # apply dropout
        x = self.dropout_embedding(x)

        # relative bias for every (query, key) pair, computed once and shared by every block
        bias = None
        if self.relative_bias is not None:
            time_buckets = None
            if self.rel_time_bias != "none":
                assert timestamps.size(1) == seq_len + 1, "timestamps needs each item's time, then now_ts"
                time_buckets = bucket_time(time_gaps(timestamps), self.rel_time_bias)  # (batch_size, seq_len, seq_len)
            bias = self.relative_bias(seq_len, time_buckets)

        # process through entire module list of attention blocks
        for attn_block in self.attn_blocks:
            x = attn_block(x, mask=self.causal_mask, bias=bias)  # (batch_size, seq_len, embedding_dim)
        # final layer normalization since attention ends in residual add
        return self.final_norm(x)  # (batch_size, seq_len, embedding_dim)

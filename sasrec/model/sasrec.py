"""
sasrec.py - SASRec model architecture for nanoSASRec v6+

The SASRec model used by train_v6.py and train_v7.py (train_v4.py keeps its own copy, so it
stays a single file like v1-v3). Each item attends to the items before it through a stack of
pre-LayerNorm Transformer blocks:

    x = x + Dropout(SelfAttention(LayerNorm(x)))     softmax attention over earlier items
    x = x + Dropout(FFN(LayerNorm(x)))               a two-layer network applied per position

On top of v1-v3's model (Kang & McAuley 2018):
    - Embedding tables that start as HSTU's do, the same on every dataset (v4, Zhai et al. 2024, initialization.py)
    - Reversed position embeddings: position 0 is the most recent item (v4, after Huang 2025)
    - Dropout on the attention weights, as most Transformer implementations do (v4)
    - A configurable feed-forward size and activation (v4)
    - ReZero residual gates for stable depth (Bachlechner et al. UAI 2021, v6)
    - Relative position and time bias on the attention scores (Zhai et al. 2024, bias.py, v7)

References:
    - Kang & McAuley, ICDM 2018 (arxiv: 1808.09781) - SASRec. The comments call the code released with
      the paper "the SASRec authors' code"
    - Huang, 2025 (arxiv: 2504.09596) - positions counted back from the predicted item
    - Bachlechner et al., UAI 2021 (arxiv: 2003.04887) - ReZero
    - Zhai et al., ICML 2024 (arxiv: 2402.17152) - HSTU: the embedding init (initialization.py) and the relative bias (bias.py)
"""

import math
from typing import Literal, Optional

import torch
import torch.nn as nn

from .bias import PositionBias, RelativeAttentionBias, TimeBias, bucket_time, time_gaps
from .initialization import init_embeddings, init_relative_bias


def init_weights(module: nn.Module):
    """Glorot uniform for linear layers, with zero biases, as in v1-v3.

    LayerNorm keeps PyTorch's default (weight 1, bias 0). The embedding tables and v7's bias tables
    are started in initialization.py.
    """
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class SelfAttention(nn.Module):
    """Multi-head scaled dot-product self-attention, with an optional relative bias on the scores.

    Every position asks a question (query), advertises what it holds (key) and carries content
    (value). softmax(Q Kᵀ / sqrt(head_dim) + bias) decides how much of its own and each earlier
    position's value each position takes in. Each head does this in its own head_dim-sized slice
    of embedding_dim, which must divide by num_heads. Dropout on the attention weights hides a
    random share of them at each training step.

    The mask says what each position may not attend to: later positions, and padding.
    SASRec.forward builds it and explains why.
    """

    def __init__(self, embedding_dim: int, dropout_rate: float, num_heads: int = 1):

        super().__init__()

        # args
        self.num_heads = num_heads

        # setup the attention projections. No biases: the SASRec paper's Eq. 3 has none here, and its Eq. 4 gives
        # the feed-forward layers theirs. (The SASRec authors' code has them here too, TensorFlow's default.)
        # out_proj is the Transformer's output projection (Vaswani et al. 2017), which mixes the heads back
        # together. The SASRec paper and the SASRec authors' code have none (CURRICULUM, Differences).
        self.query_proj = nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=False)
        self.key_proj = nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=False)
        self.value_proj = nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=False)
        self.out_proj = nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=False)
        # add attention dropout
        self.attn_dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Scaled Dot-Product Self-Attention.

        Args:
            x (torch.Tensor): input tensor of shape (batch_size, seq_len, embedding_dim)
            mask (torch.Tensor): boolean tensor of shape (batch_size, 1, seq_len, seq_len), True where a
                position (row) may not attend to another (column). Built in SASRec.forward.
            bias (torch.Tensor, optional): relative bias, (1 or batch_size, num_heads, seq_len, seq_len)

        Returns:
            torch.Tensor: attended input tensor of shape (batch_size, seq_len, embedding_dim)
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

        # add the relative bias (bias.py): one learned number for each (query, key) pair, read from
        # how many steps back the key is and how long before the query's "now" it was rated. The
        # absolute position embeddings are added to the items before attention; this is added to the
        # score itself, so it doesn't depend on which items the two positions hold (Zhai et al. 2024).
        if bias is not None:
            attn_scores = attn_scores + bias

        # apply the boolean mask: later positions and padding are hidden (SASRec.forward builds it)
        # NOTE: its dimension of size 1 broadcasts over the heads in masked_fill
        # negative infinity on the tensor entries marked as true means softmax later will turn these into exactly 0
        attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        # softmax converts raw attention scores to be a normalized probability distribution over all positions
        # it normalizes across the "key" dimension so each "query" position's attention weight sums to 1
        attn_weights = torch.softmax(attn_scores, dim=-1)  # (batch_size, num_heads, seq_len, seq_len)
        # dropout on the attention weights: at each training step a position loses a random share of what it
        # attends to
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
        # attention, with the relative position and time bias if there is one
        y = self.norm_attn(x)
        y = self.attn(y, mask=mask, bias=bias)
        # dropout on the attention sublayer's output (the dropout on the attention weights is inside
        # SelfAttention)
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

    # The release in which this model last changed what it computes or how it starts. Run names and
    # saved arguments don't change with the code, so this is what stops a checkpoint from before
    # such a change being resumed or scored as if it came after it (sasrec/checkpoint.py). With the
    # next such change, set it to the release that change will ship in.
    # 1.0.0: the item embeddings are scaled by sqrt(d) going in, the embeddings start as HSTU's do,
    # and attention hides padding.
    weights_version = "1.0.0"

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
        # absolute position embeddings, one learned vector per position, added to the item embeddings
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
        # Glorot for the linear layers, then HSTU's init for the embeddings and the relative bias (initialization.py)
        self.apply(init_weights)
        init_embeddings(self.item_embedding_table, self.position_embedding_table if abs_pos_emb else None)
        if self.relative_bias is not None:
            init_relative_bias(self.relative_bias)
        # the causal triangle: True above the diagonal, where the column comes after the row, so no
        # position attends to a later one. It is the same for every batch, so it is built once here
        # and kept as a buffer. forward adds the padding to it.
        mask = torch.triu(torch.ones((max_seq_len - 1, max_seq_len - 1)), diagonal=1).bool()
        self.register_buffer("causal_mask", mask)

    def forward(
        self,
        x: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the model on a batch of item sequences.

        Args:
            x: (batch_size, seq_len) item IDs, oldest first. A user with fewer than seq_len items
                has item 0 in front as padding, e.g. [0, 0, 41, 7]
            timestamps: (batch_size, seq_len + 1) for the time bias, in seconds: each item's
                timestamp, then now_ts, the time the last position predicts at (bias.py, time_gaps).
                Padding positions hold a filler 0, which no output depends on

        Returns:
            (batch_size, seq_len, embedding_dim): at each position, the model's guess at the next
            item's embedding
        """
        batch_size, seq_len = x.size()
        # True at the padding positions: the ones that hold item 0 instead of an item
        is_padding = x == 0  # (batch_size, seq_len)
        if self.rel_time_bias != "none" and timestamps is None:
            # without this, the time bias would be left out silently and the scores would differ
            raise ValueError(
                "this model has a time bias, so it needs timestamps (or build it with rel_time_bias='none')"
            )
        # convert item IDs to dense vectors and scale them by sqrt(d), as v1-v3 and HSTU do (after
        # Vaswani et al. 2017). The item table starts at std 0.018 (init_embeddings), so the items
        # go in at 0.12 per feature at d = 50 and 0.28 at d = 256, against 0.09 and 0.066 for the
        # positions. Items are scored against the unscaled table.
        x = self.item_embedding_table(x)  # (batch_size, seq_len, embedding_dim)
        x = x * math.sqrt(x.size(-1))

        if self.abs_pos_emb:
            # convert item positions to dense vectors
            # NOTE: Reversed positional indexing: index 0 is the most recent position, the one
            # that predicts. Huang (2025, arxiv: 2504.09596) argues positions should count back
            # from the item being predicted; reversing the window does that for the last position.
            # Here every sequence is left-padded to the same length, so forward indexing already
            # gives the prediction a fixed position (the last), and the two schemes are the same table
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
                # A padding position's timestamp is a filler 0, so its gaps mean nothing. No output
                # depends on them: no item attends to padding (the mask below; bias.py, time_gaps).
                time_buckets = bucket_time(time_gaps(timestamps), self.rel_time_bias)  # (batch_size, seq_len, seq_len)
            bias = self.relative_bias(seq_len, time_buckets)

        # Build the attention mask: what each position is not allowed to attend to.
        #
        # 1. Later positions. Position i is trained to predict item i + 1, so it must not see it.
        #    This is the causal mask, the same triangle for every user.
        #
        # 2. Padding. A batch is a rectangle, but users have different numbers of items, so a short
        #    history is filled up in front with item 0. A padding position is not something the user
        #    did. Its item embedding is zero, but it still has a position (an embedding, or a distance
        #    and a time gap in the relative bias), so the items after it would attend to it like any
        #    other position. Hiding it means a user's output is computed from their items and nothing
        #    else. This part differs from user to user.
        #
        # Every position still attends to itself. Without that, a padding position would have
        # nothing left to attend to, and a softmax over nothing is 0 / 0 = NaN.
        #
        # For the history [0, 0, a, b]: each row is one position, and each column is a position it
        # can attend to (.) or can't (x).
        #
        #              0    0    a    b
        #         0    .    x    x    x     padding: itself only
        #         0    x    .    x    x     padding: itself only
        #         a    x    x    .    x     the first item: itself only
        #         b    x    x    .    .     a and itself
        #
        # True = hidden. Start with the causal triangle, then hide every padding column.
        # unsqueeze(1) lines is_padding up with the columns, so it applies to every row.
        hidden = self.causal_mask[:seq_len, :seq_len] | is_padding.unsqueeze(1)  # (batch_size, seq_len, seq_len)
        # torch.eye is True on the diagonal, where a position meets itself, and False elsewhere.
        # ~ flips that: False on the diagonal, True elsewhere. So "& ~eye" sets the diagonal to
        # False (not hidden) and leaves every other entry as it was.
        hidden = hidden & ~torch.eye(seq_len, dtype=torch.bool, device=x.device)
        # every attention head uses the same mask: add a dimension of size 1 for the heads
        hidden = hidden.unsqueeze(1)  # (batch_size, 1, seq_len, seq_len)

        # process through entire module list of attention blocks
        for attn_block in self.attn_blocks:
            x = attn_block(x, mask=hidden, bias=bias)  # (batch_size, seq_len, embedding_dim)
        # final layer normalization since attention ends in residual add
        return self.final_norm(x)  # (batch_size, seq_len, embedding_dim)

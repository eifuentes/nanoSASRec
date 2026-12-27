"""
train_v4.py - SASRec implementation refinements, with v2's sampled softmax loss

Single-file implementation, like v1-v3, and the last one: v5 runs this script on ML-20M,
and v6+ import the shared sasrec/ package instead.

Implementation refinements: HSTU's init for the embedding tables (the same on every dataset,
where v1-v3's depends on the catalog size), reversed positional embeddings, registered causal
mask buffer, configurable feed-forward network, attention dropout.
v4 also evaluates against the full catalog, saves resumable checkpoints, and has two flags that
rewire each attention block (--attention-block-residual-from, --attention-block-kv-from) to
compare pre-LN with the code the SASRec authors released with their paper (CURRICULUM v4 and v5;
the comments call it "the SASRec authors' code").
The loss is v2's sampled softmax.

Run using the command: `uv run python train_v4.py --epochs 200 --eval-every 20`
Be sure to specify the device you want to run on using the --device argument.

References:
    - Kang & McAuley, ICDM 2018 (arxiv: 1808.09781) - SASRec architecture
    - Zhai et al., ICML 2024 (arxiv: 2402.17152) - HSTU, whose embedding init v4 uses
    - Huang, 2025 (arxiv: 2504.09596) - positions counted back from the predicted item
    - D'Ercoli et al., 2025 (arxiv: 2506.14692) - SASRec re-implemented on a common codebase
    - Klenitskiy & Vasilev, RecSys 2023 (arxiv: 2309.07602) - Sampled Softmax loss
    - Krichene & Rendle, KDD 2020 (doi: 10.1145/3394486.3403226) - sampled evaluation metrics are inflated
    - Tikhonovich et al., RecSys 2025 (arxiv: 2508.06450) - eSASRec, whose evaluation leaves out the whole history
"""

import argparse
import glob
import hashlib
import json
import math
import os
import random
import subprocess
from argparse import ArgumentParser, Namespace
from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

# Possible datasets for training
DATASETS = ("ml-1m", "ml-20m")
# The version of data.py's output this script reads: the release in which that output last changed
# (data.py has the same constant and writes it into split.json)
DATA_VERSION = "1.0.0"


def set_seed(seed: int):
    """Seed Python, NumPy and torch, so user sampling, negative sampling, init and dropout repeat from run to run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_sha() -> str:
    """The short git SHA of the code that is running, printed at the top of every training log.

    It ends in "-dirty" when tracked files have uncommitted changes, because then the SHA alone
    doesn't say what ran. Modal's containers have no .git, so remote.py passes the launching
    machine's SHA in NANOSASREC_GIT_SHA.
    """
    if os.environ.get("NANOSASREC_GIT_SHA"):
        return os.environ["NANOSASREC_GIT_SHA"]
    try:
        # run git in this file's folder, so the commit is this repository's wherever the script is launched from
        here = os.path.dirname(os.path.abspath(__file__))
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, cwd=here
        )
        if sha.returncode != 0:
            return "unknown"
        # exit code 1 means tracked files differ from HEAD (new, untracked files don't count)
        diff = subprocess.run(["git", "diff", "--quiet", "HEAD"], capture_output=True, timeout=5, cwd=here)
        dirty = diff.returncode == 1
        return sha.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Data loading and batch sampling
# ---------------------------------------------------------------------------


def load_data(
    data_dir: str, dataset: str
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]], Dict[int, List[int]], int, int, Dict[int, str]]:
    """Read the split that `python data.py --dataset <name>` wrote to data_dir/dataset/split.json.

    Each user's ratings are sorted by time. The last item is held out as the test item, the one
    before it as the validation item, and the rest is the training sequence (leave-one-out).
    Users and items are numbered from 1; item 0 is padding.

    Returns:
        user_train: user -> training item IDs, oldest first
        user_valid: user -> [validation item]
        user_test: user -> [test item]
        num_users, num_items: counts, so IDs run 1..num_users and 1..num_items
        item_id_map: item ID -> the dataset's own item ID (the MovieLens movie ID)
    """
    dataset_split_filepath = f"{data_dir}/{dataset}/split.json"
    assert os.path.exists(dataset_split_filepath), f"Run `python data.py --dataset {dataset}` first"
    with open(dataset_split_filepath) as f:
        dataset_split = json.load(f)
    # a split written by another version of data.py may hold other data under the same names
    saved_version = dataset_split.get("data_version", "none")
    assert saved_version == DATA_VERSION, (
        f"{dataset_split_filepath} was written by another version of data.py (data version {saved_version}, "
        f"now {DATA_VERSION}): re-run `python data.py --dataset {dataset}`"
    )
    # v1-v4 always validate and test, so they need data.py's default split
    assert dataset_split.get("split") == "train-valid-test", (
        f"v1-v4 need the train-valid-test split: re-run `python data.py --dataset {dataset}` without --split"
    )

    user_train = {int(k): v for k, v in dataset_split["user_train"].items()}
    user_valid = {int(k): v for k, v in dataset_split["user_valid"].items()}
    user_test = {int(k): v for k, v in dataset_split["user_test"].items()}
    # ... and one validation and one test item for every user. data.py holds nothing out of a history
    # with fewer than 3 items (v6+ skip such users)
    assert all(user_valid[user] and user_test[user] for user in user_train), (
        f"some users in {dataset_split_filepath} have fewer than 3 interactions, so no validation or test "
        "item: v1-v4 need at least 3 per user (v6+ skip such users)"
    )

    num_users: int = dataset_split["num_users"]
    num_items: int = dataset_split["num_items"]

    item_id_map = {int(k): v for k, v in dataset_split["item_id_map"].items()}

    print(f"Number Users: {num_users:,}\nNumber Items: {num_items:,}")
    return user_train, user_valid, user_test, num_users, num_items, item_id_map


def load_item_titles(data_dir: str, dataset: str, item_id_map: Dict[int, str]) -> Dict[int, str]:
    """Item ID -> movie title from titles.json, for the demo's readable output. Empty if the file is missing."""
    titles_path = f"{data_dir}/{dataset}/titles.json"
    if not os.path.exists(titles_path):
        return {}
    with open(titles_path) as f:
        raw_titles = json.load(f)
    return {idx: raw_titles[raw_id] for idx, raw_id in item_id_map.items() if raw_id in raw_titles}


def sample_batch(
    user_train: Dict[int, List[int]], num_users: int, num_items: int, max_len: int, batch_size: int, num_negs: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample batch_size distinct users and build one training batch.

    Each history is cut to its last max_len items and left-padded with 0. The input is seq[:-1] and
    the targets are seq[1:], so position t is trained to predict item t + 1. Each user also gets
    num_negs random items from outside their training history as negatives, shared by every
    position. They are drawn with replacement, so one can appear twice.

    Returns NumPy int64 arrays (torch.as_tensor turns them into LongTensors without a copy on CPU):
        input_seq: (batch_size, max_len - 1) item IDs the model reads
        pos_seq: (batch_size, max_len - 1) the next item at each position, 0 where padded
        neg_seq: (batch_size, num_negs) the user's negatives
    """
    # 1. Sample users
    # NOTE: random.sample is 'without replacement', gives unique users
    batch_users = random.sample(range(1, num_users + 1), k=batch_size)

    # 2. Pre-allocate matrices in memory of type int64 which is equal to torch LongTensor later
    # NOTE: max_len - 1 columns: the first item is only ever an input and the last only ever a target
    input_seq_batch = np.zeros((batch_size, max_len - 1), dtype=np.int64)
    target_pos_seq_batch = np.zeros((batch_size, max_len - 1), dtype=np.int64)
    # NOTE: We sample a set of negatives per user that get reused for each position/target combination
    target_neg_seq_batch = np.zeros((batch_size, num_negs), dtype=np.int64)

    # each record in the batch is a user sampled
    for i, user_id in enumerate(batch_users):
        user_seq: List[int] = user_train[user_id]

        # Convert to set once to be more performant
        # in python 'item in list' is O(N) -> slow. 'item in set' is O(1) -> instant.
        # we check against the whole training history, not only the last max_len items. The validation
        # and test items can still be drawn: leaving them out would tell the model the answer.
        seen_items = set(user_seq)

        # 3. Handle sequence padding or truncation depending on length of sequence
        user_seq_len = len(user_seq)
        if user_seq_len >= max_len:
            # Keep only the 'max_len' most recent interactions
            # NOTE: the sequence is ordered by time starting with oldest to newest
            user_seq = user_seq[user_seq_len - max_len :]
        else:
            # Pad with 0 on the left, so the most recent item is always in the last column
            user_seq = [0] * (max_len - user_seq_len) + user_seq

        # 4. Shift by one: position t reads the items up to t and is trained to predict item t + 1
        input_user_seq = user_seq[:-1]
        target_user_seq = user_seq[1:]

        # 5. Draw num_negs negatives for this user by rejection sampling: draw random items and keep
        # the ones outside the user's history, until there are num_negs
        user_negs = np.zeros(num_negs, dtype=np.int64)

        # Rejection sampling loop
        count = 0
        while count < num_negs:
            # Sample a block of random IDs in C-speed, then filter in python.
            # Uses NumPy's global RNG so set_seed(...) controls sampling.
            # NOTE: `num_items + 1` is due to exclusive nature of randint on the high side so all item ids are included
            # NOTE: we start with 1 in randint since 0 is the padding ID
            samples = np.random.randint(1, num_items + 1, size=num_negs - count)
            for s in samples:
                if s not in seen_items:
                    user_negs[count] = s
                    count += 1
                    if count == num_negs:
                        break

        # 6. Move local sequences into the batch matrices
        input_seq_batch[i, :] = input_user_seq
        target_pos_seq_batch[i, :] = target_user_seq
        target_neg_seq_batch[i, :] = user_negs

    return input_seq_batch, target_pos_seq_batch, target_neg_seq_batch


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


# HSTU's init std for the item embeddings (Zhai et al. 2024)
HSTU_INIT_STD = 0.02


def init_weights(module: nn.Module):
    """Glorot uniform for linear layers, with zero biases, as in v1-v3.

    LayerNorm keeps PyTorch's default (weight 1, bias 0). The embedding tables are started by
    init_embeddings.
    """
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def init_embeddings(item_table: nn.Embedding, position_table: nn.Embedding):
    """HSTU's embedding init (Zhai et al. 2024), the same in v4-v7 and v8+.

    Items: a normal with std 0.02, cut at 2 std (which leaves a std of 0.018), and a zero padding
    row. The model multiplies them by sqrt(d) going in, as v1-v3 and HSTU do, and scores items
    against the unscaled table. Positions: Xavier normal, which is Glorot's init drawn from a
    normal with std sqrt(2 / (rows + columns)).

    v1-v3 start both tables with Glorot uniform, TensorFlow's default in the code released with the
    SASRec paper. Its std depends on the catalog size: 0.024 for the items on ML-1M, 0.0086 on ML-20M. HSTU's
    std is the same on every dataset. Both are far below PyTorch's default for an embedding table,
    N(0, 1), which trains much more slowly (DETAILS.md, "Why embedding tables start small").
    """
    nn.init.trunc_normal_(item_table.weight, std=HSTU_INIT_STD, a=-2 * HSTU_INIT_STD, b=2 * HSTU_INIT_STD)
    if item_table.padding_idx is not None:
        item_table.weight.data[item_table.padding_idx].zero_()
    nn.init.xavier_normal_(position_table.weight)


class SelfAttention(nn.Module):
    """Multi-head causal self-attention.

    Each position scores itself and every earlier position with softmax(Q Kᵀ / sqrt(head_dim)) and
    takes that weighted mix of their values. Each head works in its own head_dim slice of
    embedding_dim, which must divide by num_heads. Dropout on the attention weights hides a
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

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, key_value_input: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Scaled Dot-Product Self-Attention.

        Args:
            x (torch.Tensor): input for the queries, of shape (batch_size, seq_len, embedding_dim)
            mask (torch.Tensor): boolean tensor of shape (batch_size, 1, seq_len, seq_len), True where a
                position (row) may not attend to another (column). Built in SASRec.forward.
            key_value_input (torch.Tensor, optional): input for the keys and values, of
                shape (batch_size, seq_len, embedding_dim). Defaults to x, so queries, keys and values
                all read the same tensor. AttentionBlock passes a different tensor only for
                --attention-block-kv-from input, where the queries read LayerNorm(x) and the keys
                and values read x.

        Returns:
            torch.Tensor: attended input tensor of shape (batch_size, seq_len, embedding_dim)
        """
        # input tensor x is of shape (batch_size, seq_len, embedding_dim)
        batch_size, seq_len, embedding_dim = x.size()
        # keys and values read the same tensor as the queries unless told otherwise
        key_value_input = x if key_value_input is None else key_value_input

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
        key = self.key_proj(key_value_input)  # (batch_size, seq_len, embedding_dim)
        key = key.view(batch_size, seq_len, self.num_heads, head_dim).transpose(
            1, 2
        )  # (batch_size, num_heads, seq_len, head_dim)
        # transpose key for future matrix multiply so dimensions line up with query tensor
        key = key.transpose(-2, -1)  # (batch_size, num_heads, head_dim, seq_len)

        # value linear layer transforms each position into "what do I pass along when attended to?"
        value = self.value_proj(key_value_input)  # (batch_size, seq_len, embedding_dim)
        value = value.view(batch_size, seq_len, self.num_heads, head_dim).transpose(
            1, 2
        )  # (batch_size, num_heads, seq_len, head_dim)

        # matrix multiply aka dot product produces scores between each position and all others showing affinity
        # this creates a square matrix where each position pair generates a score, the diagonal being with itself
        # large values in each signed direction mean position pairs are compatible or incompatible
        # NOTE: sqrt is used to keep values not too extreme for softmax, preventing saturation
        attn_scores = torch.matmul(query, key) / math.sqrt(head_dim)  # (batch_size, num_heads, seq_len, seq_len)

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
    """One Transformer block: self-attention, then a feed-forward network.

    By default it is pre-LayerNorm, x + Dropout(sublayer(LayerNorm(x))), the formula in the SASRec
    paper. residual_from and kv_from rewire it the way the authors' released code does, to compare
    the two (CURRICULUM v4 and v5); the comments in __init__ explain each wire.
    """

    def __init__(
        self,
        dropout_rate: float,
        embedding_dim: int,
        num_heads: int = 1,
        ffn_dim: Optional[int] = None,
        ffn_activation: Literal["relu", "gelu"] = "relu",
        residual_from: Literal["input", "normed"] = "input",
        kv_from: Literal["normed", "input"] = "normed",
    ):

        super().__init__()

        # How the block is wired (CURRICULUM v4 and v5). Each sublayer (attention, then the
        # feed-forward network) normalizes its input x, transforms it, and adds the result back:
        #     pre-LN, the defaults:   x + sublayer(LayerNorm(x))
        # That is the formula in the SASRec paper (Kang & McAuley 2018, Section III-C). The authors'
        # released code changes two wires, and each flag here flips one of them:
        #   residual_from="normed": add the output back onto LayerNorm(x) instead of x, for both
        #     sublayers. The running sum x that the blocks add to (the residual stream) is then
        #     re-normalized at every block.
        #   kv_from="input": attention's keys and values read x; only the queries read LayerNorm(x).
        # Both flipped is the authors' code. On ML-20M it collapses from 8 blocks, and so does
        # either flag on its own (CURRICULUM v5).
        self.is_residual_from_normed = residual_from == "normed"
        self.is_kv_from_input = kv_from == "input"

        # determine feed-forward network arguments
        ffn_hidden_dim = ffn_dim or embedding_dim
        ffn_activation_module = nn.GELU() if ffn_activation == "gelu" else nn.ReLU()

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

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: (batch_size, seq_len, embedding_dim) -> the same shape. mask as in SelfAttention."""
        # the queries always read LayerNorm(x); the keys and values may read x (--attention-block-kv-from)
        normed = self.norm_attn(x)
        y = self.attn(normed, mask=mask, key_value_input=x if self.is_kv_from_input else None)
        # dropout on the attention sublayer's output (the dropout on the attention weights is inside
        # SelfAttention)
        y = self.dropout_attn(y)
        # residual connection: add the input back so gradients can flow without going through attention.
        # pre-LN adds back x itself, so nothing inside the stack ever rescales the residual stream.
        x = (normed if self.is_residual_from_normed else x) + y
        # forward feed forward network with norm and dropout
        normed = self.norm_ffn(x)
        y = self.ffn(normed)
        y = self.dropout_ffn(y)
        # residual connection, wired the same way as the attention one
        return (normed if self.is_residual_from_normed else x) + y


# The release in which the model last changed what it computes or how it starts. Run names and
# saved arguments don't change with the code, so this is what stops a checkpoint from before such
# a change being resumed as if it came after it (resume_checkpoint). With the next such change,
# set it to the release that change will ship in.
# 1.0.0: the item embeddings are scaled by sqrt(d) going in, the embeddings start as HSTU's do,
# and attention hides padding.
WEIGHTS_VERSION = "1.0.0"


class SASRec(nn.Module):
    """SASRec with v4's refinements: HSTU's embedding init, reversed position embeddings, attention dropout
    and a configurable feed-forward network.

    The output at position t is the model's guess at the embedding of item t + 1, scored against
    items by a dot product with the same item embedding table.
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
        attention_block_residual_from: Literal["input", "normed"] = "input",
        attention_block_kv_from: Literal["normed", "input"] = "normed",
    ):

        super().__init__()

        # setup item and position embeddings tables to convert integers to dense vectors
        # +1 because item IDs are 1-indexed and index 0 is reserved for padding
        self.item_embedding_table = nn.Embedding(
            num_embeddings=num_items + 1, embedding_dim=embedding_dim, padding_idx=0
        )
        # max_seq_len - 1 because the shifted input/target split reduces sequence length by 1
        self.position_embedding_table = nn.Embedding(num_embeddings=max_seq_len - 1, embedding_dim=embedding_dim)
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
                    residual_from=attention_block_residual_from,
                    kv_from=attention_block_kv_from,
                )
                for _ in range(num_blocks)
            ]
        )
        # Glorot for the linear layers, then HSTU's init for the embeddings
        self.apply(init_weights)
        init_embeddings(self.item_embedding_table, self.position_embedding_table)
        # the causal triangle: True above the diagonal, where the column comes after the row, so no
        # position attends to a later one. It is the same for every batch, so it is built once here
        # and kept as a buffer. forward adds the padding to it.
        mask = torch.triu(torch.ones((max_seq_len - 1, max_seq_len - 1)), diagonal=1).bool()
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch_size, seq_len) item IDs, oldest first -> (batch_size, seq_len, embedding_dim).

        A user with fewer than seq_len items has item 0 in front as padding, e.g. [0, 0, 41, 7].
        """
        batch_size, seq_len = x.size()
        # True at the padding positions: the ones that hold item 0 instead of an item
        is_padding = x == 0  # (batch_size, seq_len)
        # convert item IDs to dense vectors and scale them by sqrt(d), as v1-v3 and HSTU do (after
        # Vaswani et al. 2017). The item table starts at std 0.018 (init_embeddings), so the items
        # go in at 0.12 per feature at d = 50 and 0.28 at d = 256, against 0.09 and 0.066 for the
        # positions. Items are scored against the unscaled table.
        item_embeddings = self.item_embedding_table(x)  # (batch_size, seq_len, embedding_dim)
        item_embeddings = item_embeddings * math.sqrt(item_embeddings.size(-1))
        # convert item positions to dense vectors
        # NOTE: Reversed positional indexing: index 0 is the most recent position, the one that
        # predicts. Huang (2025, arxiv: 2504.09596) argues positions should count back from the
        # item being predicted; reversing the window does that for the last position. Here every
        # sequence is left-padded to the same length, so forward indexing already gives the
        # prediction a fixed position (the last), and the two schemes are the same table with its rows
        # relabeled. Reversal matters when sequence lengths vary, e.g. with right padding or
        # unpadded batches.
        positions = torch.arange(seq_len - 1, -1, -1, device=x.device)
        position_embeddings = self.position_embedding_table(positions)  # (seq_len, embedding_dim)
        # add them together
        x = item_embeddings + position_embeddings  # automatic broadcast
        # apply dropout
        x = self.dropout_embedding(x)

        # Build the attention mask: what each position is not allowed to attend to.
        #
        # 1. Later positions. Position i is trained to predict item i + 1, so it must not see it.
        #    This is the causal mask, the same triangle for every user.
        #
        # 2. Padding. A batch is a rectangle, but users have different numbers of items, so a short
        #    history is filled up in front with item 0. A padding position is not something the user
        #    did. Its item embedding is zero, but it still has a position embedding, so the items
        #    after it would attend to it like any other position. Hiding it means a user's output
        #    is computed from their items and nothing else. This part differs from user to user.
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
            x = attn_block(x, mask=hidden)  # (batch_size, seq_len, embedding_dim)
        # final layer normalization since attention ends in residual add
        return self.final_norm(x)  # (batch_size, seq_len, embedding_dim)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(
    model: SASRec,
    user_train: Dict[int, List[int]],
    user_valid: Dict[int, List[int]],
    user_test: Dict[int, List[int]],
    num_users: int,
    num_items: int,
    max_len: int,
    device: torch.device,
    mode: str = "valid",
    topk: int = 10,
    eval_batch_size: int = 256,
) -> Tuple[float, float]:
    """Full-catalog HR@K and NDCG@K on the validation or test split.

    mode="valid" ranks the second-to-last item given the train history.
    mode="test" ranks the last item given the train + valid history.

    The ground truth is ranked against every item in the catalog except the ones
    already in the user's history (all of it, not only the items the model reads). Ranking against
    100 sampled negatives, as v1-v3 do, inflates the metrics and can change which model looks
    better (Krichene & Rendle, KDD 2020).
    """
    hrs, ndcgs = [], []
    eval_max_len = max_len - 1  # required to match training

    # Pre-build all user sequences and ground truths
    all_seqs = []
    all_gts = []
    all_seens = []
    for user in range(1, num_users + 1):
        user_seq = list(user_train[user])
        if mode == "test":
            user_seq = user_seq + user_valid[user]

        seq_len = len(user_seq)
        if seq_len >= eval_max_len:
            user_seq = user_seq[seq_len - eval_max_len :]
        else:
            user_seq = [0] * (eval_max_len - seq_len) + user_seq
        all_seqs.append(user_seq)

        # seen = every item the user interacted with before the ground truth, not only
        # the last max_len - 1 the model reads. These are masked out of the ranking, as in
        # eSASRec (Tikhonovich et al. 2025). This assumes no repeat consumption, which
        # holds for MovieLens: a repeated ground truth would be masked and count as a miss.
        if mode == "valid":
            all_gts.append(user_valid[user][0])
            all_seens.append(set(user_train[user]))
        else:
            all_gts.append(user_test[user][0])
            all_seens.append(set(user_train[user]) | set(user_valid[user]))

    # Pre-compute all item embeddings once, shared by every batch. Item ids start at 1
    # because 0 is padding, so row i holds item i + 1 and item id - 1 is its column.
    all_item_embs = model.item_embedding_table(
        torch.arange(1, num_items + 1, device=device)
    )  # (num_items, embedding_dim)

    # Process in batches
    for start in range(0, num_users, eval_batch_size):
        end = min(start + eval_batch_size, num_users)
        batch_gts = all_gts[start:end]
        batch_seens = all_seens[start:end]

        # Batched forward pass, the last position is the prediction
        input_batch = torch.tensor(all_seqs[start:end], dtype=torch.long, device=device)
        pred_batch = model(input_batch)[:, -1, :]  # (batch_size, embedding_dim)

        # Score every item for every user in the batch with one matmul
        scores_batch = torch.matmul(pred_batch, all_item_embs.T)  # (batch_size, num_items)

        # Mask seen items with one indexed assignment for the whole batch, instead of
        # one small tensor op per user. Each (row, col) pair is (user's row in the batch,
        # seen item's column).
        seen_rows, seen_cols = [], []
        for row, seen in enumerate(batch_seens):
            for item in seen:
                seen_rows.append(row)
                seen_cols.append(item - 1)
        scores_batch[
            torch.tensor(seen_rows, dtype=torch.long, device=device),
            torch.tensor(seen_cols, dtype=torch.long, device=device),
        ] = float("-inf")

        # Rank of the ground truth = how many other items score at least as high as it. A tie
        # counts against the model, so a model that gives every item the same score ranks its
        # targets last, not first.
        gt_indices = torch.tensor(batch_gts, dtype=torch.long, device=device) - 1  # item id -> column
        gt_scores = scores_batch[torch.arange(end - start, device=device), gt_indices]  # (batch_size,)
        # Written as "not <" so a NaN score counts as higher too. The count includes the ground
        # truth itself (it is not below its own score), hence the - 1.
        ranks = (~(scores_batch < gt_scores.unsqueeze(1))).sum(dim=1) - 1  # (batch_size,)

        # Convert ranks to metrics
        for rank in ranks.cpu().tolist():
            hrs.append(1.0 if rank < topk else 0.0)
            ndcgs.append((1.0 / math.log2(rank + 2)) if rank < topk else 0.0)

    # average across all users to get HR@ and NDCG@ metrics
    hr_at = sum(hrs) / num_users
    ndcg_at = sum(ndcgs) / num_users
    return hr_at, ndcg_at


def demo(user, model, user_train, user_valid, user_test, num_items, max_len, device, titles):
    """Print one user's recent history, held-out test item and the model's top 10 over the whole
    catalog, with seen items left out. A quick look at what the model learned, not a metric.
    """

    def name(item_id):
        return titles.get(item_id, f"item_{item_id}")

    # build input sequence (train + valid, same as test eval)
    user_seq = list(user_train[user]) + user_valid[user]
    max_len = max_len - 1
    if len(user_seq) >= max_len:
        user_seq = user_seq[-max_len:]
    else:
        user_seq = [0] * (max_len - len(user_seq)) + user_seq
    ground_truth = user_test[user][0]

    # score all items in catalog
    input_seq = torch.tensor(user_seq, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        output = model(input_seq)
        pred = output[:, -1, :]  # last position (1, embedding_dim)
        all_items = torch.arange(1, num_items + 1, device=device)
        all_emb = model.item_embedding_table(all_items)  # (num_items, embedding_dim)
        scores = (pred * all_emb).sum(dim=-1)  # (num_items,)

    # mask out seen items
    seen = set(user_train[user]) | set(user_valid[user])
    for item in seen:
        scores[item - 1] = float("-inf")  # -1 because items are 1-indexed, scores are 0-indexed

    # top 10
    top10 = (scores.topk(10).indices + 1).cpu().tolist()  # back to 1-indexed

    print(f"\n  Prediction demo (user {user}):")
    # the last items the model reads, ending with the validation item
    history = list(user_train[user]) + user_valid[user]
    print(f"    Recent history:  {', '.join(name(i) for i in history[-5:])}")
    print(f"    Ground truth:    {name(ground_truth)}")
    print("    Model top-10:")
    for rank, item_id in enumerate(top10, 1):
        marker = " <- hit" if item_id == ground_truth else ""
        print(f"      {rank:2d}. {name(item_id)}{marker}")
    print()


# ---------------------------------------------------------------------------
# Checkpoints: save and resume training runs
# ---------------------------------------------------------------------------
# Each run keeps its checkpoints in its own directory, named from the training arguments
# that change what the run computes and differ from their defaults, so adding a new flag
# doesn't rename existing runs. Re-running the same command finds that directory and
# continues from the latest checkpoint, after anything that kills the process: a crash,
# Ctrl-C, an out-of-memory kill, or a cloud preemption. A checkpoint holds the model, the
# optimizer, and the state of every random number generator training draws from, so a
# resumed run picks up exactly where it stopped. On CPU it then produces the same weights as a
# run that was never interrupted; on a GPU the last bits can differ (DETAILS.md, "When a
# resumed run matches exactly").

# Arguments that don't change the weights a run produces, so they are left out of
# the run name. Leaving out --epochs means a finished run can be extended by
# re-running it with a larger --epochs (the learning rate is constant). --data-dir says
# where the data is, not what it is: each checkpoint records what it is (checkpoint_data_id()).
ARGS_EXCLUDED_FROM_RUN_HASH = (
    "data_dir",
    "device",
    "epochs",
    "eval_every",
    "topk",
    "checkpoint_dir",
    "checkpoint_every",
)


def checkpoint_run_dir(checkpoint_dir: str, parser: ArgumentParser, args: Namespace) -> str:
    """Directory for this run's checkpoints, e.g. checkpoints/train_v4-ml-20m-seed42-3f9a1c2e."""
    # the arguments that change the weights and differ from their defaults
    config = {
        k: v for k, v in vars(args).items() if k not in ARGS_EXCLUDED_FROM_RUN_HASH and v != parser.get_default(k)
    }
    # Keep the first 8 hex characters (32 bits) of the hash: short enough to read in a path,
    # and long enough that two different configurations practically never share one.
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    name = os.path.splitext(os.path.basename(parser.prog))[0]
    return os.path.join(checkpoint_dir, f"{name}-{args.dataset}-seed{args.seed}-{digest}")


def checkpoint_data_id(data_dir: str, dataset: str) -> dict:
    """What a checkpoint records about its data: the split's name and a fingerprint of split.json.

    The fingerprint is the first 16 hex characters of the file's SHA-256. data.py writes the same
    bytes every time it runs on the same ratings with the same flags, so the fingerprint changes
    exactly when the data does: a subsample, ties in another order, other data under the same
    dataset name. v4 always trains on the train-valid-test split (load_data() checks).
    """
    with open(f"{data_dir}/{dataset}/split.json", "rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()[:16]
    return {"split": "train-valid-test", "fingerprint": fingerprint}


def save_checkpoint(
    directory: str, epoch: int, model: nn.Module, optimizer: torch.optim.Optimizer, args: Namespace, data: dict
):
    """Save the state after `epoch` completed epochs as epoch_XXXX.pt. `data` is checkpoint_data_id() of the
    training data."""
    os.makedirs(directory, exist_ok=True)
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "weights_version": WEIGHTS_VERSION,  # resume_checkpoint() checks it
        "data": data,  # resume_checkpoint() checks it
        "git_sha": get_git_sha(),  # the commit that saved this file. Nothing checks it: it is here to be read
        "optimizer": optimizer.state_dict(),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
        },
        "args": vars(args),  # resume_checkpoint() checks these against the current arguments
    }
    path = os.path.join(directory, f"epoch_{epoch:04d}.pt")
    # Write to a temporary file, then rename. A crash or preemption mid-write leaves
    # only a .tmp file, which resume_checkpoint() ignores, never a truncated checkpoint.
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def resume_checkpoint(
    directory: str, model: nn.Module, optimizer: torch.optim.Optimizer, args: Namespace, data: dict
) -> int:
    """Restore the latest checkpoint in `directory`, if any. Returns the number of completed epochs.

    First check that the checkpoint was written with the same arguments. The run name leaves
    out arguments at their defaults, so a run written before a default changed has the same
    name as a new run with the new default; this stops it resuming. A checkpoint saved under
    another WEIGHTS_VERSION is refused too, and so is one trained on other data than `data`
    (checkpoint_data_id() of the data that was loaded).
    """
    paths = sorted(glob.glob(os.path.join(directory, "epoch_*.pt")), reverse=True)
    # A longer run of the same command may have saved later epochs here. A run asked for fewer
    # epochs must not load them, or it would report their metrics as its own. A checkpoint's file
    # name is epoch_XXXX.pt.
    paths = [p for p in paths if int(os.path.basename(p)[len("epoch_") : -len(".pt")]) <= args.epochs]
    for path in paths:
        try:
            # weights_only=False because the RNG states include NumPy arrays and tuples.
            # These are files this code wrote, not untrusted downloads.
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:  # e.g. a file cut short by a crash outside the rename window
            print(f"WARNING: skipping unreadable checkpoint {path}: {e}")
            continue
        saved, current = state["args"], vars(args)
        changed = {
            k: (saved[k], current[k])
            for k in saved.keys() & current.keys()
            if k not in ARGS_EXCLUDED_FROM_RUN_HASH and saved[k] != current[k]
        }
        # an argument this script no longer has: the checkpoint comes from older code
        removed = sorted(k for k in saved.keys() - current.keys() if k not in ARGS_EXCLUDED_FROM_RUN_HASH)
        if changed or removed:
            details = [f"{k}: {old!r} -> {new!r}" for k, (old, new) in sorted(changed.items())]
            details += [f"{k}: {saved[k]!r} -> no longer an argument" for k in removed]
            raise ValueError(
                f"{path} was saved with different arguments ({', '.join(details)}), probably because a "
                "default changed or the code is newer than the checkpoint. Delete its run directory or "
                "pass a new --checkpoint-dir to start fresh."
            )
        # checkpoints record a version since 1.0.0, so one without is older
        saved_version = state.get("weights_version", "none (before 1.0.0)")
        if saved_version != WEIGHTS_VERSION:
            raise ValueError(
                f"{path} was saved under weights version {saved_version}, and this model's weights last changed "
                f"in {WEIGHTS_VERSION}, so its weights compute something else here. Delete its run directory or "
                "pass a new --checkpoint-dir to start fresh, or check out the code that trained it."
            )
        # Neither the run name nor the saved arguments say what the data was. Without this check, the same
        # command on another copy of the dataset would resume the first copy's checkpoints, train nothing
        # more, and print test metrics for a model that never saw this data. Checkpoints record their data
        # since 1.0.1; one without is from 1.0.0 and is accepted, with a note.
        saved_data = state.get("data")
        if saved_data is None:
            print(
                f"NOTE: {path} doesn't record its data (saved before 1.0.1), so nothing checks it was trained "
                "on this data"
            )
        elif saved_data != data:
            raise ValueError(
                f"{path} was trained on other data (split {saved_data['split']}, fingerprint "
                f"{saved_data['fingerprint']}) than the data loaded here (split {data['split']}, fingerprint "
                f"{data['fingerprint']}). Pass a new --checkpoint-dir to train on this data, or put back the "
                f"data the run was trained on (data.py --split {saved_data['split']} on the same ratings)."
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])  # moves optimizer state to the parameters' device
        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        if rng["mps"] is not None and torch.backends.mps.is_available():
            torch.mps.set_rng_state(rng["mps"])
        print(f"Resumed from {path} ({state['epoch']} epochs completed)")
        return state["epoch"]
    print(f"No checkpoint in {directory}, starting from scratch")
    return 0


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def main():
    """Train v4 with the command-line settings, validate every --eval-every epochs, then report
    test metrics once and run the demo.

    Re-running the same command resumes from the latest checkpoint.
    """
    parser = argparse.ArgumentParser(description="nanoSASRec train v4")
    parser.add_argument("--dataset", type=str, default="ml-1m", choices=DATASETS, help="Dataset to use")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--batch-size", type=int, default=128, help="Number of examples per batch")
    parser.add_argument(
        "--max-len",
        type=int,
        default=200,
        help="Items kept per user: the model reads the last max_len - 1 and predicts the next",
    )
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--dim", type=int, default=50, help="Embedding dimension size")
    parser.add_argument(
        "--ffn-dim", type=int, default=None, help="feed-forward network hidden dimension size (default: embedding dim)"
    )
    parser.add_argument(
        "--ffn-activation", type=str, default="relu", choices=["relu", "gelu"], help="feed-forward network activation"
    )
    parser.add_argument("--blocks", type=int, default=2, help="Number of attention blocks")
    parser.add_argument("--heads", type=int, default=1, help="Number of attention heads")
    # How each attention block is wired (CURRICULUM v4 and v5). The defaults are pre-LN,
    # x + sublayer(LayerNorm(x)). Flipping both flags gives the SASRec authors' released code.
    parser.add_argument(
        "--attention-block-residual-from",
        type=str,
        default="input",
        choices=["input", "normed"],
        help="What each sublayer's output is added back onto: its input x (pre-LN) or LayerNorm(x) "
        "(the SASRec authors' code)",
    )
    parser.add_argument(
        "--attention-block-kv-from",
        type=str,
        default="normed",
        choices=["normed", "input"],
        help="What attention's keys and values read: LayerNorm(x) like the queries (pre-LN) or the block input x "
        "(the SASRec authors' code)",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for optimizer during training")
    parser.add_argument("--epochs", type=int, default=200, help="Number of epochs for training")
    parser.add_argument("--num-negatives", type=int, default=256, help="Number of negatives to sample for training")
    parser.add_argument("--topk", type=int, default=10, help="Cutoff for HR@K and NDCG@K")
    parser.add_argument("--eval-every", type=int, default=20, help="Evaluate every N epochs")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run computation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--checkpoint-dir", type=str, default="checkpoints", help="Root directory for resumable checkpoints"
    )
    parser.add_argument(
        "--checkpoint-every", type=int, default=5, help="Save a checkpoint every N epochs (0 to disable)"
    )
    args = parser.parse_args()
    # A flag outside its range would fail later with an unrelated error (a division by zero, a tensor shape
    # that doesn't fit) or train nothing, so stop here with a message that names it (parser.error prints it
    # and exits). --max-len needs one item to read and one to predict.
    minimums = {"batch_size": 1, "max_len": 2, "dim": 1, "heads": 1, "num_negatives": 1, "topk": 1, "eval_every": 1}
    for name, minimum in minimums.items():
        if getattr(args, name) < minimum:
            parser.error(f"--{name.replace('_', '-')} must be {minimum} or more, got {getattr(args, name)}")
    # each attention head gets dim / heads of the embedding's dimensions
    if args.dim % args.heads:
        parser.error(f"--dim must be divisible by --heads, got --dim {args.dim} and --heads {args.heads}")
    print(f"\n{'=' * 60}")
    print(f"  {parser.description} (git: {get_git_sha()})")
    print(f"{'=' * 60}")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    print(f"{'=' * 60}\n")

    # set seed across python, numpy, and torch
    set_seed(args.seed)

    # Determine device
    device = torch.device(args.device)
    if torch.cuda.is_available() and args.device == "cpu":
        print("WARNING: CUDA is available but running on CPU. Use --device cuda for faster training.")

    # Load pre-processed dataset with train, validation, test splits
    user_train, user_valid, user_test, num_users, num_items, item_id_map = load_data(args.data_dir, args.dataset)
    print("Dataset Lengths:", len(user_train), len(user_valid), len(user_test))
    if args.batch_size > num_users:  # a batch is that many distinct users
        parser.error(f"--batch-size {args.batch_size} is more than the {num_users:,} users to draw a batch from")
    # load titles for future demos
    titles = load_item_titles(args.data_dir, args.dataset, item_id_map)

    # Init SASRec model with hyperparams
    model = SASRec(
        num_items=num_items,
        max_seq_len=args.max_len,
        dropout_rate=args.dropout,
        embedding_dim=args.dim,
        num_blocks=args.blocks,
        num_heads=args.heads,
        ffn_dim=args.ffn_dim,
        ffn_activation=args.ffn_activation,
        attention_block_residual_from=args.attention_block_residual_from,
        attention_block_kv_from=args.attention_block_kv_from,
    )
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    model = model.to(device)

    # create and setup Adam optimizer
    # betas=(0.9, 0.98) from Vaswani et al. (2017), PyTorch default is (0.9, 0.999)
    optimizer = Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
    # an "epoch" is num_users // batch_size batches of randomly drawn users: about one pass, not each user exactly once
    batches_per_epoch = num_users // args.batch_size
    print("Estimate batches per epoch:", batches_per_epoch)

    # Resume from this run's latest checkpoint, if there is one (e.g. after a cloud GPU is preempted; see remote.py).
    # Same arguments -> same run directory, so re-running the same command continues where it left off.
    run_checkpoint_dir = checkpoint_run_dir(args.checkpoint_dir, parser, args)
    # each checkpoint records which data it was trained on, so a run never continues one trained on other data
    data_id = checkpoint_data_id(args.data_dir, args.dataset)
    start_epoch = resume_checkpoint(run_checkpoint_dir, model, optimizer, args, data_id)

    # Training loop
    for epoch in range(start_epoch, args.epochs):
        # enter train mode for model to update model params
        model.train()
        # sum the loss over the epoch's batches, to log its average at the end
        epoch_loss = 0.0
        # iterate over batches per epoch and update model parameters given loss
        for batch_idx in range(batches_per_epoch):
            # Zero out the last loop's gradient accumulations
            optimizer.zero_grad()

            # One batch: each row is one sampled user. input_seq and pos_seq are (batch_size, max_len - 1);
            # pos_seq is input_seq shifted by one, so column t holds the item position t should predict.
            # neg_seq is (batch_size, num_negs): one set of negatives per user, shared by every position.
            input_seq, pos_seq, neg_seq = sample_batch(
                user_train,
                num_users=num_users,
                num_items=num_items,
                max_len=args.max_len,
                batch_size=args.batch_size,
                num_negs=args.num_negatives,
            )

            # Convert numpy int64 arrays to torch LongTensors
            input_seq = torch.as_tensor(input_seq).to(device)  # (batch_size, seq_len)
            pos_seq = torch.as_tensor(pos_seq).to(device)  # (batch_size, seq_len)
            neg_seq = torch.as_tensor(neg_seq).to(device)  # (batch_size, num_negs)

            # Determine embeddings for input, positive and negative sequences
            output_embedding_seq = model.forward(input_seq)  # (batch_size, seq_len, embedding_dim)
            pos_embedding_seq = model.item_embedding_table(pos_seq)  # (batch_size, seq_len, embedding_dim)
            neg_embedding_seq = model.item_embedding_table(neg_seq)  # (batch_size, num_negs, embedding_dim)

            # Score the candidates (the scores are also called logits). For the positive, multiply each
            # position's output by its own target's embedding and sum over the embedding dimension: one
            # score per position.
            pos_logits_seq = torch.multiply(output_embedding_seq, pos_embedding_seq).sum(
                dim=-1
            )  # (batch_size, seq_len)
            # For the negatives, every position is scored against every one of the user's negatives. The
            # output is (batch_size, seq_len, dim) and the negatives are (batch_size, num_negs, dim), so
            # transpose(1, 2) turns the negatives into (batch_size, dim, num_negs) and the matmul gives
            # one score for each (position, negative) pair.
            neg_logits_seq = torch.matmul(
                output_embedding_seq, neg_embedding_seq.transpose(1, 2)
            )  # (batch_size, seq_len, num_negs)

            # Calculate Sampled Softmax (SSM) loss
            # Loss: -log( exp(score_pos) / (exp(score_pos) + sum(exp(score_neg))) )
            # NOTE: the version used below is numerically unstable: exp(x) overflows float32 above
            # about 88 (inf / inf gives NaN), and a probability below about 1e-45 rounds to 0, whose
            # log is -inf. The init keeps the first scores small, so this won't happen early in
            # training, but it could later as the model becomes more confident. Multiplying by the
            # padding mask below doesn't hide it: NaN * 0 and inf * 0 are both NaN. v7+ use the
            # stable logsumexp form (sasrec/loss.py).
            neg_seq_logits_exp_sum = neg_logits_seq.exp().sum(dim=-1)  # (batch_size, seq_len)
            pos_seq_logits_exp = pos_logits_seq.exp()  # (batch_size, seq_len)
            loss = -torch.log(
                pos_seq_logits_exp / (pos_seq_logits_exp + neg_seq_logits_exp_sum)
            )  # (batch_size, seq_len)
            # Below would be the more stable version than above but not as easy to read
            # -----
            # stack positive and negatives together: (batch_size, seq_len, 1 + num_negs)
            # logits_seq = torch.cat([pos_logits_seq.unsqueeze(dim=-1), neg_logits_seq], dim=-1)
            # logsumexp across candidates, then subtract the positive score
            # loss = torch.logsumexp(logits_seq, dim=-1) - pos_logits_seq
            # -----

            # Apply mask to remove positions that have padding values as positive targets
            # which are invalid targets and add noise to the loss signal
            # Example:
            # original (padded):  [0, 0, 0, A, B, C]
            #             input:  [0, 0, 0, A, B]     (padded[:-1])
            #            target:  [0, 0, A, B, C]     (padded[1:])
            mask = pos_seq != 0  # True where the target is a real item, False where it is padding (0)
            loss = loss * mask
            # preserves averaging with variable padded sequences over only valid positions
            ssml = loss.sum() / mask.sum()
            # Conduct backwards propagation and update parameters
            ssml.backward()
            optimizer.step()
            # add this batch's loss to the epoch total
            epoch_loss += ssml.item()

        # log loss and periodically do evaluation
        if (epoch + 1) % args.eval_every == 0 or (epoch + 1) == args.epochs:
            # perform evaluation for HR@K and NDCG@K
            model.eval()
            with torch.no_grad():
                hr, ndcg = evaluate(
                    model=model,
                    user_train=user_train,
                    user_valid=user_valid,
                    user_test=user_test,
                    num_users=num_users,
                    num_items=num_items,
                    max_len=args.max_len,
                    device=device,
                    mode="valid",
                    topk=args.topk,
                )
            # log metrics and loss so far
            avg_loss = epoch_loss / batches_per_epoch
            ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
            print(
                f"[{ts}] [Epoch {epoch + 1}/{args.epochs}] "
                f"Avg loss: {avg_loss:.4f} (~{math.exp(-avg_loss):.1%} correct) | "
                f"HR@{args.topk}: {hr:.4f} NDCG@{args.topk}: {ndcg:.4f}"
            )
        else:
            # log loss so far
            avg_loss = epoch_loss / batches_per_epoch
            ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
            print(
                f"[{ts}] [Epoch {epoch + 1}/{args.epochs}] "
                f"Avg loss: {avg_loss:.4f} (~{math.exp(-avg_loss):.1%} correct)"
            )

        # save everything needed to resume from here, including the RNG states
        if args.checkpoint_every and ((epoch + 1) % args.checkpoint_every == 0 or (epoch + 1) == args.epochs):
            save_checkpoint(run_checkpoint_dir, epoch + 1, model, optimizer, args, data_id)

    # test set evaluation
    model.eval()
    with torch.no_grad():
        test_hr, test_ndcg = evaluate(
            model,
            user_train,
            user_valid,
            user_test,
            num_users,
            num_items,
            args.max_len,
            device,
            mode="test",
            topk=args.topk,
        )
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(
        f"[{ts}] [Epochs {args.epochs}] Test metrics: HR@{args.topk}: {test_hr:.4f} NDCG@{args.topk}: {test_ndcg:.4f}"
    )

    # Run playful demo to showcase predictions
    if titles:
        # find a user with decent history
        eligible_users = [u for u in range(1, num_users + 1) if len(user_train[u]) >= 20]
        demo_user = random.choice(eligible_users) if eligible_users else None
        # run demo
        if demo_user:
            demo(demo_user, model, user_train, user_valid, user_test, num_items, args.max_len, device, titles)


if __name__ == "__main__":
    main()

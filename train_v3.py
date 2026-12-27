"""
train_v3.py - SASRec + Generalized Binary Cross-Entropy (gBCE)

Single-file implementation of Self-Attentive Sequential Recommendation (SASRec)
with gBCE loss to correct overconfidence from negative undersampling.

Run using the command: `uv run python train_v3.py --epochs 200 --eval-every 20`
Be sure to specify the device you want to run on using the --device argument.

References:
    - Kang & McAuley, ICDM 2018 (arxiv: 1808.09781) - SASRec architecture. The authors also released code with
      the paper. Where the paper leaves something out (the starting weights, padding in attention), this
      script follows that code. The comments call it "the SASRec authors' code".
    - Glorot & Bengio, AISTATS 2010 (PMLR 9:249-256) - Glorot uniform init, which the SASRec authors' code starts from
    - Petrov & Macdonald, RecSys 2023 Best Full Paper (arxiv: 2308.07192) - gBCE loss
    - Petrov & Macdonald, ACM TORS 2025 (doi: 10.1145/3699521) - journal version, adds a calibration analysis
"""

import argparse
import json
import math
import os
import random
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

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


def init_weights(module: nn.Module):
    """Glorot uniform init for embeddings and linear layers, as in the SASRec authors' code.

    Each weight is drawn uniformly from ±sqrt(6 / (rows + columns)) (Glorot & Bengio 2010; PyTorch
    names it after Xavier Glorot, nn.init.xavier_uniform_), and biases start at zero. The paper
    doesn't describe an init; this is what its released code does, through TensorFlow's defaults.
    LayerNorm keeps PyTorch's default (weight 1, bias 0), and the padding row stays zero.

    Left alone, PyTorch would start both embedding tables at N(0, 1), about 40 times larger than
    the item table is here on ML-1M (std 0.024). CURRICULUM v1 shows what that costs.
    """
    if isinstance(module, (nn.Embedding, nn.Linear)):
        nn.init.xavier_uniform_(module.weight)
    if isinstance(module, nn.Embedding) and module.padding_idx is not None:
        module.weight.data[module.padding_idx].zero_()
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


class SelfAttention(nn.Module):
    """Multi-head causal self-attention.

    Each position scores itself and every earlier position with softmax(Q Kᵀ / sqrt(head_dim)) and
    takes that weighted mix of their values. Each head works in its own head_dim slice of
    embedding_dim, which must divide by num_heads.

    The mask says what each position may not attend to: later positions, and padding.
    SASRec.forward builds it and explains why.
    """

    def __init__(self, embedding_dim: int, num_heads: int = 1):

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

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Scaled Dot-Product Self-Attention.

        Args:
            x (torch.Tensor): input tensor of shape (batch_size, seq_len, embedding_dim)
            mask (torch.Tensor): boolean tensor of shape (batch_size, 1, seq_len, seq_len), True where a
                position (row) may not attend to another (column). Built in SASRec.forward.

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

        # apply the boolean mask: later positions and padding are hidden (SASRec.forward builds it)
        # NOTE: its dimension of size 1 broadcasts over the heads in masked_fill
        # negative infinity on the tensor entries marked as true means softmax later will turn these into exactly 0
        attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        # softmax converts raw attention scores to be a normalized probability distribution over all positions
        # it normalizes across the "key" dimension so each "query" position's attention weight sums to 1
        attn_weights = torch.softmax(attn_scores, dim=-1)  # (batch_size, num_heads, seq_len, seq_len)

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
    """One pre-LayerNorm Transformer block: x + Dropout(Attention(LayerNorm(x))), then
    x + Dropout(FFN(LayerNorm(x))).

    Each output is added back onto x itself, the formula in the SASRec paper. CURRICULUM v4 shows
    how the authors' released code wires it differently.
    """

    def __init__(self, dropout_rate: float, embedding_dim: int, num_heads: int = 1):

        super().__init__()

        # setup layers
        # attention layers
        self.norm_attn = nn.LayerNorm(normalized_shape=embedding_dim)
        self.attn = SelfAttention(embedding_dim=embedding_dim, num_heads=num_heads)
        self.dropout_attn = nn.Dropout(p=dropout_rate)
        # feed-forward network layers
        self.norm_ffn = nn.LayerNorm(normalized_shape=embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=True),
            nn.ReLU(),
            nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=True),
        )
        self.dropout_ffn = nn.Dropout(p=dropout_rate)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: (batch_size, seq_len, embedding_dim) -> the same shape. mask as in SelfAttention."""
        y = self.norm_attn(x)
        y = self.attn(y, mask=mask)
        y = self.dropout_attn(y)
        x = x + y  # residual connection: add original input back so gradients can flow through unchanged
        # forward feed forward network
        y = self.norm_ffn(x)
        y = self.ffn(y)
        y = self.dropout_ffn(y)
        return x + y  # residual connections


class SASRec(nn.Module):
    """SASRec (Kang & McAuley 2018): item embeddings plus learned position embeddings, a stack of
    causal attention blocks, then a final LayerNorm.

    The output at position t is the model's guess at the embedding of item t + 1. Items are scored
    by a dot product with the same item embedding table, so input and output share one set of
    item vectors.
    """

    def __init__(
        self,
        num_items: int,
        max_seq_len: int,
        dropout_rate: float,
        embedding_dim: int,
        num_blocks: int = 2,
        num_heads: int = 1,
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
                AttentionBlock(dropout_rate=dropout_rate, embedding_dim=embedding_dim, num_heads=num_heads)
                for _ in range(num_blocks)
            ]
        )
        # Glorot uniform init, as in the SASRec authors' code (see init_weights)
        self.apply(init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch_size, seq_len) item IDs, oldest first -> (batch_size, seq_len, embedding_dim).

        A user with fewer than seq_len items has item 0 in front as padding, e.g. [0, 0, 41, 7].
        """
        batch_size, seq_len = x.size()
        # True at the padding positions: the ones that hold item 0 instead of an item
        is_padding = x == 0  # (batch_size, seq_len)
        # convert item IDs to dense vectors
        item_embeddings = self.item_embedding_table(x)  # (batch_size, seq_len, embedding_dim)
        # scale them by sqrt(embedding_dim), as the SASRec authors' code does (after Vaswani et al. 2017).
        # Glorot starts the item table small, and the scale puts the item embeddings at about twice the
        # size of the position embeddings going in. Items are scored against the unscaled table.
        item_embeddings = item_embeddings * math.sqrt(item_embeddings.size(-1))
        # convert item positions to dense vectors
        positions = torch.arange(seq_len, device=x.device)
        position_embeddings = self.position_embedding_table(positions)  # (seq_len, embedding_dim)
        # add them together
        embeddings = item_embeddings + position_embeddings  # automatic broadcast
        # apply dropout
        embeddings = self.dropout_embedding(embeddings)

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
        # True = hidden. Start with the causal triangle: True above the diagonal, where the column
        # comes after the row. v4 moves this triangle to a registered buffer.
        hidden = torch.triu(torch.ones((seq_len, seq_len), device=x.device), diagonal=1).bool()
        # Then hide every padding column. unsqueeze(1) lines is_padding up with the columns, so it
        # applies to every row.
        hidden = hidden | is_padding.unsqueeze(1)  # (batch_size, seq_len, seq_len)
        # torch.eye is True on the diagonal, where a position meets itself, and False elsewhere.
        # ~ flips that: False on the diagonal, True elsewhere. So "& ~eye" sets the diagonal to
        # False (not hidden) and leaves every other entry as it was.
        hidden = hidden & ~torch.eye(seq_len, dtype=torch.bool, device=x.device)
        # every attention head uses the same mask: add a dimension of size 1 for the heads
        hidden = hidden.unsqueeze(1)  # (batch_size, 1, seq_len, seq_len)

        # process through entire module list of attention blocks
        x = embeddings
        for attn_block in self.attn_blocks:
            x = attn_block(x, mask=hidden)  # (batch_size, seq_len, embedding_dim)
        # final layer normalization since attention ends in residual add
        return self.final_norm(x)  # (batch_size, seq_len, embedding_dim)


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
) -> Tuple[float, float]:
    """Sampled HR@K and NDCG@K, the SASRec paper's protocol.

    The held-out item is ranked against 100 random items that aren't in the history before it.
    mode="valid" reads the training history and ranks the validation item; mode="test" reads
    train + validation and ranks the test item. Fast, but sampled metrics run higher than ranking
    the whole catalog and can reorder models (Krichene & Rendle 2020), so v4 ranks the full catalog.

    Returns:
        (HR@K, NDCG@K), averaged over all users
    """
    hrs, ndcgs = [], []
    eval_max_len = max_len - 1  # required to match training
    for user in range(1, num_users + 1):
        # generate user sequence based on mode
        user_seq = list(user_train[user])  # copy
        if mode == "test":
            # for test mode, add validation sequence to train
            user_seq = user_seq + user_valid[user]

        # pad to max sequence length
        seq_len = len(user_seq)
        if seq_len >= eval_max_len:
            # User sequences are temporally ordered from oldest to newest
            # For these models it's best practice to keep the most recent interactions
            start_idx = seq_len - eval_max_len
            user_seq = user_seq[start_idx:]
        else:
            # 0 is the padding ID
            num_pads = eval_max_len - seq_len
            pad_seq = [0] * num_pads
            user_seq = pad_seq + user_seq

        # convert to tensors and do model forward pass extracting last position as prediction
        input_seq = torch.tensor(user_seq, dtype=torch.long).expand(1, -1).to(device)
        output_seq = model.forward(input_seq)  # (batch_size, seq_len, embedding_dim)
        output_pred = output_seq[:, -1, :]

        # the held-out item to rank: the validation item or the test item
        if mode == "valid":
            ground_truth = user_valid[user][0]
        else:
            ground_truth = user_test[user][0]

        # generate candidates to evaluate prediction against
        # sample items from unseen data
        if mode == "valid":
            seen = set(user_train[user]) | {ground_truth}
        else:
            seen = set(user_train[user]) | set(user_valid[user]) | {ground_truth}
        # draw 100 negative samples for eval (matches original SASRec protocol)
        # NOTE: sampled eval with 100 negatives inflates metrics vs full-catalog eval
        # full-catalog evaluation explored in later versions.
        # NOTE: these draws come from the same generator that picks each batch's users, so
        # evaluating more or less often (--eval-every) changes the rest of the run. v4's
        # full-catalog evaluation draws nothing.
        negatives = []
        while len(negatives) < 100:
            item = random.randint(1, num_items)
            if item not in seen:
                negatives.append(item)
        # combine ground truth with sampled negatives
        # NOTE: ground truth must be first
        candidates = [ground_truth] + negatives

        # score candidates from learned embeddings against predicted position embedding
        candidate_ids = torch.tensor(candidates, dtype=torch.long).to(device)  # (101,)
        candidate_embeddings = model.item_embedding_table(candidate_ids)  # (101, embedding_dim)
        eval_scores = torch.multiply(output_pred, candidate_embeddings).sum(dim=-1)  # (101,)

        # rank of ground truth among all candidates (0-indexed): how many negatives scored at
        # least as high. A tie counts against the model, so a model that scores every item the
        # same ranks its targets last. Written as "not <" so a NaN score counts as higher too;
        # the count includes the ground truth itself, hence the - 1
        rank = (~(eval_scores < eval_scores[0])).sum().item() - 1

        # HR@10: did ground truth land in top 10?
        hr = 1.0 if rank < topk else 0.0
        hrs.append(hr)

        # NDCG@10: how high in the top 10?
        ndcg = (1.0 / math.log2(rank + 2)) if rank < topk else 0.0  # +2 because rank is 0-indexed
        ndcgs.append(ndcg)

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


def main():
    """Train v3 with the command-line settings, validate every --eval-every epochs, then report
    test metrics once and run the demo.
    """
    parser = argparse.ArgumentParser(description="nanoSASRec train v3")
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
    parser.add_argument("--blocks", type=int, default=2, help="Number of attention blocks")
    parser.add_argument("--heads", type=int, default=1, help="Number of attention heads")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for optimizer during training")
    parser.add_argument("--epochs", type=int, default=200, help="Number of epochs for training")
    parser.add_argument("--num-negatives", type=int, default=256, help="Number of negatives to sample for training")
    parser.add_argument(
        "--t",
        type=float,
        default=0.75,
        help="gBCE's t, from 0 (plain BCE) to 1 (the full correction for sampling only a few negatives)",
    )
    parser.add_argument("--topk", type=int, default=10, help="Cutoff for HR@K and NDCG@K")
    parser.add_argument("--eval-every", type=int, default=20, help="Evaluate every N epochs")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run computation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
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
    # above 1, gBCE's beta goes negative and the loss rewards pushing the positive down
    if not 0 <= args.t <= 1:
        parser.error(f"--t must be from 0 to 1, got {args.t}")

    # set seed across python, numpy, and torch
    set_seed(args.seed)

    # numerical stability for sigmoid in loss function
    eps = 1e-7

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

    # Training loop
    for epoch in range(args.epochs):
        # enter train mode for model to update model params
        model.train()
        # sum the loss over the epoch's batches, to log its average at the end
        epoch_loss = 0.0
        # sum each batch's average P(positive) over the epoch, to log its average at the end
        avg_pos_prob = 0.0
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

            # Compute positive and negative sequence probabilities from logits

            # numerical stability: sigmoid can output values at exactly 0.0 or 1.0
            # due to floating point, and log(0) = -inf which poisons the loss.
            # clamp keeps probabilities in (eps, 1-eps) so log is always finite.
            # in practice, use nn.BCEWithLogitsLoss which avoids this entirely
            # by never computing log(sigmoid(x)) directly.
            # Clamped entries also get zero gradient, so a score that is confidently wrong stops
            # learning; BCEWithLogitsLoss has neither problem.
            pos_probas_seq = pos_logits_seq.sigmoid().clamp(eps, 1 - eps)  # (batch_size, seq_len)
            neg_probas_seq = neg_logits_seq.sigmoid().clamp(eps, 1 - eps)  # (batch_size, seq_len, num_negs)
            # add this batch's average P(positive), over real targets only: a padding target scores
            # exactly 0.5 and would pull the average toward it
            avg_pos_prob += pos_probas_seq[pos_seq != 0].mean().item()

            # Calculate generalized binary cross entropy (gBCE) loss (Petrov & Macdonald, RecSys 2023)
            # BCE: -log(P) for the positive (push toward 1), -log(1-P) for each negative (push toward 0).
            # With k sampled negatives out of (num_items - 1), BCE learns probabilities that are far too high,
            # because the model sees far fewer negatives than really exist (overconfidence).
            # gBCE raises the positive probability to a power beta <= 1, which is the same as
            # multiplying the positive term by beta: -log(P^beta) = beta * -log(P).
            #   alpha = k / (num_items - 1)                 the fraction of negatives we sample
            #   beta  = alpha * (t * (1 - 1/alpha) + 1/alpha)
            # t = 0 gives beta = 1 (plain BCE); t = 1 gives beta = alpha, the full correction: in the
            # paper's derivation the probabilities then match how often the item really is next (they
            # are "calibrated").
            # As in Petrov & Macdonald's (2023) implementation, average over the positive and the
            # k negatives.
            alpha = args.num_negatives / (num_items - 1)
            beta = alpha * (args.t * (1 - 1 / alpha) + 1 / alpha)
            pos_loss_seq = beta * pos_probas_seq.log().neg()  # (batch_size, seq_len)
            neg_loss_seq = (1 - neg_probas_seq).log().neg().sum(dim=-1)  # (batch_size, seq_len)
            loss = (pos_loss_seq + neg_loss_seq) / (args.num_negatives + 1)

            # Apply mask to remove positions that have padding values as positive targets
            # which are invalid targets and add noise to the loss signal
            # Example:
            # original (padded):  [0, 0, 0, A, B, C]
            #             input:  [0, 0, 0, A, B]     (padded[:-1])
            #            target:  [0, 0, A, B, C]     (padded[1:])
            mask = pos_seq != 0  # True where the target is a real item, False where it is padding (0)
            loss = loss * mask
            # preserves averaging with variable padded sequences over only valid positions
            gbce = loss.sum() / mask.sum()
            # Conduct backwards propagation and update parameters
            gbce.backward()
            optimizer.step()
            # add this batch's loss to the epoch total
            epoch_loss += gbce.item()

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
            ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
            print(
                f"[{ts}] [Epoch {epoch + 1}/{args.epochs}] "
                f"Avg loss: {epoch_loss / batches_per_epoch:.4f} | "
                f"Avg P(pos): {avg_pos_prob / batches_per_epoch:.4f} | "
                f"HR@{args.topk}: {hr:.4f} NDCG@{args.topk}: {ndcg:.4f}"
            )
        else:
            # log loss so far
            ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
            print(
                f"[{ts}] [Epoch {epoch + 1}/{args.epochs}] "
                f"Avg loss: {epoch_loss / batches_per_epoch:.4f} | "
                f"Avg P(pos): {avg_pos_prob / batches_per_epoch:.4f}"
            )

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
        demo_user = None
        for u in range(1, num_users + 1):
            if len(user_train[u]) >= 20:
                demo_user = u
                break
        # run demo
        if demo_user:
            demo(demo_user, model, user_train, user_valid, user_test, num_items, args.max_len, device, titles)


if __name__ == "__main__":
    main()

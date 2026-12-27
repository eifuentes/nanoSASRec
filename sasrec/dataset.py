"""
dataset.py - data loading and batch sampling for nanoSASRec v6+ (train_v4.py has its own copy)

data.py writes each dataset's split once: per user, the training sequence, the second-to-last
item (validation) and the last item (test), oldest first. With `data.py --split train-test` the
validation list is empty; with `--split train` both are. load_data() reads it.

Training is next-item prediction at every position. sample_batch() turns a user's sequence
[a, b, c, d] into input [a, b, c] and targets [b, c, d], left-padded with 0 to a fixed length,
plus the negatives the loss scores each target against.
"""

import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# The version of data.py's output this code reads: the release in which that output last changed
# (data.py has the same constant and writes it into split.json)
DATA_VERSION = "1.0.0"


def load_data(
    data_dir: str, dataset: str
) -> Tuple[
    Dict[int, List[int]],
    Dict[int, List[int]],
    Dict[int, List[int]],
    int,
    int,
    Dict[int, str],
    Dict[int, List[int]],
    Dict[int, List[int]],
    Dict[int, List[int]],
    str,
]:
    """Read the split that `python data.py --dataset <name>` wrote to data_dir/dataset/split.json.

    Users and items are numbered from 1; item 0 is padding. Timestamp dicts are empty for a
    dataset without timestamps.

    Returns:
        user_train: user -> training item IDs, oldest first
        user_valid: user -> [validation item], or [] when the split has no validation
        user_test: user -> [test item], or [] when the split has no test
        num_users, num_items: counts, so IDs run 1..num_users and 1..num_items
        item_id_map: item ID -> the dataset's own item ID (e.g. the MovieLens movie ID)
        user_train_ts, user_valid_ts, user_test_ts: the matching timestamps, in seconds
        split: the name of the split data.py wrote, e.g. "train-valid-test" (data.SPLITS)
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

    user_train = {int(k): v for k, v in dataset_split["user_train"].items()}
    user_train_ts = {int(k): v for k, v in dataset_split.get("user_train_timestamps", {}).items()}
    user_valid = {int(k): v for k, v in dataset_split["user_valid"].items()}
    user_valid_ts = {int(k): v for k, v in dataset_split.get("user_valid_timestamps", {}).items()}
    user_test = {int(k): v for k, v in dataset_split["user_test"].items()}
    user_test_ts = {int(k): v for k, v in dataset_split.get("user_test_timestamps", {}).items()}

    num_users: int = dataset_split["num_users"]
    num_items: int = dataset_split["num_items"]

    item_id_map = {int(k): v for k, v in dataset_split["item_id_map"].items()}

    print(f"Number Users: {num_users:,}\nNumber Items: {num_items:,}")
    num_valid = sum(1 for items in user_valid.values() if items)
    num_test = sum(1 for items in user_test.values() if items)
    print(f"Split: {dataset_split['split']} ({num_valid:,} validation items, {num_test:,} test items)")

    return (
        user_train,
        user_valid,
        user_test,
        num_users,
        num_items,
        item_id_map,
        user_train_ts,
        user_valid_ts,
        user_test_ts,
        dataset_split["split"],
    )


def load_item_titles(data_dir: str, dataset: str, item_id_map: Dict[int, str]) -> Dict[int, str]:
    """Item ID -> title, for the demo's readable output. Empty if the dataset has no titles.json."""
    titles_path = f"{data_dir}/{dataset}/titles.json"
    if not os.path.exists(titles_path):
        return {}
    with open(titles_path) as f:
        raw_titles = json.load(f)
    return {idx: raw_titles[raw_id] for idx, raw_id in item_id_map.items() if raw_id in raw_titles}


def trainable_users(user_train: Dict[int, List[int]], min_items: int = 2) -> List[int]:
    """The users sample_batch() draws from: those with at least min_items training items.

    Training needs one input and one target, so 2 is the fewest that teaches anything; a user with
    fewer would fill a batch row with padding. Every ML-1M and ML-20M user qualifies.
    """
    return [user for user in sorted(user_train) if len(user_train[user]) >= min_items]


def sample_batch(
    user_train: Dict[int, List[int]],
    users: Sequence[int],
    num_items: int,
    max_len: int,
    batch_size: int,
    num_negs: int,
    timestamps: Optional[Dict[int, List[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Sample batch_size distinct users from `users` (trainable_users()) and build one next-item
    training batch from them.

    Each user's last max_len training items are split into input and target, shifted by one:
    the item at position t is the target for the input at position t - 1. Shorter histories are
    padded with 0 on the left, so the most recent item is always in the last column.

    Negatives are drawn per user: num_negs items not in the user's training history, shared by
    every position (the default in v6-v8 and v11). With per-position negatives (v9's default),
    callers pass num_negs=0 and draw them with sample_negatives_per_position() instead.

    Randomness comes from Python's and NumPy's global RNGs, so call set_seed(...) first.

    Returns NumPy arrays (the training loop moves them to torch tensors on the device):
        input_seq: (batch_size, max_len - 1) item IDs the model reads
        pos_seq: (batch_size, max_len - 1) the next item at each position, 0 where padded
        neg_seq: (batch_size, num_negs) per-user negatives
        timestamps: (batch_size, max_len) timestamps of the whole sequence, or None without
            timestamps. One column more than input_seq: column t is the time of the input at
            position t, and column t + 1 the time of its target, which is "now" for that
            prediction (sasrec/model/bias.py, time_gaps)
    """
    # 1. Sample users
    # NOTE: random.sample is 'without replacement', gives unique users
    batch_users = random.sample(users, k=batch_size)

    # 2. Pre-allocate matrices in memory of type int64 which is equal to torch LongTensor later
    # NOTE: max_len - 1 columns: the first item is only ever an input and the last only ever a target
    input_seq_batch = np.zeros((batch_size, max_len - 1), dtype=np.int64)
    target_pos_seq_batch = np.zeros((batch_size, max_len - 1), dtype=np.int64)
    # NOTE: We sample a set of negatives per user that get reused for each position/target combination
    target_neg_seq_batch = np.zeros((batch_size, num_negs), dtype=np.int64)
    # Add pre-allocated timestamp batch
    timestamp_batch: Optional[np.ndarray] = None
    if timestamps is not None:
        timestamp_batch = np.zeros((batch_size, max_len), dtype=np.int64)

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
            # Uses NumPy's global RNG so set_seed(...) in the caller controls sampling.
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

        # 7. Build the parallel timestamp sequence with the same padding/truncation. It is not
        # shifted: all max_len timestamps are kept, the inputs' and the last target's. Padding gets
        # a filler 0 to keep the batch a rectangle. No item attends to padding, so no output depends
        # on it (sasrec/model/bias.py, time_gaps).
        if timestamp_batch is not None:
            user_ts = timestamps[user_id]
            ts_len = len(user_ts)
            if ts_len >= max_len:
                user_ts = user_ts[ts_len - max_len :]
            else:
                user_ts = [0] * (max_len - ts_len) + user_ts
            timestamp_batch[i, :] = user_ts

    return input_seq_batch, target_pos_seq_batch, target_neg_seq_batch, timestamp_batch


def sample_negatives_per_position(pos_seq: torch.Tensor, num_items: int, num_negs: int) -> torch.Tensor:
    """A fresh set of negatives for every position, drawn uniformly from the whole catalog (v9).

    This is how HSTU and eSASRec draw negatives. Unlike sample_batch, it doesn't
    skip the user's history, so a negative can equal the target; the loss masks those collisions.
    Draws on pos_seq's device with torch's RNG, which set_seed(...) and checkpoints control.

    Returns:
        (batch_size, seq_len, num_negs) item IDs in 1..num_items (0 is padding)
    """
    return torch.randint(1, num_items + 1, (*pos_seq.shape, num_negs), device=pos_seq.device)

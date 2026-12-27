"""Shared fixtures: a tiny dataset in the format data.py writes, so tests never download anything."""

import json
import random

import pytest

from data import DATA_VERSION, split_sequence


def write_split(root, num_items, split="train-valid-test", seed=0):
    """Write a 16-user split in the format data.py writes, with timestamps for v7+. Another seed gives other histories."""
    rng = random.Random(seed)
    parts = ("user_train", "user_valid", "user_test")
    dataset = {key: {} for key in parts}
    dataset.update({f"{key}_timestamps": {} for key in parts})
    for user in range(1, 17):
        items = rng.sample(range(1, num_items + 1), k=rng.randint(10, 14))
        stamps = sorted(rng.sample(range(10_000), k=len(items)))
        for key, item_part, stamp_part in zip(parts, split_sequence(items, split), split_sequence(stamps, split)):
            dataset[key][str(user)] = item_part
            dataset[f"{key}_timestamps"][str(user)] = stamp_part
    dataset.update(
        data_version=DATA_VERSION,
        split=split,
        num_users=16,
        num_items=num_items,
        item_id_map={str(i): str(i) for i in range(1, num_items + 1)},
    )
    (root / "ml-1m").mkdir(parents=True)
    (root / "ml-1m" / "split.json").write_text(json.dumps(dataset))
    return root


@pytest.fixture
def tiny_data_dir(tmp_path):
    """40 items: enough for v4+, which rank against the full catalog."""
    return write_split(tmp_path, num_items=40)


@pytest.fixture
def tiny_data_dir_with_split(tmp_path):
    """tiny_data_dir cut another way: call it with a data.py --split name."""
    return lambda split: write_split(tmp_path / split, num_items=40, split=split)


@pytest.fixture
def other_tiny_data_dir(tmp_path):
    """tiny_data_dir with other histories: the same users and catalog, so a model trained on one loads on the other."""
    return write_split(tmp_path / "other", num_items=40, seed=1)


@pytest.fixture
def small_data_dir(tmp_path):
    """150 items: v1-v3 rank the ground truth against 100 sampled negatives, so they need more items."""
    return write_split(tmp_path, num_items=150)

"""
nanoSASRec data preprocessing.

Downloads and preprocesses datasets for sequential recommendation.
ML-20M keeps the full catalog and the leave-one-out split of the papers we
compare against (HSTU, eSASRec); the README lists what still differs.
ML-1M follows SASRec/BERT4Rec (5-core), which differs from HSTU's ML-1M.

Shared protocol:
  - Treat every rating as implicit feedback (a binary interaction; the rating value is ignored)
  - Sort interactions by timestamp per user (stable sort: ties keep file order, see "ml-20m" below)
  - Leave-one-out split (--split, default train-valid-test): last item = test,
    second-to-last = valid, rest = train. train-test and train hold out less (SPLITS below).

Per-dataset filtering:
  - ml-1m:  5-core on users and items, as in SASRec / BERT4Rec
            (Kang & McAuley 2018, Petrov & Macdonald 2022 - arxiv:2207.07483).
            6,040 users, 3,416 items.
  - ml-20m: no k-core filtering, so the full 26,744-item catalog is kept. This is
            the catalog used by HSTU (Zhai et al. 2024 - arxiv:2402.17152) and
            eSASRec (Tikhonovich et al., RecSys 2025 - arxiv:2508.06450).
            138,493 users, 26,744 items.

Usage:
  python data.py                    # downloads and preprocesses ML-1M
  python data.py --dataset ml-20m   # preprocesses MovieLens-20M
  python data.py --split train      # no validation or test: fit on everything, e.g. before deploying
"""

import argparse
import csv
import hashlib
import json
import os
import zipfile
from collections import Counter, defaultdict
from itertools import chain
from typing import Dict, List, NamedTuple, Tuple
from urllib.request import urlretrieve

# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

URLS = {
    "ml-1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "ml-20m": "https://files.grouplens.org/datasets/movielens/ml-20m.zip",
}

# MD5 checksums that GroupLens publishes next to each zip (<url>.md5)
MD5 = {
    "ml-1m": "c4d9eecfca2ab87c1945afe126590906",
    "ml-20m": "cd245b17a1ae2cc31bb14903e1204af3",
}


def md5sum(path: str) -> str:
    """MD5 of a file, read in 1 MB chunks so large zips don't load into memory."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: str, md5: str):
    """Download a file if it doesn't already exist, then verify its checksum.

    The check also runs on a file that is already on disk, so an interrupted
    download or a different release of the dataset fails here instead of
    silently producing a different split.
    """
    if os.path.exists(dest):
        print(f"  already exists: {dest}")
    else:
        print(f"  downloading {url} ...")
        urlretrieve(url, dest)
        print(f"  saved to {dest}")
    actual = md5sum(dest)
    if actual != md5:
        raise ValueError(f"{dest} has MD5 {actual}, expected {md5}. Delete it and re-run to download it again.")


def extract_zip(zip_path: str, extract_to: str):
    """Extract a zip file."""
    print(f"  extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)


# ---------------------------------------------------------------------------
# Raw data loaders - one per dataset
# Each returns list of (user_id, item_id, timestamp) tuples, raw strings ok
# ---------------------------------------------------------------------------


def load_ml1m_raw(data_dir: str):
    """Load MovieLens-1M raw interactions."""
    zip_path = os.path.join(data_dir, "ml-1m.zip")
    download(URLS["ml-1m"], zip_path, MD5["ml-1m"])
    raw_dir = os.path.join(data_dir, "ml-1m")
    if not os.path.isdir(raw_dir):
        extract_zip(zip_path, data_dir)

    interactions = []
    ratings_file = os.path.join(raw_dir, "ratings.dat")
    with open(ratings_file, "r") as f:
        for line in f:
            user, item, _, ts = line.strip().split("::")
            interactions.append((user, item, int(ts)))
    return interactions


def load_ml20m_raw(data_dir: str):
    """Load MovieLens-20M raw interactions."""
    zip_path = os.path.join(data_dir, "ml-20m.zip")
    download(URLS["ml-20m"], zip_path, MD5["ml-20m"])
    raw_dir = os.path.join(data_dir, "ml-20m")
    if not os.path.isdir(raw_dir):
        extract_zip(zip_path, data_dir)

    interactions = []
    ratings_file = os.path.join(raw_dir, "ratings.csv")
    with open(ratings_file, "r") as f:
        next(f)  # skip header
        for line in f:
            user, item, _, ts = line.strip().split(",")
            interactions.append((user, item, int(float(ts))))
    return interactions


# ---------------------------------------------------------------------------
# k-core filtering
# (Kang & McAuley, ICDM 2018 - arxiv:1808.09781, Section IV-A)
# SASRec and BERT4Rec use 5-core filtering on ML-1M; we follow them so our ML-1M numbers
# compare with that line of papers.
# ---------------------------------------------------------------------------


def kcore_filter(interactions: list, k: int = 5):
    """
    Iteratively remove users and items with fewer than k interactions
    until convergence.
    """
    while True:
        user_counts = Counter(u for u, i, t in interactions)
        item_counts = Counter(i for u, i, t in interactions)

        filtered = [(u, i, t) for u, i, t in interactions if user_counts[u] >= k and item_counts[i] >= k]

        if len(filtered) == len(interactions):
            break  # converged
        interactions = filtered

    return interactions


# ---------------------------------------------------------------------------
# Reindex and split
# ---------------------------------------------------------------------------


# What each split holds out of every user's time-ordered history. Leave-one-out: the most recent
# item is the test target and the one before it the validation target (Kang & McAuley 2018,
# Section IV-A). Every published number in this repo uses train-valid-test.
SPLITS = {
    "train-valid-test": "last item -> test, second-to-last -> validation, the rest -> training",
    "train-test": "last item -> test, the rest -> training; no validation",
    "train": "every item -> training; no validation or test, e.g. a final fit before deploying",
}


def split_sequence(seq: list, split: str = "train-valid-test") -> Tuple[list, list, list]:
    """Cut one user's time-ordered history into (train, valid, test) as `split` says (SPLITS).

    valid and test hold one item each when the split has them. A history too short to keep at
    least one training item after the held-out items goes entirely to training.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}, got {split!r}")
    if split == "train-valid-test" and len(seq) >= 3:
        return seq[:-2], [seq[-2]], [seq[-1]]
    if split == "train-test" and len(seq) >= 2:
        return seq[:-1], [], [seq[-1]]
    return list(seq), [], []  # "train", or a history too short to hold anything out


class DatasetSplit(NamedTuple):
    """A split of every user's history (SPLITS). Users and items are numbered from 1 (item 0 is
    padding), and each *_ts dict holds the Unix timestamps that match its item lists."""

    user_train: Dict[int, List[int]]
    user_train_ts: Dict[int, List[int]]
    user_valid: Dict[int, List[int]]
    user_valid_ts: Dict[int, List[int]]
    user_test: Dict[int, List[int]]
    user_test_ts: Dict[int, List[int]]
    num_users: int
    num_items: int
    item_map: Dict
    split: str


def reindex_and_split(interactions: list, split: str = "train-valid-test") -> DatasetSplit:
    """
    Reindex users/items to contiguous integers starting from 1.
    Item 0 is reserved as the padding token.

    Then split each user's history by time, as `split` says (SPLITS). With the default,
    train-valid-test:
      - last item per user -> test
      - second-to-last   -> valid
      - rest              -> train

    Returns a DatasetSplit: per-user train, valid and test item lists with their timestamps,
    num_users, num_items, item_map (raw item ID -> new ID) and the split's name. valid and test
    hold one item each when the split has them, and are empty for a user whose history is too
    short (split_sequence). Every ML-1M and ML-20M user has enough.
    """
    # sort each user's history from oldest to newest. Python's sort is stable, so
    # interactions with the same timestamp keep their file order (see "ml-20m" below).
    interactions.sort(key=lambda x: (x[0], x[2]))

    # build sequences per user (preserving temporal order)
    user_seqs_raw = defaultdict(list)
    user_ts_raw = defaultdict(list)
    for u, i, t in interactions:
        user_seqs_raw[u].append(i)
        user_ts_raw[u].append(t)

    # reindex users and items to contiguous integers starting from 1
    # (0 is reserved as the padding token for items)
    user_map = {u: idx for idx, u in enumerate(sorted(user_seqs_raw), 1)}
    all_items = set(chain.from_iterable(user_seqs_raw.values()))
    item_map = {i: idx for idx, i in enumerate(sorted(all_items), 1)}

    # count number of items and users
    num_users = len(user_seqs_raw)
    num_items = len(item_map)

    # leave-one-out split, as `split` says (split_sequence)
    user_train = {}
    user_train_ts = {}
    user_valid = {}
    user_valid_ts = {}
    user_test = {}
    user_test_ts = {}

    # apply reindexing and split
    for user_raw, seq in user_seqs_raw.items():
        # user sequences mapped and associated timestamps
        user = user_map[user_raw]
        # NOTE: timestamps are unix epoch integers (seconds since 1970) — they don't need
        # reindexing like user/item IDs. They carry forward as-is through the split.
        ts = user_ts_raw[user_raw]
        # items and timestamps are cut at the same places
        user_train[user], user_valid[user], user_test[user] = split_sequence([item_map[i] for i in seq], split)
        user_train_ts[user], user_valid_ts[user], user_test_ts[user] = split_sequence(ts, split)

    # item_map: raw_item_id -> reindexed_id
    # callers can invert this to map reindexed IDs back to original IDs
    return DatasetSplit(
        user_train=user_train,
        user_train_ts=user_train_ts,
        user_valid=user_valid,
        user_valid_ts=user_valid_ts,
        user_test=user_test,
        user_test_ts=user_test_ts,
        num_users=num_users,
        num_items=num_items,
        item_map=item_map,
        split=split,
    )


# ---------------------------------------------------------------------------
# Write to canonical format
# ---------------------------------------------------------------------------


def write_txt(dataset: DatasetSplit, out_path: str):
    """
    Write a plain-text copy of every user's history, one line per user, oldest item first:
      user_id item_id_1 item_id_2 ... item_id_n

    This is the FULL sequence per user (train + valid + test concatenated), whatever the split;
    metadata.json records which split split.json holds. The training scripts read split.json,
    not this file; it is there to look at.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for u in range(1, dataset.num_users + 1):
            full_seq = dataset.user_train.get(u, []) + dataset.user_valid.get(u, []) + dataset.user_test.get(u, [])
            items_str = " ".join(str(i) for i in full_seq)
            f.write(f"{u} {items_str}\n")

    print(f"\n  Wrote {out_path}")
    print(f"  Users: {dataset.num_users}, Items: {dataset.num_items}")

    # compute stats
    total_actions = sum(
        len(dataset.user_train.get(u, [])) + len(dataset.user_valid.get(u, [])) + len(dataset.user_test.get(u, []))
        for u in range(1, dataset.num_users + 1)
    )
    print(f"  Total interactions: {total_actions}")
    print(f"  Avg sequence length: {total_actions / dataset.num_users:.1f}")


# ---------------------------------------------------------------------------
# Write the split as JSON for train_v*.py to load
# ---------------------------------------------------------------------------


def write_split(dataset: DatasetSplit, out_dir: str):
    """Write the split and item ID mapping as JSON for train_v*.py to load."""
    os.makedirs(out_dir, exist_ok=True)

    # reverse map: reindexed_id (int) -> raw_item_id (str)
    # this lets train scripts map predictions back to original item IDs
    reverse_item_map = {str(v): k for k, v in dataset.item_map.items()}

    split = {
        "split": dataset.split,
        "user_train": {str(k): v for k, v in dataset.user_train.items()},
        "user_valid": {str(k): v for k, v in dataset.user_valid.items()},
        "user_test": {str(k): v for k, v in dataset.user_test.items()},
        "user_train_timestamps": {str(k): v for k, v in dataset.user_train_ts.items()},
        "user_valid_timestamps": {str(k): v for k, v in dataset.user_valid_ts.items()},
        "user_test_timestamps": {str(k): v for k, v in dataset.user_test_ts.items()},
        "num_users": dataset.num_users,
        "num_items": dataset.num_items,
        "item_id_map": reverse_item_map,
    }

    split_path = os.path.join(out_dir, "split.json")
    with open(split_path, "w") as f:
        json.dump(split, f)
    print(f"  Wrote split to {split_path}")


def write_metadata(name: str, dataset: DatasetSplit, num_interactions: int, kcore: bool, out_dir: str):
    """Record which source file and protocol produced split.json, so a split on disk explains itself."""
    metadata = {
        "dataset": name,
        "source": {"url": URLS.get(name), "md5": MD5.get(name)},
        "kcore": 5 if kcore else None,
        "split": dataset.split,
        "split_rule": SPLITS[dataset.split],
        "order": "per-user timestamp sort, ties keep source file order",
        "num_users": dataset.num_users,
        "num_items": dataset.num_items,
        "num_interactions": num_interactions,
    }
    metadata_path = os.path.join(out_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Wrote metadata to {metadata_path}")


# ---------------------------------------------------------------------------
# Item titles (optional, for human-readable predictions)
# ---------------------------------------------------------------------------


def write_item_titles_ml1m(data_dir: str, out_dir: str):
    """Parse ML-1M movies.dat and write a titles.json mapping raw movie ID -> title."""
    movies_file = os.path.join(data_dir, "ml-1m", "movies.dat")
    if not os.path.exists(movies_file):
        return

    titles = {}
    with open(movies_file, "r", encoding="latin-1") as f:
        for line in f:
            # format: MovieID::Title::Genres
            parts = line.strip().split("::")
            movie_id, title = parts[0], parts[1]
            titles[movie_id] = title

    titles_path = os.path.join(out_dir, "titles.json")
    with open(titles_path, "w") as f:
        json.dump(titles, f)
    print(f"  Wrote {len(titles)} item titles to {titles_path}")


def write_item_titles_ml20m(data_dir: str, out_dir: str):
    """Parse ML-20M movies.csv and write a titles.json mapping raw movie ID -> title."""
    movies_file = os.path.join(data_dir, "ml-20m", "movies.csv")
    if not os.path.exists(movies_file):
        return

    titles = {}
    with open(movies_file, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)  # movieId,title,genres; titles with commas are quoted
        next(reader)  # skip header
        for movie_id, title, _ in reader:
            titles[movie_id] = title

    titles_path = os.path.join(out_dir, "titles.json")
    with open(titles_path, "w") as f:
        json.dump(titles, f)
    print(f"  Wrote {len(titles)} item titles to {titles_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

DATASETS = {
    "ml-1m": {
        "loader": load_ml1m_raw,
        "kcore": True,
        "titles_writer": write_item_titles_ml1m,
        # verified in main(): preprocessing fails loudly if these drift (165.5 ratings per user)
        "expected": {"num_users": 6_040, "num_items": 3_416, "num_interactions": 999_611},
    },
    # MovieLens-20M on the HSTU / eSASRec protocol (Zhai et al. 2024, Tikhonovich et al. 2025)
    # - no k-core filtering. GroupLens already guarantees >= 20 ratings per user, and items
    #   are not filtered, so the long tail stays in the catalog. Item 5-core filtering
    #   would drop ~8.4k items, make ranking easier, and break comparability with published
    #   ML-20M numbers.
    # - ties on timestamp keep their ratings.csv order (stable sort in reindex_and_split), the
    #   tie-break eSASRec (Tikhonovich et al. 2025) uses. ratings.csv lists each user's ratings
    #   by movie ID, so ratings saved in the same second end up in movie ID order: 31% of ML-20M
    #   ratings share a second with another by the same user, and 20.6% of users have their last
    #   two ratings in one second (CURRICULUM v7). HSTU's preprocessing (Zhai et al. 2024) sorts
    #   by timestamp alone and doesn't keep the order of ties, so its split differs from this one;
    #   the eSASRec benchmark recomputed HSTU's and FuXi-α's (Ye et al. 2025) metrics on this order.
    "ml-20m": {
        "loader": load_ml20m_raw,
        "kcore": False,
        "titles_writer": write_item_titles_ml20m,
        # verified in main(): preprocessing fails loudly if these drift
        "expected": {"num_users": 138_493, "num_items": 26_744, "num_interactions": 20_000_263},
    },
}


def main():
    parser = argparse.ArgumentParser(description="nanoSASRec data preprocessing")
    parser.add_argument(
        "--dataset", type=str, default="ml-1m", choices=list(DATASETS.keys()), help="Dataset to preprocess"
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory")
    parser.add_argument(
        "--split",
        type=str,
        default="train-valid-test",
        choices=list(SPLITS),
        help="What each user's history is cut into. "
        + ". ".join(f"{name}: {rule}" for name, rule in SPLITS.items())
        + ". Every published number uses train-valid-test",
    )
    args = parser.parse_args()

    ds = DATASETS[args.dataset]
    print(f"\n{'=' * 60}")
    print(f"  Preprocessing: {args.dataset}")
    print(f"{'=' * 60}")

    # step 1: load raw interactions
    print("\n[1/4] Loading raw data ...")
    os.makedirs(args.data_dir, exist_ok=True)
    raw = ds["loader"](args.data_dir)
    print(f"  Raw interactions: {len(raw)}")

    # step 2: k-core filtering (if needed)
    if ds["kcore"]:
        print("\n[2/4] Applying k=5 core filtering ...")
        filtered = kcore_filter(raw, k=5)
        print(f"  After filtering: {len(filtered)} (removed {len(raw) - len(filtered)})")
    else:
        print("\n[2/4] Skipping k-core (not part of this dataset's protocol)")
        filtered = raw

    # step 3: reindex and split
    print(f"\n[3/4] Reindexing and splitting ({args.split}: {SPLITS[args.split]}) ...")
    dataset = reindex_and_split(filtered, args.split)

    # sanity check against published dataset statistics, when the protocol pins them down
    expected = ds.get("expected")
    if expected:
        actual = {"num_users": dataset.num_users, "num_items": dataset.num_items, "num_interactions": len(filtered)}
        mismatches = {k: (actual[k], v) for k, v in expected.items() if actual[k] != v}
        if mismatches:
            raise ValueError(
                f"{args.dataset} stats do not match the published protocol (actual, expected): {mismatches}"
            )
        print(f"  Stats match published protocol: {expected}")

    # step 4: write outputs
    out_dir = os.path.join(args.data_dir, args.dataset)
    txt_path = os.path.join(out_dir, f"{args.dataset}.txt")
    print("\n[4/4] Writing outputs ...")
    write_txt(dataset, txt_path)
    write_split(dataset, out_dir)
    write_metadata(args.dataset, dataset, len(filtered), ds["kcore"], out_dir)

    # write item titles if available (for human-readable predictions)
    titles_writer = ds.get("titles_writer")
    if titles_writer:
        titles_writer(args.data_dir, out_dir)

    print(f"\n{'=' * 60}")
    print("  Done! Run any train_v*.py script, or the v5 and v10 sweeps, to start training.")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()

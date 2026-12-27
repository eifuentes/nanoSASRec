"""Tests for how each version builds a training batch: the shared sampler (v6+), and the single-file
scripts' own copies (v1 draws one negative per position; v2-v4 a set per user)."""

import random

import numpy as np
import pytest

import train_v1
import train_v2
import train_v3
import train_v4
from sasrec.dataset import sample_batch, trainable_users


def test_batch_shifts_targets_pads_left_and_never_samples_seen_items():
    np.random.seed(0)
    user_train = {1: [3, 5, 7], 2: [1, 2, 4, 6, 8, 9, 10]}
    timestamps = {1: [10, 20, 30], 2: [1, 2, 3, 4, 5, 6, 7]}
    max_len = 5  # keeps the 5 most recent items: 4 inputs and 4 targets

    inputs, targets, negatives, ts = sample_batch(
        user_train, users=[1, 2], num_items=12, max_len=max_len, batch_size=2, num_negs=4, timestamps=timestamps
    )
    rows = {int(row[-1]): i for i, row in enumerate(targets)}  # last target identifies the user
    u1, u2 = rows[7], rows[10]

    # A short history is padded with 0 on the left, and the target is the input shifted by one.
    assert inputs[u1].tolist() == [0, 0, 3, 5]
    assert targets[u1].tolist() == [0, 3, 5, 7]
    # A long history keeps only its most recent items.
    assert inputs[u2].tolist() == [4, 6, 8, 9]
    assert targets[u2].tolist() == [6, 8, 9, 10]
    # Timestamps are not shifted: one per input, then the last target's. For each position the
    # next column is "now", the time of the item it predicts.
    assert ts[u1].tolist() == [0, 0, 10, 20, 30]
    assert ts[u2].tolist() == [3, 4, 5, 6, 7]

    # Negatives skip everything in the user's history, so a negative can never equal a target.
    # This is why v9's collision masking never fires with this sampler.
    for row, user in ((u1, 1), (u2, 2)):
        assert not set(negatives[row].tolist()) & set(user_train[user])
        assert all(1 <= n <= 12 for n in negatives[row])  # 0 is padding, never a negative


def test_trainable_users_need_an_input_and_a_target():
    user_train = {1: [3, 5, 7], 2: [4], 3: [], 4: [1, 2]}
    assert trainable_users(user_train) == [1, 4]
    assert trainable_users(user_train, min_items=3) == [1]


# One short history and one longer than the window. max_len = 5 keeps the 5 most recent items:
# 4 inputs and 4 targets.
USER_TRAIN = {1: [3, 5, 7], 2: [1, 2, 4, 6, 8, 9, 10]}


def _check_inputs_and_targets(inputs, targets):
    rows = {int(row[-1]): i for i, row in enumerate(targets)}  # last target identifies the user
    u1, u2 = rows[7], rows[10]
    # A short history is padded with 0 on the left, and the target is the input shifted by one.
    assert inputs[u1].tolist() == [0, 0, 3, 5]
    assert targets[u1].tolist() == [0, 3, 5, 7]
    # A long history keeps only its most recent items.
    assert inputs[u2].tolist() == [4, 6, 8, 9]
    assert targets[u2].tolist() == [6, 8, 9, 10]
    return u1, u2


@pytest.mark.parametrize("seed", range(5))
def test_v1_batch_shifts_targets_pads_left_and_draws_one_unseen_negative_per_position(seed):
    random.seed(seed)
    inputs, targets, negatives = train_v1.sample_batch(USER_TRAIN, num_users=2, num_items=12, max_len=5, batch_size=2)
    u1, u2 = _check_inputs_and_targets(inputs, targets)
    for row, user in ((u1, 1), (u2, 2)):
        drawn = negatives[row].tolist()
        assert len(set(drawn)) == 4  # one per position, all different
        assert not set(drawn) & set(USER_TRAIN[user])
        assert all(1 <= n <= 12 for n in drawn)  # 0 is padding, never a negative


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("script", [train_v2, train_v3, train_v4], ids=lambda module: module.__name__)
def test_v2_to_v4_batch_shifts_targets_pads_left_and_never_samples_seen_items(script, seed):
    random.seed(seed), np.random.seed(seed)
    inputs, targets, negatives = script.sample_batch(
        USER_TRAIN, num_users=2, num_items=12, max_len=5, batch_size=2, num_negs=6
    )
    u1, u2 = _check_inputs_and_targets(inputs, targets)
    assert negatives.shape == (2, 6)  # one set per user, shared by every position
    for row, user in ((u1, 1), (u2, 2)):
        assert not set(negatives[row].tolist()) & set(USER_TRAIN[user])
        assert all(1 <= n <= 12 for n in negatives[row])

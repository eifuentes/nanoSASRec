"""Tests for compare.py: the paired statistics, and that it rebuilds each script's model exactly."""

import math
import re
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from compare import bootstrap_interval, paired_gap, verdict

REPO = Path(__file__).resolve().parent.parent


def test_paired_gap_is_the_mean_difference_and_its_standard_error():
    # users 1, 2 and 4 agree, user 3 is a hit for A only
    gap, se = paired_gap([1, 0, 1, 1], [1, 0, 0, 1])
    assert gap == 0.25
    assert math.isclose(se, 0.5 / math.sqrt(4))  # std of [0, 0, 1, 0] is 0.5


def test_bootstrap_agrees_with_the_formula_on_many_users():
    rng = np.random.default_rng(1)
    a = (rng.random(20_000) < 0.37).astype(float)
    b = np.where(rng.random(20_000) < 0.9, a, 1 - a)  # B agrees with A on 90% of users
    gap, se = paired_gap(a, b)
    low, high = bootstrap_interval(a, b, resamples=2000)
    assert low == pytest.approx(gap - 1.96 * se, abs=0.2 * se)
    assert high == pytest.approx(gap + 1.96 * se, abs=0.2 * se)


def test_a_gap_counts_only_beyond_two_stds_of_test_and_seed_noise():
    # std of the gap: sqrt(0.0005^2 + 2 x 0.001^2) = 0.0015
    total, call = verdict(0.0029, test_se=0.0005, seed_std=0.001)
    assert math.isclose(total, 0.0015) and call == "tie"
    assert verdict(0.0031, 0.0005, 0.001)[1] == "A ahead"
    assert verdict(-0.0031, 0.0005, 0.001)[1] == "B ahead"
    assert verdict(0.0029, 0.0005, 0.0)[1] == "A ahead"  # the tie above, without seed noise


def train(script, extra, data_dir, ckpt, monkeypatch, capsys):
    """Train a tiny run; return its run directory and the test HR@10 and NDCG@10 it printed (None for a
    split with no test items)."""
    argv = [script, "--dataset", "ml-1m", "--data-dir", str(data_dir), "--device", "cpu"]
    argv += ["--dim", "16", "--blocks", "1", "--heads", "2", "--max-len", "8", "--batch-size", "4"]
    argv += ["--num-negatives", "4", "--epochs", "2", "--eval-every", "2", "--checkpoint-dir", str(ckpt), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(REPO / script), run_name="__main__")
    out = capsys.readouterr().out
    printed = re.search(r"Test metrics: HR@10: ([\d.]+) NDCG@10: ([\d.]+)", out)
    hr, ndcg = map(float, printed.groups()) if printed else (None, None)
    (run_dir,) = [p for p in ckpt.iterdir() if p.name.startswith(Path(script).stem + "-")]
    return run_dir, hr, ndcg


@pytest.mark.parametrize(
    "a, b",
    [
        (("train_v6.py", []), ("train_v8.py", [])),
        (("train_v7.py", ["--l2-norm"]), ("train_v9.py", [])),
        (("train_v11.py", []), ("train_v7.py", ["--rel-time-bias", "none"])),
        # flags that add no parameters: a model rebuilt without them would load and score differently
        (("train_v8.py", ["--no-input-norm"]), ("train_v7.py", ["--ffn-activation", "gelu"])),
    ],
)
def test_compare_reproduces_each_runs_own_test_metrics(a, b, tiny_data_dir, tmp_path, monkeypatch, capsys):
    run_a, hr_a, ndcg_a = train(*a, tiny_data_dir, tmp_path / "a", monkeypatch, capsys)
    run_b, hr_b, ndcg_b = train(*b, tiny_data_dir, tmp_path / "b", monkeypatch, capsys)
    argv = ["compare.py", str(run_a), str(run_b), "--dataset", "ml-1m", "--data-dir", str(tiny_data_dir)]
    monkeypatch.setattr(sys, "argv", argv + ["--bootstrap", "100"])
    runpy.run_path(str(REPO / "compare.py"), run_name="__main__")
    test_part = capsys.readouterr().out.split("\nTest")[1]
    printed = {m: re.search(rf"{m}@10 +([\d.]+) +([\d.]+) +([-+][\d.]+)", test_part).groups() for m in ("HR", "NDCG")}
    # the tables print points (x100) with 2 decimals; the training scripts print 4 decimals
    assert [float(x) for x in printed["HR"][:2]] == pytest.approx([100 * hr_a, 100 * hr_b], abs=0.006)
    assert [float(x) for x in printed["NDCG"][:2]] == pytest.approx([100 * ndcg_a, 100 * ndcg_b], abs=0.006)
    assert float(printed["HR"][2]) == pytest.approx(100 * (hr_a - hr_b), abs=0.011)


def test_compare_refuses_a_run_saved_under_another_version_of_its_model(tiny_data_dir, tmp_path, monkeypatch, capsys):
    # A checkpoint from before 1.0.0 records no weights version. A v7 run from then loads into today's
    # model without error (v4-v7 now scale their item embeddings and hide padding), and would be scored wrong.
    old_v7, _, _ = train("train_v7.py", [], tiny_data_dir, tmp_path / "a", monkeypatch, capsys)
    new_v8, _, _ = train("train_v8.py", [], tiny_data_dir, tmp_path / "b", monkeypatch, capsys)
    for path in old_v7.glob("epoch_*.pt"):
        state = torch.load(path, weights_only=False)
        del state["weights_version"]
        torch.save(state, path)
    argv = ["compare.py", str(old_v7), str(new_v8), "--dataset", "ml-1m", "--data-dir", str(tiny_data_dir)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match=r"weights version none \(before 1.0.0\)"):
        runpy.run_path(str(REPO / "compare.py"), run_name="__main__")


def test_compare_refuses_a_run_trained_on_another_split(
    tiny_data_dir, tiny_data_dir_with_split, tmp_path, monkeypatch, capsys
):
    # A final fit trains on everything (data.py --split train), the test items included. Scored on the
    # default split it would load without error and report a test score on items it was trained on.
    final_fit, _, _ = train("train_v8.py", [], tiny_data_dir_with_split("train"), tmp_path / "a", monkeypatch, capsys)
    usual, _, _ = train("train_v8.py", [], tiny_data_dir, tmp_path / "b", monkeypatch, capsys)
    argv = ["compare.py", str(final_fit), str(usual), "--dataset", "ml-1m", "--data-dir", str(tiny_data_dir)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match=r"was trained on other data \(split train, .* \(split train-valid-test, "):
        runpy.run_path(str(REPO / "compare.py"), run_name="__main__")


def test_compare_scores_each_runs_last_checkpoint(tiny_data_dir, tmp_path, monkeypatch, capsys):
    # a run saves a checkpoint every few epochs; the table reports the last one, as training does
    run_a, _, _ = train("train_v8.py", ["--checkpoint-every", "1"], tiny_data_dir, tmp_path / "a", monkeypatch, capsys)
    run_b, _, _ = train("train_v9.py", ["--checkpoint-every", "1"], tiny_data_dir, tmp_path / "b", monkeypatch, capsys)
    assert sorted(p.name for p in run_a.glob("*.pt")) == ["epoch_0001.pt", "epoch_0002.pt"]
    argv = ["compare.py", str(run_a), str(run_b), "--dataset", "ml-1m", "--data-dir", str(tiny_data_dir)]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(REPO / "compare.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert (
        f"Loaded {run_a / 'epoch_0002.pt'} (2 epochs)" in out and f"Loaded {run_b / 'epoch_0002.pt'} (2 epochs)" in out
    )

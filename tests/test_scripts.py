"""Smoke tests: v1-v3 train and evaluate end to end on a tiny dataset, and so do v7 and v9 with
--time-bias-from next.

v4+ get the same end-to-end check, and more, from test_checkpoint.py.
"""

import math
import re
import runpy
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("script", ["train_v1.py", "train_v2.py", "train_v3.py"])
def test_script_trains_and_evaluates(script, small_data_dir, monkeypatch, capsys):
    argv = [script, "--dataset", "ml-1m", "--data-dir", str(small_data_dir), "--device", "cpu"]
    argv += ["--dim", "16", "--blocks", "1", "--heads", "2", "--max-len", "8", "--batch-size", "4"]
    argv += ["--epochs", "2", "--eval-every", "2"]
    if script != "train_v1.py":  # v1 always uses one negative
        argv += ["--num-negatives", "8"]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(REPO / script), run_name="__main__")
    out = capsys.readouterr().out

    losses = [float(x) for x in re.findall(r"Avg loss: ([-\d.naif]+)", out)]
    assert len(losses) == 2 and all(math.isfinite(x) for x in losses)
    hr, ndcg = map(float, re.search(r"Test metrics: HR@10: ([\d.]+) NDCG@10: ([\d.]+)", out).groups())
    assert 0 <= ndcg <= hr <= 1


@pytest.mark.parametrize("script", ["train_v7.py", "train_v9.py"])
def test_time_bias_from_next_trains_and_evaluates(script, tiny_data_dir, tmp_path, monkeypatch, capsys):
    # --time-bias-from next, the opt-in that measures time gaps from the predicted item
    argv = [script, "--dataset", "ml-1m", "--data-dir", str(tiny_data_dir), "--device", "cpu"]
    argv += ["--dim", "16", "--blocks", "1", "--heads", "2", "--max-len", "8", "--batch-size", "4"]
    argv += ["--num-negatives", "4", "--epochs", "2", "--eval-every", "1", "--checkpoint-dir", str(tmp_path)]
    argv += ["--time-bias-from", "next"]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(REPO / script), run_name="__main__")
    out = capsys.readouterr().out
    assert re.search(r"Avg loss: [\d.]+ .* HR@10: [\d.]+", out)  # validation runs as usual
    hr, ndcg = map(float, re.search(r"Test metrics: HR@10: ([\d.]+) NDCG@10: ([\d.]+)", out).groups())
    assert 0 <= ndcg <= hr <= 1

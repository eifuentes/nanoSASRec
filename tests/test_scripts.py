"""Smoke tests: v1-v3 train and evaluate end to end on a tiny dataset, and so do v7 and v9 with
--time-bias-from next. v6+ also run on data.py's train-test and train splits.

v4+ get the same end-to-end check, and more, from test_checkpoint.py.
"""

import json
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


@pytest.mark.parametrize("split", ["train-test", "train"])
@pytest.mark.parametrize("script", ["train_v6.py", "train_v9.py"])
def test_scripts_skip_what_the_split_leaves_out(
    script, split, tiny_data_dir_with_split, tmp_path, monkeypatch, capsys
):
    # train-test: no validation during training, test at the end. train: no evaluation at all.
    argv = [script, "--dataset", "ml-1m", "--data-dir", str(tiny_data_dir_with_split(split)), "--device", "cpu"]
    argv += ["--dim", "16", "--blocks", "1", "--heads", "2", "--max-len", "8", "--batch-size", "4"]
    argv += ["--num-negatives", "4", "--epochs", "2", "--eval-every", "1", "--checkpoint-dir", str(tmp_path / "ckpt")]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(REPO / script), run_name="__main__")
    out = capsys.readouterr().out
    assert f"Split: {split}" in out
    assert len(re.findall(r"Avg loss: [\d.]+", out)) == 2  # both epochs trained
    assert not re.search(r"Avg loss: [\d.]+ .* HR@10", out)  # no validation
    assert ("Test metrics" in out) == (split == "train-test")


@pytest.mark.parametrize("script", ["train_v1.py", "train_v2.py", "train_v3.py", "train_v4.py"])
def test_v1_to_v4_refuse_a_split_without_validation_and_test(script, tiny_data_dir_with_split, monkeypatch):
    data_dir = str(tiny_data_dir_with_split("train"))
    monkeypatch.setattr(sys, "argv", [script, "--dataset", "ml-1m", "--data-dir", data_dir, "--device", "cpu"])
    with pytest.raises(AssertionError, match="v1-v4 need the train-valid-test split"):
        runpy.run_path(str(REPO / script), run_name="__main__")


def test_a_split_file_from_before_the_split_option_asks_for_a_rerun(tiny_data_dir, monkeypatch):
    path = tiny_data_dir / "ml-1m" / "split.json"
    old = json.loads(path.read_text())
    del old["split"]
    path.write_text(json.dumps(old))
    monkeypatch.setattr(sys, "argv", ["train_v6.py", "--dataset", "ml-1m", "--data-dir", str(tiny_data_dir)])
    with pytest.raises(AssertionError, match="re-run `python data.py"):
        runpy.run_path(str(REPO / "train_v6.py"), run_name="__main__")


def test_time_bias_study_runs_on_four_tiny_runs(tiny_data_dir, tmp_path, monkeypatch, capsys):
    # study_time_bias.py compares runs trained with own and with next. Train its four runs at
    # toy size, then check it prints both tables and saves every user's rank.
    import study_time_bias

    common = ["--dataset", "ml-1m", "--data-dir", str(tiny_data_dir), "--device", "cpu"]
    tiny = ["--dim", "16", "--blocks", "1", "--heads", "2", "--max-len", "8", "--batch-size", "4"]
    tiny += ["--num-negatives", "4", "--epochs", "1"]
    runs = {}
    for label, run_name in study_time_bias.RUNS.items():
        script = run_name.split("-")[0] + ".py"
        argv = [script, *common, *tiny, "--checkpoint-dir", str(tmp_path / label)]
        argv += ["--time-bias-from", "next"] if label.endswith("next") else []
        monkeypatch.setattr(sys, "argv", argv)
        runpy.run_path(str(REPO / script), run_name="__main__")
        runs[label] = str(next((tmp_path / label).iterdir()))
    monkeypatch.setattr(study_time_bias, "RUNS", runs)
    out_path = tmp_path / "study.json"
    monkeypatch.setattr(sys, "argv", ["study_time_bias.py", *common, "--checkpoint-dir", "", "--out", str(out_path)])
    capsys.readouterr()
    study_time_bias.main()
    out = capsys.readouterr().out

    assert "## 1. HR@10 by the gap" in out and "## 2. HR@10 of the next models" in out
    saved = json.loads(out_path.read_text())
    num_users = len(saved["gaps"]["test"])
    assert set(saved["ranks"]["HSTU, own"]["test"]) == {"exact"}  # an own model reads no request time
    shifted = saved["ranks"]["HSTU, next"]["test"]
    assert set(shifted) == {"exact", "1 minute", "10 minutes", "1 hour", "1 day", "last input"}
    assert all(len(ranks) == num_users for ranks in shifted.values())

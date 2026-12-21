"""Smoke tests: v1-v3 train and evaluate end to end on a tiny dataset, and v6+ run on data.py's
train-test and train splits.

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


@pytest.mark.parametrize("split", ["train-test", "train"])
@pytest.mark.parametrize("script", ["train_v6.py", "train_v7.py", "train_v8.py", "train_v9.py", "train_v11.py"])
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


@pytest.mark.parametrize("script", ["train_v6.py", "train_v7.py", "train_v8.py", "train_v9.py", "train_v11.py"])
def test_a_final_fit_keeps_its_model_without_periodic_checkpoints(
    script, tiny_data_dir_with_split, tmp_path, monkeypatch
):
    # with --split train the last epoch's weights are the model, so they are saved even with --checkpoint-every 0
    argv = [script, "--dataset", "ml-1m", "--data-dir", str(tiny_data_dir_with_split("train")), "--device", "cpu"]
    argv += ["--dim", "16", "--blocks", "1", "--heads", "2", "--max-len", "8", "--batch-size", "4"]
    argv += ["--num-negatives", "4", "--epochs", "2", "--checkpoint-every", "0"]
    argv += ["--checkpoint-dir", str(tmp_path / "ckpt")]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(REPO / script), run_name="__main__")
    assert [p.name for p in (tmp_path / "ckpt").glob("*/*.pt")] == ["epoch_0002.pt"]


@pytest.mark.parametrize("script", ["train_v1.py", "train_v2.py", "train_v3.py", "train_v4.py"])
def test_v1_to_v4_refuse_a_split_without_validation_and_test(script, tiny_data_dir_with_split, monkeypatch):
    data_dir = str(tiny_data_dir_with_split("train"))
    monkeypatch.setattr(sys, "argv", [script, "--dataset", "ml-1m", "--data-dir", data_dir, "--device", "cpu"])
    with pytest.raises(AssertionError, match="v1-v4 need the train-valid-test split"):
        runpy.run_path(str(REPO / script), run_name="__main__")


@pytest.mark.parametrize("script", ["train_v1.py", "train_v2.py", "train_v3.py", "train_v4.py", "train_v6.py"])
@pytest.mark.parametrize("saved", ["0.9.0", None])  # None: a split from 0.5.0 or earlier, which recorded no version
def test_a_split_from_another_version_of_data_py_asks_for_a_rerun(script, saved, tiny_data_dir, monkeypatch):
    # an older data.py may have written other data under the same names, and it would load without error
    path = tiny_data_dir / "ml-1m" / "split.json"
    old = json.loads(path.read_text())
    del old["data_version"]
    if saved:
        old["data_version"] = saved
    path.write_text(json.dumps(old))
    monkeypatch.setattr(sys, "argv", [script, "--dataset", "ml-1m", "--data-dir", str(tiny_data_dir)])
    with pytest.raises(AssertionError, match=rf"data version {saved or 'none'}, now .*re-run `python data.py"):
        runpy.run_path(str(REPO / script), run_name="__main__")


def test_every_copy_of_a_version_agrees_and_names_a_release():
    # The single-file scripts keep their own copy of each version, so a change has to reach every copy
    def versions(name, *paths):
        return {re.search(rf'^ *{name} = "(.+)"', (REPO / p).read_text(), re.MULTILINE).group(1) for p in paths}

    data = versions("DATA_VERSION", "data.py", "sasrec/dataset.py", *(f"train_v{v}.py" for v in (1, 2, 3, 4)))
    sasrec = versions("WEIGHTS_VERSION", "train_v4.py") | versions("weights_version", "sasrec/model/sasrec.py")
    hstu = versions("weights_version", "sasrec/model/hstu.py")
    unversioned = versions("UNVERSIONED", "sasrec/checkpoint.py")
    # pyproject.toml and CITATION.cff both state the package's version
    package = versions("version", "pyproject.toml") | {
        re.search(r'^version: "(.+)"', (REPO / "CITATION.cff").read_text(), re.MULTILINE).group(1)
    }
    for copies in (data, sasrec, hstu, unversioned, package):
        assert len(copies) == 1 and re.fullmatch(r"\d+\.\d+\.\d+", copies.pop())


@pytest.mark.parametrize("module", ["sasrec", "train_v4"])  # v4 and v5 use train_v4.py's own copy
def test_git_sha_comes_from_the_launching_machine_on_modal(module, monkeypatch):
    # Modal's image has no .git, so remote.py passes the launching commit in an environment variable
    get_git_sha = __import__(module).get_git_sha

    monkeypatch.setenv("NANOSASREC_GIT_SHA", "abc1234-dirty")
    assert get_git_sha() == "abc1234-dirty"
    monkeypatch.delenv("NANOSASREC_GIT_SHA")
    assert re.fullmatch(r"[0-9a-f]{7,}(-dirty)?|unknown", get_git_sha())

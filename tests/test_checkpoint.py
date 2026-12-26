"""Tests that a resumed training run matches one that was never interrupted, and that a run never
resumes a checkpoint it shouldn't."""

import argparse
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import train_v4
from sasrec import checkpoint

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = ["train_v4.py", "train_v6.py", "train_v7.py", "train_v8.py", "train_v9.py", "train_v11.py"]


def test_resume_restores_every_rng_stream(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    args = type("Args", (), {})()  # save() only records vars(args)
    torch.manual_seed(0), np.random.seed(0), random.seed(0)

    checkpoint.save(str(tmp_path), 1, model, optimizer, args)
    expected = (random.random(), np.random.rand(), torch.rand(1).item())

    # Draw more numbers so every generator moves on, then resume
    random.random(), np.random.rand(), torch.rand(1)
    assert checkpoint.resume(str(tmp_path), model, optimizer) == 1
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected


def _parser(**extra_flags):
    parser = argparse.ArgumentParser(prog="train_vX.py")
    parser.add_argument("--dataset", default="ml-1m")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-negatives", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    for flag, default in extra_flags.items():
        parser.add_argument(f"--{flag}", default=default)
    return parser


def test_new_flag_at_its_default_keeps_the_run_name():
    before = _parser()
    after = _parser(phi1="silu")  # a flag added to the script later
    name = checkpoint.run_dir("ckpt", before, before.parse_args([]))
    assert checkpoint.run_dir("ckpt", after, after.parse_args([])) == name
    assert checkpoint.run_dir("ckpt", after, after.parse_args(["--phi1", "swish-layernorm"])) != name


def test_another_split_gets_its_own_run_directory():
    # data.py --split train trains on more items than the default split, so it must not
    # resume the default split's checkpoints. The default keeps the name runs already have.
    parser = _parser()
    args = parser.parse_args([])
    default = checkpoint.run_dir("ckpt", parser, args)
    assert checkpoint.run_dir("ckpt", parser, args, split="train-valid-test") == default
    assert checkpoint.run_dir("ckpt", parser, args, split="train") != default


def test_resume_refuses_a_checkpoint_written_under_an_old_default(tmp_path):
    # Defaults are left out of the run name, so changing one gives the new runs the old
    # runs' name. Resuming must catch it instead of continuing the old run.
    old, new = _parser(), _parser()
    new.set_defaults(num_negatives=256)
    assert checkpoint.run_dir("ckpt", old, old.parse_args([])) == checkpoint.run_dir("ckpt", new, new.parse_args([]))
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    checkpoint.save(str(tmp_path), 1, model, optimizer, old.parse_args([]))
    with pytest.raises(ValueError, match="num_negatives: 128 -> 256"):
        checkpoint.resume(str(tmp_path), model, optimizer, new.parse_args([]))
    assert checkpoint.resume(str(tmp_path), model, optimizer, old.parse_args([])) == 1


def test_resume_refuses_a_checkpoint_with_an_argument_the_script_no_longer_has(tmp_path):
    # A removed flag isn't in the run name either: a default run from older code gets the same
    # name as a default run now, though it may have trained a different model.
    old, new = _parser(), _parser()
    old.add_argument("--time-bias-from", type=str, default="own")
    assert checkpoint.run_dir("ckpt", old, old.parse_args([])) == checkpoint.run_dir("ckpt", new, new.parse_args([]))
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    checkpoint.save(str(tmp_path), 1, model, optimizer, old.parse_args([]))
    with pytest.raises(ValueError, match="time_bias_from: 'own' -> no longer an argument"):
        checkpoint.resume(str(tmp_path), model, optimizer, new.parse_args([]))


def test_v4s_own_resume_refuses_changed_and_removed_arguments(tmp_path):
    # train_v4.py keeps its own copy of the two checks above
    old, new, older = _parser(), _parser(), _parser()
    new.set_defaults(num_negatives=256)
    older.add_argument("--time-bias-from", type=str, default="own")
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    train_v4.save_checkpoint(str(tmp_path / "a"), 1, model, optimizer, old.parse_args([]))
    with pytest.raises(ValueError, match="num_negatives: 128 -> 256"):
        train_v4.resume_checkpoint(str(tmp_path / "a"), model, optimizer, new.parse_args([]))
    assert train_v4.resume_checkpoint(str(tmp_path / "a"), model, optimizer, old.parse_args([])) == 1
    train_v4.save_checkpoint(str(tmp_path / "b"), 1, model, optimizer, older.parse_args([]))
    with pytest.raises(ValueError, match="time_bias_from: 'own' -> no longer an argument"):
        train_v4.resume_checkpoint(str(tmp_path / "b"), model, optimizer, old.parse_args([]))


def test_resume_ignores_checkpoints_past_the_requested_epochs(tmp_path):
    # The run name leaves out --epochs, so a 3-epoch run shares its directory with a longer run
    # of the same command. It must not load that run's later checkpoints and report them as its own.
    parser = _parser()  # --epochs defaults to 3
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    for epoch in (2, 6):
        checkpoint.save(str(tmp_path), epoch, model, optimizer, parser.parse_args([]))
    assert checkpoint.resume(str(tmp_path), model, optimizer, parser.parse_args([])) == 2
    assert checkpoint.resume(str(tmp_path), model, optimizer, parser.parse_args(["--epochs", "6"])) == 6
    assert checkpoint.resume(str(tmp_path), model, optimizer, parser.parse_args(["--epochs", "1"])) == 0


def test_resume_refuses_a_checkpoint_saved_under_another_version_of_the_model(tmp_path):
    # A code change can make the same weights compute something else without changing any argument,
    # so the run keeps its name. The model's weights_version is what tells its checkpoints apart.
    model = torch.nn.Linear(2, 2)  # no weights_version of its own: counts as 0.5.0 (checkpoint.UNVERSIONED)
    optimizer = torch.optim.Adam(model.parameters())
    checkpoint.save(str(tmp_path), 1, model, optimizer, _parser().parse_args([]))
    assert checkpoint.resume(str(tmp_path), model, optimizer) == 1
    model.weights_version = "1.0.0"  # the model's code changed after the checkpoint was saved
    with pytest.raises(ValueError, match="weights version 0.5.0, and this model's weights last changed in 1.0.0"):
        checkpoint.resume(str(tmp_path), model, optimizer)


def test_a_checkpoint_records_the_commit_that_saved_it(tmp_path, monkeypatch):
    # nothing checks it: it answers "which code trained this?" when the log is gone
    monkeypatch.setenv("NANOSASREC_GIT_SHA", "abc1234")
    model = torch.nn.Linear(2, 2)
    checkpoint.save(str(tmp_path), 1, model, torch.optim.Adam(model.parameters()), _parser().parse_args([]))
    assert torch.load(tmp_path / "epoch_0001.pt", weights_only=False)["git_sha"] == "abc1234"


def _train(script, data_dir, checkpoint_dir, epochs, eval_every, monkeypatch, extra=()):
    argv = [script, "--dataset", "ml-1m", "--data-dir", str(data_dir), "--device", "cpu"]
    argv += ["--dim", "16", "--blocks", "1", "--heads", "2", "--max-len", "8", "--batch-size", "4"]
    argv += ["--num-negatives", "4", "--epochs", str(epochs), "--eval-every", str(eval_every)]
    argv += ["--checkpoint-dir", str(checkpoint_dir), "--checkpoint-every", "1", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(REPO / script), run_name="__main__")
    (run,) = Path(checkpoint_dir).iterdir()  # one run directory per command
    return torch.load(run / f"epoch_{epochs:04d}.pt", weights_only=False)


@pytest.mark.parametrize("script", SCRIPTS)
def test_resumed_run_matches_uninterrupted_run(script, tiny_data_dir, tmp_path, monkeypatch, capsys):
    straight = _train(script, tiny_data_dir, tmp_path / "straight", 3, 3, monkeypatch)

    # Stop after 1 epoch, then run the same command with --epochs 3. It resumes from epoch 1.
    # A different --eval-every also checks that evaluation doesn't disturb the training RNGs.
    _train(script, tiny_data_dir, tmp_path / "resumed", 1, 1, monkeypatch)
    capsys.readouterr()
    resumed = _train(script, tiny_data_dir, tmp_path / "resumed", 3, 1, monkeypatch)
    # without this, a run that silently restarted from scratch would also match
    assert "(1 epochs completed)" in capsys.readouterr().out

    for name, weights in straight["model"].items():
        assert torch.equal(weights, resumed["model"][name]), name
    for param_id, state in straight["optimizer"]["state"].items():
        for key, value in state.items():
            assert torch.equal(value, resumed["optimizer"]["state"][param_id][key]), (param_id, key)


@pytest.mark.parametrize("script", ["train_v4.py", "train_v9.py"])
def test_a_shorter_rerun_reports_its_own_epoch(script, tiny_data_dir, tmp_path, monkeypatch, capsys):
    # A run can be extended in its run directory by asking for more epochs. Asking for the shorter
    # length again must load that length's checkpoint, not the later one under a "[Epochs 1]" label.
    _train(script, tiny_data_dir, tmp_path / "ckpt", 2, 1, monkeypatch)
    capsys.readouterr()
    _train(script, tiny_data_dir, tmp_path / "ckpt", 1, 1, monkeypatch)
    out = capsys.readouterr().out
    assert "epoch_0001.pt (1 epochs completed)" in out and "[Epochs 1] Test metrics" in out


def _forget_weights_version(checkpoint_dir, **saved_args):
    """Rewrite a run's checkpoints the way 0.5.0 saved them: with no weights version, and for
    train_v8.py with its --init flag, which 1.0.0 removed. saved_args changes or adds saved
    arguments; None removes one.
    """
    for path in Path(checkpoint_dir).glob("*/epoch_*.pt"):
        state = torch.load(path, weights_only=False)
        del state["weights_version"]
        if path.parent.name.startswith("train_v8-"):
            state["args"]["init"] = "hstu"  # 0.5.0's default
        for name, value in saved_args.items():
            state["args"].pop(name) if value is None else state["args"].update({name: value})
        torch.save(state, path)


@pytest.mark.parametrize("script", ["train_v4.py", "train_v6.py", "train_v7.py"])
def test_v4_to_v7_refuse_a_checkpoint_from_before_their_input_scale(script, tiny_data_dir, tmp_path, monkeypatch):
    # v4-v7 used to read the item embeddings unscaled, and their attention used to read padding. A run
    # from then has the name it would have now, so without the version check a rerun would resume its
    # weights under a model that computes something else with them.
    _train(script, tiny_data_dir, tmp_path / "ckpt", 1, 1, monkeypatch)
    _forget_weights_version(tmp_path / "ckpt")
    with pytest.raises(ValueError, match="weights version 0.5.0, and this model's weights last changed in 1.0.0"):
        _train(script, tiny_data_dir, tmp_path / "ckpt", 2, 1, monkeypatch)


@pytest.mark.parametrize("script", ["train_v8.py", "train_v9.py", "train_v11.py"])
def test_v8_on_resume_a_checkpoint_from_before_weights_versions(script, tiny_data_dir, tmp_path, monkeypatch, capsys):
    # HSTU's layer computes what it did then, so its older checkpoints stay good
    _train(script, tiny_data_dir, tmp_path / "ckpt", 1, 1, monkeypatch)
    _forget_weights_version(tmp_path / "ckpt")
    capsys.readouterr()
    _train(script, tiny_data_dir, tmp_path / "ckpt", 2, 1, monkeypatch)
    assert "(1 epochs completed)" in capsys.readouterr().out


def test_v8_refuses_a_checkpoint_trained_with_the_init_it_no_longer_has(tiny_data_dir, tmp_path, monkeypatch):
    # 0.5.0's train_v8.py had --init. A run saved with its default, HSTU's init, is the run today's
    # code makes (the test above). One saved with --init sasrec started from weights this code can't draw.
    _train("train_v8.py", tiny_data_dir, tmp_path / "ckpt", 1, 1, monkeypatch)
    _forget_weights_version(tmp_path / "ckpt", init="sasrec")
    with pytest.raises(ValueError, match="init: 'sasrec' -> no longer an argument"):
        _train("train_v8.py", tiny_data_dir, tmp_path / "ckpt", 2, 1, monkeypatch)


@pytest.mark.parametrize("script", ["train_v8.py", "train_v9.py", "train_v11.py"])
def test_v8_on_refuse_a_checkpoint_from_before_0_5_0(script, tiny_data_dir, tmp_path, monkeypatch):
    # Before 0.5.0, HSTU measured its time gaps from each position's own item, and checkpoints recorded
    # no version then either. Those scripts had no --min-train-items, which is how such a run is told
    # from a 0.5.0 one.
    _train(script, tiny_data_dir, tmp_path / "ckpt", 1, 1, monkeypatch)
    _forget_weights_version(tmp_path / "ckpt", min_train_items=None)
    with pytest.raises(ValueError, match="weights version 0.4.0 or earlier, and this model's weights last changed"):
        _train(script, tiny_data_dir, tmp_path / "ckpt", 2, 1, monkeypatch)


def test_deterministic_flag_resumes_the_same_run(tiny_data_dir, tmp_path, monkeypatch, capsys):
    # --deterministic only fixes the GPU's summation order, so a run started without it
    # can be resumed with it: same run directory, and on CPU the same weights.
    # --deterministic sets this variable for cuBLAS; monkeypatch puts back whatever it held before the test
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    straight = _train("train_v7.py", tiny_data_dir, tmp_path / "straight", 2, 2, monkeypatch)
    _train("train_v7.py", tiny_data_dir, tmp_path / "resumed", 1, 1, monkeypatch)
    capsys.readouterr()
    try:
        resumed = _train("train_v7.py", tiny_data_dir, tmp_path / "resumed", 2, 1, monkeypatch, ["--deterministic"])
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(False)  # global setting: don't leak into other tests
    assert "(1 epochs completed)" in capsys.readouterr().out
    for name, weights in straight["model"].items():
        assert torch.equal(weights, resumed["model"][name]), name

"""Tests that run each training script end to end on a tiny dataset: v1-v3 train and evaluate, every
script validates during training and tests once at the end, and v6+ run on data.py's train-test and
train splits.

v4+ get more end-to-end checks from test_checkpoint.py.
"""

import importlib
import json
import math
import re
import runpy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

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


EVERY_SCRIPT = [
    "train_v1",
    "train_v2",
    "train_v3",
    "train_v4",
    "train_v6",
    "train_v7",
    "train_v8",
    "train_v9",
    "train_v11",
]


def _run_main(script, data_dir, tmp_path, monkeypatch, extra=()):
    """Run a script's main() on tiny data for 2 epochs, validating after each. Returns the imported module."""
    module = importlib.import_module(script)
    argv = [f"{script}.py", "--dataset", "ml-1m", "--data-dir", str(data_dir), "--device", "cpu"]
    argv += ["--dim", "16", "--blocks", "1", "--heads", "2", "--max-len", "8", "--batch-size", "4"]
    argv += ["--epochs", "2", "--eval-every", "1", *extra]
    if script != "train_v1":  # v1 always uses one negative
        argv += ["--num-negatives", "4"]
    if script not in ("train_v1", "train_v2", "train_v3"):  # v4+ save checkpoints
        argv += ["--checkpoint-dir", str(tmp_path / "ckpt")]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    return module


@pytest.mark.parametrize("script", EVERY_SCRIPT)
def test_scripts_validate_during_training_and_test_once_at_the_end(script, small_data_dir, tmp_path, monkeypatch):
    # Nothing is picked on the test set: it is scored once, after the last epoch. Every evaluation runs
    # in eval mode, so dropout is off.
    module = importlib.import_module(script)
    calls, real = [], module.evaluate

    def recording_evaluate(*args, **kwargs):
        model = kwargs["model"] if "model" in kwargs else args[0]
        calls.append((kwargs["mode"], model.training))
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "evaluate", recording_evaluate)
    _run_main(script, small_data_dir, tmp_path, monkeypatch)
    assert calls == [("valid", False), ("valid", False), ("test", False)]


@pytest.mark.parametrize(
    "script, extra, loss, printed",
    [
        # v7 and v8 keep v2's loss settings by default: no L2 normalization, temperature 1, negatives per user
        ("train_v7", [], dict(l2_norm=False, temperature=1.0, negative_dims=2), ["residual_gate: rezero"]),
        ("train_v8", [], dict(l2_norm=False, temperature=1.0, negative_dims=2), ["residual_gate: none"]),
        # v9's defaults are HSTU's recipe
        (
            "train_v9",
            [],
            dict(l2_norm=True, temperature=0.05, negative_dims=3),
            ["negatives: position", "temperature: 0.05", "l2_norm: True"],
        ),
        # and v7 takes the same recipe through its flags ("v7 + v9's recipe")
        (
            "train_v7",
            ["--negatives", "position", "--temperature", "0.05", "--l2-norm"],
            dict(l2_norm=True, temperature=0.05, negative_dims=3),
            [],
        ),
        ("train_v8", ["--l2-norm", "--temperature", "0.1"], dict(l2_norm=True, temperature=0.1, negative_dims=2), []),
    ],
    ids=["v7", "v8", "v9", "v7-with-v9s-recipe", "v8-flags"],
)
def test_loss_settings_reach_the_loss_and_the_evaluation(
    script, extra, loss, printed, small_data_dir, tmp_path, monkeypatch, capsys
):
    # A flag that is parsed but never passed on would train or score another model without any error.
    module = importlib.import_module(script)
    seen, real_loss, real_evaluate = {"evaluate": set()}, module.sampled_softmax_loss, module.evaluate

    def recording_loss(output, pos_seq, neg_seq, table, **kwargs):
        seen["loss"] = dict(l2_norm=kwargs["l2_norm"], temperature=kwargs["temperature"], negative_dims=neg_seq.dim())
        return real_loss(output, pos_seq, neg_seq, table, **kwargs)

    def recording_evaluate(*args, **kwargs):
        seen["evaluate"].add(kwargs["l2_norm"])
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(module, "sampled_softmax_loss", recording_loss)
    monkeypatch.setattr(module, "evaluate", recording_evaluate)
    _run_main(script, small_data_dir, tmp_path, monkeypatch, extra)
    assert seen["loss"] == loss
    assert seen["evaluate"] == {loss["l2_norm"]}  # scored the way it was trained, on validation and on test
    out = capsys.readouterr().out
    for line in printed:  # the defaults, as the run's header prints them
        assert f"  {line}\n" in out


def test_v6_gates_its_residuals_with_rezero_by_default(small_data_dir, tmp_path, monkeypatch, capsys):
    _run_main("train_v6", small_data_dir, tmp_path, monkeypatch)
    assert "  residual_gate: rezero\n" in capsys.readouterr().out


class NoStepAdam:
    """Stands in for Adam and never moves a weight, so every batch of a run sees the model as it started."""

    def __init__(self, params, lr, betas):
        pass

    def zero_grad(self):
        pass

    def step(self):
        pass


def _bce(scores, pos_seq, neg_seq, args, num_items):
    # v1: one negative for each position. softplus(-x) = -log(sigmoid(x)); softplus(x) = -log(1 - sigmoid(x))
    return F.softplus(-scores["pos"]) + F.softplus(scores["neg_at_its_position"])


def _sampled_softmax(scores, pos_seq, neg_seq, args, num_items):
    # v2, v4, v6: the positive is candidate 0 of 1 + num_negs in one softmax
    logits = torch.cat([scores["pos"].unsqueeze(-1), scores["neg_at_every_position"]], dim=-1)
    return F.cross_entropy(
        logits.flatten(0, 1), torch.zeros(pos_seq.numel(), dtype=torch.long), reduction="none"
    ).view(pos_seq.shape)


def _gbce(scores, pos_seq, neg_seq, args, num_items):
    # v3: BCE over the positive and every negative, the positive's term scaled by beta, averaged over the terms
    alpha = args["num_negatives"] / (num_items - 1)
    beta = alpha * (args["t"] * (1 - 1 / alpha) + 1 / alpha)
    negatives = F.softplus(scores["neg_at_every_position"]).sum(dim=-1)
    return (beta * F.softplus(-scores["pos"]) + negatives) / (args["num_negatives"] + 1)


@pytest.mark.parametrize(
    "script, written_out, extra",
    [
        ("train_v1", _bce, []),
        ("train_v2", _sampled_softmax, []),
        ("train_v3", _gbce, []),
        ("train_v3", _gbce, ["--t", "0.2"]),
        ("train_v4", _sampled_softmax, ["--checkpoint-every", "0"]),
        ("train_v6", _sampled_softmax, ["--checkpoint-every", "0"]),
    ],
    ids=["v1-bce", "v2-sampled-softmax", "v3-gbce", "v3-gbce-t0.2", "v4-sampled-softmax", "v6-sampled-softmax"],
)
def test_the_loss_a_script_prints_is_its_loss_written_out_another_way(
    script, written_out, extra, small_data_dir, tmp_path, monkeypatch, capsys
):
    # v1-v6 write their loss inline, in the training loop. Run one epoch with an optimizer that never
    # steps and no dropout, so the model stays as it started; record the batches; then compute the
    # loss again from them with PyTorch's own functions. Positions whose target is padding don't count.
    module = importlib.import_module(script)
    batches, captured, real_sample = [], {}, module.sample_batch

    def recording_sample(*args, **kwargs):
        batch = real_sample(*args, **kwargs)
        batches.append(batch[:3])  # inputs, targets, negatives (v6's fourth array is timestamps, unused)
        return batch

    def capture_model(*args, **kwargs):
        captured["model"] = kwargs["model"] if "model" in kwargs else args[0]
        captured["num_items"] = kwargs["num_items"] if "num_items" in kwargs else args[5]
        return 0.0, 0.0

    def model_with_larger_item_embeddings(*args, **kwargs):
        # the scripts start their item embeddings small, so every first score is close to 0 and a wrong
        # loss would print nearly the same number. Scores of order 1 tell the losses apart.
        model = real_model(*args, **kwargs)
        with torch.no_grad():
            model.item_embedding_table.weight.normal_(0, 0.3)
            model.item_embedding_table.weight[0] = 0  # the padding row stays zero
        return model

    real_model = module.SASRec
    monkeypatch.setattr(module, "SASRec", model_with_larger_item_embeddings)
    monkeypatch.setattr(module, "Adam", NoStepAdam)
    monkeypatch.setattr(module, "sample_batch", recording_sample)
    monkeypatch.setattr(module, "evaluate", capture_model)
    monkeypatch.setattr(module, "demo", lambda *args, **kwargs: None)
    argv = [f"{script}.py", "--dataset", "ml-1m", "--data-dir", str(small_data_dir), "--device", "cpu"]
    # --max-len 12: the 16 users have 8 to 12 training items, so most rows start with padding
    argv += ["--dim", "16", "--blocks", "1", "--heads", "2", "--max-len", "12", "--batch-size", "4"]
    argv += ["--dropout", "0", "--epochs", "1", "--eval-every", "1", *extra]
    if script != "train_v1":  # v1 always uses one negative
        argv += ["--num-negatives", "4"]
    if script in ("train_v4", "train_v6"):  # v4+ take a checkpoint folder
        argv += ["--checkpoint-dir", str(tmp_path / "ckpt")]
    args = {"t": float(extra[1]) if "--t" in extra else 0.75, "num_negatives": 4}
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    printed = float(re.search(r"Avg loss: ([\d.]+)", capsys.readouterr().out).group(1))

    model, losses = captured["model"].eval(), []
    table = model.item_embedding_table.weight
    with torch.no_grad():
        for input_seq, pos_seq, neg_seq in batches:
            input_seq, pos_seq, neg_seq = (torch.as_tensor(x) for x in (input_seq, pos_seq, neg_seq))
            output = model(input_seq)  # (batch_size, seq_len, dim)
            scores = {"pos": (output * table[pos_seq]).sum(dim=-1)}
            if neg_seq.shape == pos_seq.shape and script == "train_v1":
                scores["neg_at_its_position"] = (output * table[neg_seq]).sum(dim=-1)
            else:
                scores["neg_at_every_position"] = torch.einsum("bld,bnd->bln", output, table[neg_seq])
            loss = written_out(scores, pos_seq, neg_seq, args, captured["num_items"])
            real = pos_seq != 0
            losses.append(loss[real].mean().item())
    assert len(batches) == 4  # 16 users in batches of 4
    assert any((torch.as_tensor(pos_seq) == 0).any() for _, pos_seq, _ in batches)  # padding was in play
    assert printed == pytest.approx(sum(losses) / len(losses), abs=2e-4)


V6_ON = EVERY_SCRIPT[4:]
OUT_OF_RANGE = [
    (EVERY_SCRIPT, ["--eval-every", "0"], "--eval-every must be 1 or more, got 0"),
    (EVERY_SCRIPT, ["--batch-size", "0"], "--batch-size must be 1 or more, got 0"),
    (EVERY_SCRIPT, ["--batch-size", "17"], "--batch-size 17 is more than the 16 users"),
    (EVERY_SCRIPT, ["--max-len", "1"], "--max-len must be 2 or more, got 1"),
    (EVERY_SCRIPT, ["--dim", "50", "--heads", "8"], "--dim must be divisible by --heads, got --dim 50 and --heads 8"),
    (EVERY_SCRIPT, ["--heads", "0"], "--heads must be 1 or more, got 0"),
    (EVERY_SCRIPT, ["--topk", "0"], "--topk must be 1 or more, got 0"),
    (EVERY_SCRIPT[1:], ["--num-negatives", "0"], "--num-negatives must be 1 or more, got 0"),
    (["train_v3"], ["--t", "1.5"], "--t must be from 0 to 1, got 1.5"),
    (["train_v3"], ["--t", "-0.5"], "--t must be from 0 to 1, got -0.5"),
    # 150 items and at most 12 training items per user: v1 can draw 138 distinct negatives, enough for a window of 139
    (["train_v1"], ["--max-len", "140"], "--max-len must be 139 or less on this data"),
    (V6_ON, ["--min-train-items", "50"], "--batch-size 4 is more than the 0 users"),
]


@pytest.mark.parametrize(
    "script, flags, message",
    [(script, flags, message) for scripts, flags, message in OUT_OF_RANGE for script in scripts],
)
def test_a_flag_outside_its_range_stops_with_a_message_that_names_it(
    script, flags, message, small_data_dir, tmp_path, monkeypatch, capsys
):
    # Each of these used to end in a ZeroDivisionError, a tensor shape error or an IndexError, or to run
    # to the end having trained nothing (a loss of 0 with no negatives; a negative gBCE beta with --t above 1).
    argv = [f"{script}.py", "--dataset", "ml-1m", "--data-dir", str(small_data_dir), "--device", "cpu"]
    argv += ["--dim", "16", "--blocks", "1", "--heads", "2", "--max-len", "8", "--batch-size", "4", "--epochs", "1"]
    if script not in ("train_v1", "train_v2", "train_v3"):  # v4+ save checkpoints
        argv += ["--checkpoint-dir", str(tmp_path / "ckpt")]
    monkeypatch.setattr(sys, "argv", argv + flags)  # a flag given twice keeps its last value
    with pytest.raises(SystemExit) as stopped:
        importlib.import_module(script).main()
    assert stopped.value.code == 2  # argparse's exit code for a bad command line
    assert f"{script}.py: error: {message}" in capsys.readouterr().err


def test_v1_trains_at_the_longest_window_its_negatives_allow(small_data_dir, monkeypatch, capsys):
    # --max-len 139 draws 138 distinct negatives per user, all the unseen items the user with 12 training
    # items has. A batch of all 16 users is sure to draw that user.
    argv = ["train_v1.py", "--dataset", "ml-1m", "--data-dir", str(small_data_dir), "--device", "cpu"]
    argv += [
        "--dim",
        "16",
        "--blocks",
        "1",
        "--heads",
        "2",
        "--batch-size",
        "16",
        "--epochs",
        "1",
        "--eval-every",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv + ["--max-len", "139"])
    importlib.import_module("train_v1").main()
    assert re.search(r"Avg loss: [\d.]+", capsys.readouterr().out)


@pytest.mark.parametrize("script", EVERY_SCRIPT)
def test_the_smallest_values_the_flags_accept_train_and_evaluate(
    script, small_data_dir, tmp_path, monkeypatch, capsys
):
    # the edge of each range: a window of 2 (one item read, one predicted), one head, one negative, a batch
    # of every user, top 1
    argv = [f"{script}.py", "--dataset", "ml-1m", "--data-dir", str(small_data_dir), "--device", "cpu"]
    argv += ["--dim", "1", "--blocks", "1", "--heads", "1", "--max-len", "2", "--batch-size", "16"]
    argv += ["--epochs", "1", "--eval-every", "1", "--topk", "1"]
    if script != "train_v1":  # v1 always uses one negative
        argv += ["--num-negatives", "1"]
    if script == "train_v3":
        argv += ["--t", "1"]
    if script not in ("train_v1", "train_v2", "train_v3"):
        argv += ["--checkpoint-dir", str(tmp_path / "ckpt")]
    monkeypatch.setattr(sys, "argv", argv)
    importlib.import_module(script).main()
    out = capsys.readouterr().out
    assert math.isfinite(float(re.search(r"Avg loss: ([-\d.naif]+)", out).group(1)))
    assert "Test metrics: HR@1:" in out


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


@pytest.mark.parametrize("script", ["train_v1.py", "train_v2.py", "train_v3.py", "train_v4.py"])
def test_v1_to_v4_refuse_a_user_with_nothing_held_out(script, tiny_data_dir, monkeypatch):
    # data.py holds nothing out of a history with fewer than 3 items. v6+ skip such a user when they
    # evaluate; v1-v4 rank an item for every user, so they stop before training instead of at the
    # first evaluation.
    path = tiny_data_dir / "ml-1m" / "split.json"
    split = json.loads(path.read_text())
    split["user_train"]["1"] = split["user_train"]["1"][:2]
    split["user_valid"]["1"], split["user_test"]["1"] = [], []
    path.write_text(json.dumps(split))
    monkeypatch.setattr(
        sys, "argv", [script, "--dataset", "ml-1m", "--data-dir", str(tiny_data_dir), "--device", "cpu"]
    )
    with pytest.raises(AssertionError, match="fewer than 3 interactions"):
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
    # pyproject.toml and CITATION.cff both state the package's version
    package = versions("version", "pyproject.toml") | {
        re.search(r'^version: "(.+)"', (REPO / "CITATION.cff").read_text(), re.MULTILINE).group(1)
    }
    for copies in (data, sasrec, hstu, package):
        assert len(copies) == 1 and re.fullmatch(r"\d+\.\d+\.\d+", copies.pop())


@pytest.mark.parametrize("module", ["sasrec", "train_v4"])  # v4 and v5 use train_v4.py's own copy
def test_git_sha_comes_from_the_launching_machine_on_modal(module, monkeypatch):
    # Modal's image has no .git, so remote.py passes the launching commit in an environment variable
    get_git_sha = __import__(module).get_git_sha

    monkeypatch.setenv("NANOSASREC_GIT_SHA", "abc1234-dirty")
    assert get_git_sha() == "abc1234-dirty"
    monkeypatch.delenv("NANOSASREC_GIT_SHA")
    assert re.fullmatch(r"[0-9a-f]{7,}(-dirty)?|unknown", get_git_sha())

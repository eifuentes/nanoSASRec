"""Tests for the model pieces v4+ are built from (train_v4.py's own copy, and the shared sasrec/ package),
and for how each version's model starts.
"""

import pytest
import torch

import train_v1
import train_v2
import train_v3
import train_v4
from sasrec.model import HSTU, SASRec
from sasrec.model.sasrec import AttentionBlock

MAX_LEN = 9  # models see max_len - 1 = 8 positions
SEQ_LEN = MAX_LEN - 1
NUM_ITEMS = 30
SIZE = dict(dropout_rate=0.0, embedding_dim=16, num_blocks=2, num_heads=2)

MODELS = {
    # v6: absolute positions + ReZero
    "sasrec": lambda: SASRec(NUM_ITEMS, MAX_LEN, **SIZE, residual_gate="rezero"),
    # v7 with only the relative bias, no absolute positions
    "sasrec_relbias_only": lambda: SASRec(
        NUM_ITEMS,
        MAX_LEN,
        **SIZE,
        residual_gate="rezero",
        abs_pos_emb=False,
        rel_pos_bias="per-distance",
        rel_time_bias="log128",
    ),
    # v7: HSTU's bias forms with absolute positions on top
    "sasrec_relbias": lambda: SASRec(
        NUM_ITEMS, MAX_LEN, **SIZE, residual_gate="rezero", rel_pos_bias="per-distance", rel_time_bias="log128"
    ),
    # v8: the HSTU layer
    "hstu": lambda: HSTU(NUM_ITEMS, MAX_LEN, **SIZE),
    # v8 with every detail switched to its alternative (CURRICULUM v8)
    "hstu_every_alternative": lambda: HSTU(
        NUM_ITEMS,
        MAX_LEN,
        **SIZE,
        abs_pos_emb=False,
        input_norm=False,
        residual_gate="rezero",
        norm_affine=True,
        phi1="swish-layernorm",
    ),
    # v9: no final LayerNorm, the output gets L2-normalized instead
    "hstu_no_final_norm": lambda: HSTU(NUM_ITEMS, MAX_LEN, **SIZE, final_norm=False),
}


def _inputs():
    torch.manual_seed(0)
    items = torch.randint(1, NUM_ITEMS + 1, (2, SEQ_LEN))
    items[0, :3] = 0  # one short history, padded on the left
    # one more timestamp than items: the last column is now_ts, the time the last position predicts at
    timestamps = torch.cumsum(torch.randint(0, 100_000, (2, SEQ_LEN + 1)), dim=1)
    return items, timestamps


@pytest.mark.parametrize("name", MODELS)
def test_output_has_one_vector_per_position(name):
    model = MODELS[name]().eval()
    items, timestamps = _inputs()
    with torch.no_grad():
        out = model(items, timestamps)
    assert out.shape == (2, SEQ_LEN, 16)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", MODELS)
def test_model_cannot_see_the_future(name):
    # Causal masking: the output at position k may only depend on items 0..k and on timestamps
    # 0..k+1 (position k measures its time gaps from ts[k+1], its "now"). Change everything
    # after that, for every k, and the outputs up to k must stay the same.
    model = MODELS[name]().eval()
    # Causality is about the wiring, not the weights. Re-draw every weight so no branch starts
    # at zero: with ReZero-style init, attention adds nothing at first and the check would be vacuous.
    torch.manual_seed(1)
    for p in model.parameters():
        p.data.normal_(0, 0.5)
    items, timestamps = _inputs()
    with torch.no_grad():
        out = model(items, timestamps)
        for k in range(SEQ_LEN - 1):
            changed_items, changed_timestamps = items.clone(), timestamps.clone()
            later = changed_items[:, k + 1 :]
            changed_items[:, k + 1 :] = torch.where(later != 0, later % NUM_ITEMS + 1, later)  # other valid ids
            changed_timestamps[:, k + 2 :] += 12_345
            changed = model(changed_items, changed_timestamps)
            assert torch.allclose(out[:, : k + 1], changed[:, : k + 1], atol=1e-6), k
            assert not torch.allclose(out[:, k + 1 :], changed[:, k + 1 :]), k  # later positions do see it


def _redraw_every_weight(model):
    """Masking is about the wiring, not the weights. Re-draw every weight so no branch starts at zero:
    with ReZero-style init, attention adds nothing at first and a masking check would be vacuous."""
    torch.manual_seed(1)
    for p in model.parameters():
        p.data.normal_(0, 0.5)
    return model


# The SASRec models whose positions count back from the newest item (v4+). HSTU hides padding too, but
# its attention divides by the padded length (hstu.py), so its outputs with and without padding agree
# only up to LayerNorm's epsilon.
PADDING_FREE = {name: build for name, build in MODELS.items() if name.startswith("sasrec")}
PADDING_FREE["train_v4"] = lambda: train_v4.SASRec(NUM_ITEMS, MAX_LEN, **SIZE)


@pytest.mark.parametrize("name", PADDING_FREE)
def test_items_get_the_same_output_with_and_without_padding(name):
    # No item attends to padding, so a short history's items must get what they get when the same
    # history is fed without the padding in front, up to float rounding. train_v4.py takes no timestamps.
    model = _redraw_every_weight(PADDING_FREE[name]().eval())
    history, history_ts = (
        torch.tensor([[3, 7, 11]]),
        torch.tensor([[900_000_000, 900_000_160, 900_004_000, 900_090_000]]),
    )
    padded = torch.tensor([[0, 0, 0, 0, 0, 3, 7, 11]])
    padded_ts = torch.cat([torch.zeros(1, 5, dtype=torch.long), history_ts], dim=1)  # padding's filler is 0
    with torch.no_grad():
        if name == "train_v4":
            short, long = model(history), model(padded)
        else:
            short, long = model(history, history_ts), model(padded, padded_ts)
    assert torch.isfinite(long).all()
    assert torch.allclose(long[:, 5:], short, atol=1e-5)


@pytest.mark.parametrize("script", [train_v1, train_v2, train_v3], ids=lambda module: module.__name__)
def test_v1_to_v3_items_never_read_the_padding(script):
    # v1-v3 count positions from the left, so a padded history can't be compared with an unpadded one.
    # Instead: change what the padding positions hold (their position embeddings), and the items' outputs
    # must not move.
    model = _redraw_every_weight(script.SASRec(NUM_ITEMS, MAX_LEN, dropout_rate=0.0, embedding_dim=16).eval())
    padded = torch.tensor([[0, 0, 0, 0, 0, 3, 7, 11]])
    with torch.no_grad():
        before = model(padded)
        model.position_embedding_table.weight[:5] = torch.randn(5, 16)  # the rows only the padding uses
        after = model(padded)
    assert torch.isfinite(after).all()
    assert torch.equal(before[:, 5:], after[:, 5:])
    assert not torch.allclose(before[:, :5], after[:, :5])  # the padding positions themselves do change


@pytest.mark.parametrize("name", ["sasrec_relbias", "sasrec_relbias_only", "hstu"])
def test_the_time_bias_never_reads_a_padding_timestamp(name):
    # A padding position's timestamp is a filler 0. If an item attended to padding, its time gap to it
    # would be the date itself (now - 0), and the model could read the calendar date off a short history.
    # So: another filler, or every real date 20 years later (same gaps between ratings, another date),
    # must leave the output unchanged at every position that counts in the loss. Position 4, the last
    # padding position, is one of them: its target is the user's first item.
    model = _redraw_every_weight(MODELS[name]().eval())
    padded = torch.tensor([[0, 0, 0, 0, 0, 3, 7, 11]])
    padded_ts = torch.tensor([[0, 0, 0, 0, 0, 900_000_000, 900_000_160, 900_004_000, 900_090_000]])
    real = padded_ts > 0
    other_filler = torch.where(real, padded_ts, torch.tensor(1_234_567_890))
    twenty_years_later = padded_ts + real * 20 * 365 * 86_400
    with torch.no_grad():
        out = model(padded, padded_ts)
        assert torch.equal(out[:, 4:], model(padded, other_filler)[:, 4:])
        assert torch.allclose(out[:, 4:], model(padded, twenty_years_later)[:, 4:], atol=1e-5)


@pytest.mark.parametrize(
    "build",
    [
        lambda: train_v1.SASRec(NUM_ITEMS, MAX_LEN, dropout_rate=0.0, embedding_dim=16),
        lambda: train_v4.SASRec(NUM_ITEMS, MAX_LEN, **SIZE),
        MODELS["sasrec_relbias_only"],
    ],
    ids=["train_v1", "train_v4", "sasrec_relbias_only"],
)
def test_a_padding_position_still_has_itself_to_attend_to(build):
    # With every position hidden from it, a padding position's softmax would be 0 / 0 = NaN, and NaN
    # spreads to the whole batch through the loss. Each position keeps itself, so the output stays finite.
    model = _redraw_every_weight(build().eval())
    items, timestamps = _inputs()
    items[0] = 0  # a row of nothing but padding
    with torch.no_grad():
        out = model(items) if isinstance(model, (train_v1.SASRec, train_v4.SASRec)) else model(items, timestamps)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", ["sasrec_relbias", "hstu"])
def test_a_model_with_a_time_bias_refuses_to_run_without_timestamps(name):
    # Leaving the timestamps out would drop the time bias silently and give different scores
    model = MODELS[name]().eval()
    items, _ = _inputs()
    with pytest.raises(ValueError, match="needs timestamps"):
        model(items)


def test_rezero_gate_starts_every_block_as_a_pass_through():
    # ReZero's scalars start at 0, which switches both sublayers off: the block returns its input
    block = AttentionBlock(dropout_rate=0.0, embedding_dim=16, num_heads=2, residual_gate="rezero")
    x = 3 * torch.randn(2, SEQ_LEN, 16) + 1
    mask = torch.triu(torch.ones(SEQ_LEN, SEQ_LEN), diagonal=1).bool()
    with torch.no_grad():
        assert torch.equal(block(x, mask), x)


# train_v4.py's two wiring flags (CURRICULUM v4 and v5). Each entry is (residual_from, kv_from).
V4_WIRINGS = {
    "pre-ln": ("input", "normed"),
    "authors-code": ("normed", "input"),
    "residual-from-normed-only": ("normed", "normed"),
    "kv-from-input-only": ("input", "input"),
}


def _v4_block(wiring):
    residual_from, kv_from = V4_WIRINGS[wiring]
    torch.manual_seed(0)
    block = train_v4.AttentionBlock(
        dropout_rate=0.0, embedding_dim=16, num_heads=2, residual_from=residual_from, kv_from=kv_from
    )
    return block.eval(), torch.randn(2, SEQ_LEN, 16), torch.triu(torch.ones(SEQ_LEN, SEQ_LEN), diagonal=1).bool()


@pytest.mark.parametrize("wiring", V4_WIRINGS)
def test_v4_block_follows_its_wiring_written_out(wiring):
    block, x, mask = _v4_block(wiring)
    residual_from, kv_from = V4_WIRINGS[wiring]
    with torch.no_grad():
        q = block.norm_attn(x)  # the queries always read LayerNorm(x)
        h = (q if residual_from == "normed" else x) + block.attn(
            q, mask, key_value_input=x if kv_from == "input" else q
        )
        f = block.norm_ffn(h)
        expected = (f if residual_from == "normed" else h) + block.ffn(f)
        assert torch.allclose(block(x, mask), expected, atol=1e-6)


def test_v4_authors_code_matches_the_sasrec_reference_code():
    # The block in the SASRec authors' released code (Kang & McAuley 2018), written out:
    #   q = LayerNorm(x); x = q + Attention(queries=q, keys=x, values=x); f = LayerNorm(x); x = f + FFN(f)
    block, x, mask = _v4_block("authors-code")
    with torch.no_grad():
        q = block.norm_attn(x)
        h = q + block.attn(q, mask, key_value_input=x)
        f = block.norm_ffn(h)
        assert torch.allclose(block(x, mask), f + block.ffn(f), atol=1e-6)


def test_v4_pre_ln_matches_the_shared_block_without_a_gate():
    # v4's default wiring is the same block v6+ import, minus the gate
    block, x, mask = _v4_block("pre-ln")
    shared = AttentionBlock(dropout_rate=0.0, embedding_dim=16, num_heads=2).eval()
    shared.load_state_dict(block.state_dict())
    with torch.no_grad():
        assert torch.equal(block(x, mask), shared(x, mask))


@pytest.mark.parametrize("wiring", V4_WIRINGS)
def test_v4_model_cannot_see_the_future(wiring):
    # Keys and values reading the raw x must not leak the future either
    residual_from, kv_from = V4_WIRINGS[wiring]
    model = train_v4.SASRec(
        NUM_ITEMS,
        MAX_LEN,
        dropout_rate=0.0,
        embedding_dim=16,
        num_blocks=2,
        num_heads=2,
        attention_block_residual_from=residual_from,
        attention_block_kv_from=kv_from,
    ).eval()
    items, _ = _inputs()
    changed = items.clone()
    changed[:, -1] = items[:, -1] % NUM_ITEMS + 1
    with torch.no_grad():
        out, out_changed = model(items), model(changed)
    assert out.shape == (2, SEQ_LEN, 16)
    assert torch.allclose(out[:, :-1], out_changed[:, :-1], atol=1e-6)
    assert not torch.allclose(out[:, -1], out_changed[:, -1])


@pytest.mark.parametrize("script", [train_v1, train_v2, train_v3], ids=lambda module: module.__name__)
def test_v1_to_v3_cannot_see_the_future(script):
    # test_model_cannot_see_the_future, on each single-file script's own copy of the model: change
    # the items after position k, for every k, and the outputs up to k must stay the same
    model = _redraw_every_weight(script.SASRec(NUM_ITEMS, MAX_LEN, **SIZE)).eval()
    items, _ = _inputs()
    with torch.no_grad():
        out = model(items)
        for k in range(SEQ_LEN - 1):
            changed_items = items.clone()
            later = changed_items[:, k + 1 :]
            changed_items[:, k + 1 :] = torch.where(later != 0, later % NUM_ITEMS + 1, later)  # other valid ids
            changed = model(changed_items)
            assert torch.allclose(out[:, : k + 1], changed[:, : k + 1], atol=1e-6), k
            assert not torch.allclose(out[:, k + 1 :], changed[:, k + 1 :]), k  # later positions do see it


@pytest.mark.parametrize("script", [train_v1, train_v2, train_v3], ids=lambda module: module.__name__)
def test_v1_to_v3_start_from_the_sasrec_authors_init(script):
    # Glorot uniform for both embedding tables and every linear layer, zero biases, a zero padding row
    torch.manual_seed(0)
    num_items, dim = 3_416, 50  # ML-1M at v1's size
    model = script.SASRec(num_items, max_seq_len=200, dropout_rate=0.0, embedding_dim=dim).eval()
    items = model.item_embedding_table.weight
    # Glorot's bound for a (rows, columns) weight is sqrt(6 / (rows + columns))
    bound = (6 / (num_items + 1 + dim)) ** 0.5
    assert items.abs().max() <= bound  # uniform, so nothing lands outside the bound
    assert abs(items[1:].std().item() - bound / 3**0.5) < 0.001  # a uniform's std is bound / sqrt(3): 0.024 here
    assert torch.all(items[0] == 0)  # padding
    for name, weight in model.named_parameters():
        if name.endswith("proj.weight") or (".ffn." in name and name.endswith("weight")):
            assert weight.abs().max() <= (6 / (2 * dim)) ** 0.5, name
        if name.endswith("bias") and "norm" not in name:
            assert torch.all(weight == 0), name

    # the item embeddings are multiplied by sqrt(dim) going in, the position embeddings aren't
    seen = []
    model.dropout_embedding.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    x = torch.randint(1, num_items + 1, (2, 199))
    with torch.no_grad():
        model(x)
        expected = model.item_embedding_table(x) * dim**0.5 + model.position_embedding_table.weight
    assert torch.allclose(seen[0], expected)


# v4 to v7 at ML-1M's size: train_v4.py's own copy, v6 (ReZero) and v7 (ReZero and the relative bias)
V4_TO_V7 = {
    "train_v4": lambda: train_v4.SASRec(3_416, max_seq_len=200, dropout_rate=0.0, embedding_dim=50),
    "v6": lambda: SASRec(3_416, 200, dropout_rate=0.0, embedding_dim=50, residual_gate="rezero"),
    "v7": lambda: SASRec(
        3_416,
        200,
        dropout_rate=0.0,
        embedding_dim=50,
        residual_gate="rezero",
        rel_pos_bias="per-distance",
        rel_time_bias="log128",
    ),
}


@pytest.mark.parametrize("version", V4_TO_V7)
def test_v4_to_v7_start_from_hstus_embedding_init(version):
    # HSTU's init for the embedding tables and v7's bias tables; Glorot uniform and zero biases for linear layers
    torch.manual_seed(0)
    model = V4_TO_V7[version]().eval()
    items = model.item_embedding_table.weight
    # std 0.02, cut at 2 std, which leaves a std of about 0.88 * 0.02
    assert abs(items[1:].std().item() - 0.88 * 0.02) < 0.001
    assert items.abs().max() <= 0.04
    assert torch.all(items[0] == 0)  # padding
    # positions: Xavier normal, std sqrt(2 / (rows + columns)) = 0.09 here
    positions = model.position_embedding_table.weight
    assert abs(positions.std().item() - (2 / sum(positions.shape)) ** 0.5) < 0.005
    for name, weight in model.named_parameters():
        if name.endswith("proj.weight") or (".ffn." in name and name.endswith("weight")):
            # Glorot uniform: nothing outside sqrt(6 / (rows + columns)), and a uniform's std is its bound / sqrt(3)
            bound = (6 / sum(weight.shape)) ** 0.5
            assert weight.abs().max() <= bound, name
            assert abs(weight.std().item() - bound / 3**0.5) < 0.1 * bound, name
        if name.endswith("bias") and "norm" not in name:
            assert torch.all(weight == 0), name
    if version == "v7":
        position_table, time_table = model.relative_bias.children()
        assert abs(position_table.weight.std().item() - 0.02) < 0.006
        assert abs(time_table.weight.std().item() - 0.02) < 0.006

    # the item embeddings are multiplied by sqrt(dim) going in; positions count back from the last position
    seen = []
    model.dropout_embedding.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    x = torch.randint(1, 3_417, (2, 199))
    timestamps = torch.cumsum(torch.randint(0, 100, (2, 200)), dim=1)
    with torch.no_grad():
        if version == "v7":
            model(x, timestamps)
        else:
            model(x)
        expected = model.item_embedding_table(x) * 50**0.5 + positions.flip(0)
    assert torch.allclose(seen[0], expected)


@pytest.mark.parametrize(
    "build",
    [
        lambda: train_v4.SASRec(300, 50, dropout_rate=0.0, embedding_dim=32, num_heads=2),
        lambda: SASRec(300, 50, 0.0, 32, num_heads=2, rel_pos_bias="per-distance", rel_time_bias="log128"),
        lambda: HSTU(300, 50, 0.0, 32, num_heads=2),
    ],
    ids=["train_v4", "sasrec", "hstu"],
)
def test_no_embedding_table_keeps_pytorchs_default_init(build):
    # PyTorch starts an nn.Embedding at N(0, 1), which trains much more slowly (DETAILS.md, "Why embedding
    # tables start small"). Each model starts its tables by name, so a table added later could be missed:
    # every table must start well below that default (the largest here is the positions', at 0.16).
    torch.manual_seed(0)
    tables = [(name, module) for name, module in build().named_modules() if isinstance(module, torch.nn.Embedding)]
    assert len(tables) >= 2
    for name, table in tables:
        assert table.weight.std() < 0.5, name


def test_v4_model_is_the_shared_model_without_a_gate():
    # train_v4.py keeps its own copy of the model v6+ import. From the same seed the two must start
    # from the same weights and compute the same output, so neither copy's init or forward pass drifts.
    torch.manual_seed(0)
    own = train_v4.SASRec(NUM_ITEMS, MAX_LEN, **SIZE).eval()
    torch.manual_seed(0)
    shared = SASRec(NUM_ITEMS, MAX_LEN, **SIZE).eval()
    own_weights, shared_weights = own.state_dict(), shared.state_dict()
    assert list(own_weights) == list(shared_weights)
    for name, weight in own_weights.items():
        assert torch.equal(weight, shared_weights[name]), name
    items, _ = _inputs()
    with torch.no_grad():
        assert torch.equal(own(items), shared(items))


@pytest.mark.parametrize(
    "model_class",
    [train_v1.SASRec, train_v2.SASRec, train_v3.SASRec, train_v4.SASRec, SASRec],
    ids=lambda model_class: model_class.__module__,
)
def test_attention_projections_have_no_bias_and_feed_forward_layers_do(model_class):
    # The SASRec paper's Eq. 3 has no bias on the query, key and value projections, and its Eq. 4 has one in
    # each feed-forward layer. out_proj, which the paper doesn't have, has none either (CURRICULUM, Differences).
    model = model_class(NUM_ITEMS, MAX_LEN, dropout_rate=0.0, embedding_dim=16)
    for block in model.attn_blocks:
        for name in ("query_proj", "key_proj", "value_proj", "out_proj"):
            assert getattr(block.attn, name).bias is None, name
        first_layer, _, second_layer = block.ffn
        assert first_layer.bias is not None and second_layer.bias is not None

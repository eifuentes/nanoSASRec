"""Tests for the model pieces v4+ are built from (train_v4.py's own copy, and the shared sasrec/ package),
and for how v1-v3's model starts.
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
        init="sasrec",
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

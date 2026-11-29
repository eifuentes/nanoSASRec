"""Tests for the model pieces v4+ are built from: train_v4.py's own copy, and the shared sasrec/ package."""

import pytest
import torch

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
    # v7: relative bias, T5's buckets
    "sasrec_relbias": lambda: SASRec(
        NUM_ITEMS,
        MAX_LEN,
        **SIZE,
        residual_gate="rezero",
        abs_pos_emb=False,
        rel_pos_bias="bucket32",
        rel_time_bias="bucket32",
    ),
    # v7 with Meta's bias forms and absolute positions on top
    "sasrec_relbias_meta_forms_abs": lambda: SASRec(
        NUM_ITEMS, MAX_LEN, **SIZE, residual_gate="rezero", rel_pos_bias="per-distance", rel_time_bias="log128"
    ),
    # v8: the HSTU layer as Meta writes it
    "hstu": lambda: HSTU(NUM_ITEMS, MAX_LEN, **SIZE),
    # v8 with every detail switched back to nanoSASRec v0.3's HSTU
    "hstu_v0.3_details": lambda: HSTU(
        NUM_ITEMS,
        MAX_LEN,
        **SIZE,
        rel_pos_bias="bucket32",
        rel_time_bias="bucket32",
        bias_per_head=True,
        bias_per_layer=False,
        abs_pos_emb=False,
        input_norm=False,
        init="sasrec",
        residual_gate="rezero",
        dropout_placement="sasrec",
        norm_affine=True,
        attn_length_norm=False,
        phi1="swish-layernorm",
    ),
    # v9: no final LayerNorm, the output gets L2-normalized instead
    "hstu_no_final_norm": lambda: HSTU(NUM_ITEMS, MAX_LEN, **SIZE, final_norm=False),
}


def _inputs():
    torch.manual_seed(0)
    items = torch.randint(1, NUM_ITEMS + 1, (2, SEQ_LEN))
    items[0, :3] = 0  # one short history, padded on the left
    timestamps = torch.cumsum(torch.randint(0, 100_000, (2, SEQ_LEN)), dim=1)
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
    # Causal masking: the output at position t may only depend on items 0..t.
    # Change the last item (and its timestamp) and every earlier output must stay the same.
    model = MODELS[name]().eval()
    # Causality is about the wiring, not the weights. Re-draw every weight so no branch starts
    # at zero: with ReZero-style init, attention adds nothing at first and the check would be vacuous.
    torch.manual_seed(1)
    for p in model.parameters():
        p.data.normal_(0, 0.5)
    items, timestamps = _inputs()
    changed_items, changed_timestamps = items.clone(), timestamps.clone()
    changed_items[:, -1] = items[:, -1] % NUM_ITEMS + 1  # a different valid item id
    changed_timestamps[:, -1] += 12_345
    with torch.no_grad():
        out = model(items, timestamps)
        changed = model(changed_items, changed_timestamps)
    assert torch.allclose(out[:, :-1], changed[:, :-1], atol=1e-6)
    assert not torch.allclose(out[:, -1], changed[:, -1])  # the last position does see it


def test_rezero_gate_starts_every_block_as_a_pass_through():
    # ReZero's scalars start at 0, which switches both sublayers off: the block returns its input
    block = AttentionBlock(dropout_rate=0.0, embedding_dim=16, num_heads=2, residual_gate="rezero")
    x = 3 * torch.randn(2, SEQ_LEN, 16) + 1
    mask = torch.triu(torch.ones(SEQ_LEN, SEQ_LEN), diagonal=1).bool()
    with torch.no_grad():
        assert torch.equal(block(x, mask), x)


def test_ligr_gate_is_not_implemented_yet():
    with pytest.raises(NotImplementedError, match="#42"):
        AttentionBlock(dropout_rate=0.0, embedding_dim=16, num_heads=2, residual_gate="ligr")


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
    # The SASRec authors' block (kang205/SASRec model.py and modules.py; RecTools' SASRecTransformerLayer):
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

"""Tests that v8+'s HSTU layer (sasrec/model/hstu.py) follows HSTU (Zhai et al. 2024)."""

import pytest
import torch
import torch.nn.functional as F

from sasrec.model import HSTU
from sasrec.model.bias import RelativeAttentionBias
from sasrec.model.hstu import HSTULayer

NUM_ITEMS = 30


def _reference_layer(x, uvqk, o_weight, o_bias, rel_attn_bias, num_heads, eps=1e-6):
    """The HSTU layer (Zhai et al. 2024), written out densely as a reference.

    The variant behind the paper's ML-20M numbers: relative bias, SiLU on the projections, and U
    gating the normalized attention output. In eval mode (no dropout), for sequences without
    padding. uvqk is HSTU's (D, 4D) parameter, used as normed_x @ uvqk.
    """
    B, n, D = x.shape
    normed_x = F.layer_norm(x, normalized_shape=[D], eps=eps)
    batched_mm_output = F.silu(torch.matmul(normed_x, uvqk))
    u, v, q, k = torch.split(batched_mm_output, [D, D, D, D], dim=-1)
    qk_attn = torch.einsum("bnhd,bmhd->bhnm", q.view(B, n, num_heads, -1), k.view(B, n, num_heads, -1))
    qk_attn = qk_attn + rel_attn_bias.unsqueeze(1)
    qk_attn = F.silu(qk_attn) / n
    invalid_attn_mask = 1.0 - torch.triu(torch.ones(n, n), diagonal=1)
    qk_attn = qk_attn * invalid_attn_mask.unsqueeze(0).unsqueeze(0)
    attn_output = torch.einsum("bhnm,bmhd->bnhd", qk_attn, v.reshape(B, n, num_heads, -1)).reshape(B, n, D)
    o_input = u * F.layer_norm(attn_output, normalized_shape=[D], eps=eps)
    return F.linear(o_input, o_weight, o_bias) + x


def test_layer_matches_the_reference_hstu_layer():
    torch.manual_seed(0)
    seq_len, dim, heads = 8, 16, 4
    bias = RelativeAttentionBias(
        max_seq_len=seq_len + 1, num_heads=heads, position_bias="per-distance", time_bias="none", per_head=False
    )
    layer = HSTULayer(
        embedding_dim=dim, num_heads=heads, dropout_rate=0.0, max_seq_len=seq_len + 1, relative_bias=bias
    ).eval()
    for p in layer.parameters():
        p.data.normal_(0, 0.5)  # make every term matter
    x = torch.randn(2, seq_len, dim)
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1).expand(2, 1, seq_len, seq_len)
    with torch.no_grad():
        ours = layer(x, mask=mask)
        reference = _reference_layer(
            x, layer.uvqk_proj.weight.T, layer.out_proj.weight, layer.out_proj.bias, bias(seq_len)[:, 0], heads
        )
    assert torch.allclose(ours, reference, atol=1e-5)


def _model(**kwargs):
    torch.manual_seed(0)
    model = HSTU(NUM_ITEMS, 9, dropout_rate=0.0, embedding_dim=16, num_blocks=2, num_heads=2, **kwargs).eval()
    for p in model.parameters():
        p.data.normal_(0, 0.5)
    return model


def test_padding_changes_nothing():
    # Sequences are padded on the left. Padding keys are masked, positions count from the first
    # real item, and the padding embedding is zero, so the same history gives the same outputs
    # however much padding comes before it. Dividing by the sequence length does change with the
    # padding, but the LayerNorm after attention undoes that constant scale. Its epsilon breaks
    # that slightly, so the test shrinks it (to 1e-12, not 0: padding rows are all zero).
    model = _model()
    for layer in model.hstu_layers:
        layer.attn_norm.eps = 1e-12
    items = torch.tensor([[5, 9, 2, 7]])
    timestamps = torch.tensor([[100, 200, 5_000, 90_000, 100_000]])  # the items' times, then now_ts
    padded = torch.cat([torch.zeros(1, 4, dtype=torch.long), items], dim=1)
    # padding timestamps are garbage on purpose: masked keys must not read them
    padded_ts = torch.cat([torch.tensor([[7, 10**9, 3, 12]]), timestamps], dim=1)
    with torch.no_grad():
        assert torch.allclose(model(items, timestamps), model(padded, padded_ts)[:, 4:], atol=1e-5)


def test_hstu_init_and_input_scale():
    torch.manual_seed(0)
    model = HSTU(2_000, 200, dropout_rate=0.0, embedding_dim=256, num_blocks=1, num_heads=8)
    items = model.item_embedding_table.weight[1:]
    # std 0.02, cut at 2 std as in HSTU's truncated normal init, which leaves a std of about 0.88 * 0.02
    assert abs(items.std().item() - 0.88 * 0.02) < 0.001
    assert items.abs().max() <= 0.04  # truncated at 2 std
    assert torch.all(model.item_embedding_table.weight[0] == 0)  # padding
    assert abs(model.hstu_layers[0].uvqk_proj.weight.std().item() - 0.02) < 0.002
    # HSTU's LayerNorms in the layer have no learned scale or shift
    assert model.hstu_layers[0].input_norm.weight is None
    # no ReZero: the U gate does the gating
    assert not hasattr(model.hstu_layers[0], "residual_scalar")


def test_rezero_switch_starts_each_layer_as_a_pass_through():
    model = HSTU(
        NUM_ITEMS, 9, dropout_rate=0.0, embedding_dim=16, num_blocks=2, num_heads=2, residual_gate="rezero"
    ).eval()
    layer = model.hstu_layers[0]
    x = torch.randn(2, 8, 16)
    mask = torch.triu(torch.ones(8, 8, dtype=torch.bool), diagonal=1).expand(2, 1, 8, 8)
    with torch.no_grad():
        assert torch.equal(layer(x, mask=mask), x)


@pytest.mark.parametrize(
    "change",
    [
        {"residual_gate": "rezero"},
        {"init": "sasrec"},
        {"norm_affine": True},
        {"input_norm": False},
        {"abs_pos_emb": False},
        {"phi1": "swish-layernorm"},
    ],
    ids=lambda change: "-".join(f"{k}={v}" for k, v in change.items()),
)
def test_each_single_change_from_hstus_layer_builds_and_runs(change):
    # v8's leave-one-out ablations flip one detail at a time, so each one must work on its own
    torch.manual_seed(0)
    model = HSTU(NUM_ITEMS, 9, dropout_rate=0.1, embedding_dim=16, num_blocks=2, num_heads=2, **change)
    items = torch.randint(1, NUM_ITEMS + 1, (2, 8))
    timestamps = torch.cumsum(torch.randint(0, 100_000, (2, 9)), dim=1)  # 8 items' times, then now_ts
    model(items, timestamps).sum().backward()

"""Tests that v8+'s HSTU layer (sasrec/model/hstu.py) follows HSTU (Zhai et al. 2024)."""

import pytest
import torch
import torch.nn.functional as F

from sasrec.model import HSTU
from sasrec.model.bias import RelativeAttentionBias
from sasrec.model.hstu import HSTU_NORM_EPS, HSTULayer

NUM_ITEMS = 30


def _layer_by_hand(x, projection, out_weight, out_bias, bias, num_heads):
    """The HSTU layer's equations (Zhai et al. 2024, and CURRICULUM v8), one head at a time:

        U, V, Q, K = split(SiLU(LayerNorm(x) · W))
        A          = SiLU(Q·Kᵀ + bias) / n, keeping only keys at or before the query
        y          = x + Linear(U ⊙ LayerNorm(A·V))

    No dropout and no padding. projection is W, (dim, 4 * dim); bias is (n, n), shared by the heads.
    """
    n, dim = x.shape[-2:]
    head_dim = dim // num_heads
    u, v, q, k = F.silu(F.layer_norm(x, [dim], eps=HSTU_NORM_EPS) @ projection).chunk(4, dim=-1)
    may_attend = torch.ones(n, n).tril()  # row = query, column = key
    mixed = []
    for h in range(num_heads):
        cols = slice(h * head_dim, (h + 1) * head_dim)  # each head works in its own slice of dim
        scores = q[..., cols] @ k[..., cols].transpose(-1, -2) + bias  # (batch, n, n)
        weights = F.silu(scores) / n * may_attend
        mixed.append(weights @ v[..., cols])
    gated = u * F.layer_norm(torch.cat(mixed, dim=-1), [dim], eps=HSTU_NORM_EPS)
    return x + gated @ out_weight.T + out_bias


def test_layer_matches_the_equations_computed_by_hand():
    torch.manual_seed(0)
    seq_len, dim, heads = 8, 16, 4
    bias = RelativeAttentionBias(
        max_seq_len=seq_len + 1, num_heads=heads, position_bias="per-distance", time_bias="none", per_head=False
    )
    layer = HSTULayer(embedding_dim=dim, num_heads=heads, dropout_rate=0.0, relative_bias=bias).eval()
    for p in layer.parameters():
        p.data.normal_(0, 0.5)  # make every term matter
    x = torch.randn(2, seq_len, dim)
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1).expand(2, 1, seq_len, seq_len)
    with torch.no_grad():
        ours = layer(x, mask=mask)
        by_hand = _layer_by_hand(
            x, layer.uvqk_proj.weight.T, layer.out_proj.weight, layer.out_proj.bias, bias(seq_len)[0, 0], heads
        )
    assert torch.allclose(ours, by_hand, atol=1e-5)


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


def test_hstu_scales_item_embeddings_by_sqrt_dim():
    # HSTU multiplies the item embeddings by sqrt(dim) = 16 before the first layer
    # no position embeddings, so the first layer reads the items alone
    model = HSTU(NUM_ITEMS, 9, 0.0, 256, num_blocks=1, num_heads=8, abs_pos_emb=False).eval()
    seen = []
    model.hstu_layers[0].register_forward_pre_hook(lambda layer, args, kwargs: seen.append(args[0]), with_kwargs=True)
    items = torch.randint(1, NUM_ITEMS + 1, (2, 8))
    with torch.no_grad():
        model(items, torch.cumsum(torch.randint(0, 100, (2, 9)), dim=1))
        assert torch.allclose(seen[0], model.item_embedding_table(items) * 16.0)


def test_hstu_init():
    torch.manual_seed(0)
    model = HSTU(2_000, 200, dropout_rate=0.0, embedding_dim=256, num_blocks=1, num_heads=8)
    items = model.item_embedding_table.weight[1:]
    # std 0.02, cut at 2 std as in HSTU's truncated normal init, which leaves a std of about 0.88 * 0.02
    assert abs(items.std().item() - 0.88 * 0.02) < 0.001
    assert items.abs().max() <= 0.04  # truncated at 2 std
    assert torch.all(model.item_embedding_table.weight[0] == 0)  # padding
    assert abs(model.hstu_layers[0].uvqk_proj.weight.std().item() - 0.02) < 0.002
    # positions: Xavier normal, std sqrt(2 / (rows + columns)); the relative bias tables: std 0.02
    positions = model.position_embedding_table.weight
    assert abs(positions.std().item() - (2 / sum(positions.shape)) ** 0.5) < 0.005
    for table in model.hstu_layers[0].relative_bias.children():
        assert abs(table.weight.std().item() - 0.02) < 0.006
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


def test_padding_goes_in_as_zeros():
    # a padding position has no item, and its position embedding is taken away again before the layers
    model = HSTU(NUM_ITEMS, 9, dropout_rate=0.0, embedding_dim=16, num_blocks=1, num_heads=2).eval()
    seen = {}
    model.hstu_layers[0].register_forward_pre_hook(lambda module, args: seen.update(x=args[0]))
    items = torch.tensor([[0, 0, 0, 4, 9, 2, 7, 5]])
    timestamps = torch.tensor([[0, 0, 0, 10, 20, 30, 40, 50, 60]])
    with torch.no_grad():
        model(items, timestamps)
    assert (seen["x"][0, :3] == 0).all() and (seen["x"][0, 3:] != 0).any(dim=-1).all()

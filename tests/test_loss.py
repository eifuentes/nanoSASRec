"""Tests for the sampled softmax loss (sasrec/loss.py) and the per-position negative sampler (v9)."""

import torch

from sasrec.dataset import sample_negatives_per_position
from sasrec.loss import sampled_softmax_loss

NUM_ITEMS = 20


def _setup():
    torch.manual_seed(0)
    table = torch.nn.Embedding(NUM_ITEMS + 1, 8, padding_idx=0)
    output = torch.randn(2, 5, 8)
    pos_seq = torch.tensor([[0, 0, 3, 4, 5], [1, 2, 6, 7, 8]])  # user 1's first two targets are padding
    neg_seq = torch.tensor([[10, 11, 12], [13, 14, 15]])  # per user
    return table, output, pos_seq, neg_seq


def test_per_user_loss_is_sampled_softmax_written_out():
    table, output, pos_seq, neg_seq = _setup()
    with torch.no_grad():
        pos = (output * table(pos_seq)).sum(-1)
        neg = output @ table(neg_seq).transpose(1, 2)
        per_position = -torch.log(pos.exp() / (pos.exp() + neg.exp().sum(-1)))
        mask = pos_seq != 0
        expected = (per_position * mask).sum() / mask.sum()  # padding targets are left out
        assert torch.allclose(sampled_softmax_loss(output, pos_seq, neg_seq, table), expected)


def test_per_position_negatives_reduce_to_per_user_when_every_position_shares_them():
    table, output, pos_seq, neg_seq = _setup()
    shared = neg_seq.unsqueeze(1).expand(-1, pos_seq.size(1), -1)  # (batch, seq_len, num_negs)
    with torch.no_grad():
        assert torch.allclose(
            sampled_softmax_loss(output, pos_seq, shared, table), sampled_softmax_loss(output, pos_seq, neg_seq, table)
        )


def test_a_negative_equal_to_the_target_is_masked_out():
    table, output, pos_seq, neg_seq = _setup()
    negs = neg_seq.unsqueeze(1).expand(-1, pos_seq.size(1), -1).clone()  # (batch, seq_len, num_negs)
    negs[1, 2, 0] = pos_seq[1, 2]  # one negative draws the target itself
    with torch.no_grad():
        # expected: that negative drops out of the softmax, as if it had probability 0
        pos = (output * table(pos_seq)).sum(-1)
        neg = torch.einsum("bld,blnd->bln", output, table(negs))
        neg[1, 2, 0] = float("-inf")
        loss = torch.logsumexp(torch.cat([pos.unsqueeze(-1), neg], -1), -1) - pos
        mask = pos_seq != 0
        assert torch.allclose(sampled_softmax_loss(output, pos_seq, negs, table), (loss * mask).sum() / mask.sum())


def test_per_position_loss_skips_padding_without_changing_loss_or_gradients():
    # The loss looks up per-position negatives only where the target is real. Written out over
    # every position, padding included, it must give the same loss and the same gradients.
    table, output, pos_seq, _ = _setup()
    negs = torch.randint(1, NUM_ITEMS + 1, (*pos_seq.shape, 4), generator=torch.Generator().manual_seed(1))
    output.requires_grad_(True)
    loss = sampled_softmax_loss(output, pos_seq, negs, table, temperature=0.05, l2_norm=True)
    grads = torch.autograd.grad(loss, [output, table.weight])

    out_n = torch.nn.functional.normalize(output, dim=-1, eps=1e-6)
    items_n = torch.nn.functional.normalize(table.weight, dim=-1, eps=1e-6)
    pos = (out_n * items_n[pos_seq]).sum(-1) / 0.05
    neg = torch.einsum("bld,blnd->bln", out_n, items_n[negs]) / 0.05
    neg = neg.masked_fill(pos_seq.unsqueeze(-1) == negs, -5e4)
    dense = torch.logsumexp(torch.cat([pos.unsqueeze(-1), neg], -1), -1) - pos
    mask = pos_seq != 0
    expected = (dense * mask).sum() / mask.sum()
    expected_grads = torch.autograd.grad(expected, [output, table.weight])

    assert torch.allclose(loss, expected)
    assert torch.allclose(grads[0], expected_grads[0], atol=1e-6)
    assert torch.equal(grads[0][0, :2], torch.zeros(2, 8))  # padding positions get no gradient
    # the padding row (0) gets no gradient from the loss itself; compare the real item rows
    assert torch.allclose(grads[1][1:], expected_grads[1][1:], atol=1e-6)


def test_l2_norm_makes_the_loss_ignore_embedding_length():
    table, output, pos_seq, neg_seq = _setup()
    with torch.no_grad():
        base = sampled_softmax_loss(output, pos_seq, neg_seq, table, temperature=0.05, l2_norm=True)
        assert torch.allclose(
            sampled_softmax_loss(3 * output, pos_seq, neg_seq, table, temperature=0.05, l2_norm=True), base
        )
        # and the temperature does change it
        assert not torch.allclose(sampled_softmax_loss(output, pos_seq, neg_seq, table, l2_norm=True), base)


def test_per_position_sampler_draws_valid_items_reproducibly():
    pos_seq = torch.zeros(3, 7, dtype=torch.long)
    torch.manual_seed(1)
    negs = sample_negatives_per_position(pos_seq, NUM_ITEMS, 16)
    assert negs.shape == (3, 7, 16)
    assert negs.min() >= 1 and negs.max() <= NUM_ITEMS  # 0 is padding, never a negative
    assert len(set(negs[0].flatten().tolist())) > 16  # fresh draws at each position, not one shared set
    torch.manual_seed(1)
    assert torch.equal(sample_negatives_per_position(pos_seq, NUM_ITEMS, 16), negs)

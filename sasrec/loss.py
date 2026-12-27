"""
loss.py - sampled softmax loss for nanoSASRec v7+

Each position's true next item competes with a set of sampled negatives in one softmax
(Jean et al. 2015, Klenitskiy & Vasilev 2023). Two ways to draw the negatives:

    per user      (batch_size, num_negs): one set per user, reused at every position. The sampler
                  skips the user's history, so a negative never equals a target (v2-v8).
    per position  (batch_size, seq_len, num_negs): a fresh set at every position, drawn from the
                  whole catalog, as HSTU and eSASRec do. A negative can equal the target,
                  which collision masking handles (v9).

HSTU's training recipe (v9) adds L2 normalization and a temperature on top.

References:
    - Jean et al., ACL-IJCNLP 2015 (arxiv: 1412.2007) - Sampled softmax
    - Klenitskiy & Vasilev, RecSys 2023 (arxiv: 2309.07602) - Sampled softmax for SASRec
    - Zhai et al., KDD 2023 (arxiv: 2306.04039) - Sampled softmax with L2 norm and temperature
"""

import torch
import torch.nn.functional as F

# HSTU's value for "this negative is the target": low enough to vanish from the softmax,
# finite so it can't produce NaNs
COLLISION_LOGIT = -5e4
L2_NORM_EPS = 1e-6


def sampled_softmax_loss(
    output_embeddings: torch.Tensor,
    pos_seq: torch.Tensor,
    neg_seq: torch.Tensor,
    item_embedding_table: torch.nn.Embedding,
    temperature: float = 1.0,
    l2_norm: bool = False,
) -> torch.Tensor:
    """Mean sampled softmax loss over every position whose target isn't padding.

    Args:
        output_embeddings: (batch_size, seq_len, embedding_dim) model output at each position
        pos_seq: (batch_size, seq_len) true next item at each position, 0 for padding
        neg_seq: (batch_size, num_negs) per user, or (batch_size, seq_len, num_negs) per position
        item_embedding_table: the model's item embeddings, used to score targets and negatives
        temperature: logits are divided by this. 1.0 leaves them unchanged.
        l2_norm: L2-normalize the outputs and the item embeddings, so scores are cosine similarities

    Returns:
        scalar loss
    """
    item_embeddings = item_embedding_table.weight  # (num_items + 1, embedding_dim)
    if l2_norm:
        # unit-length vectors: dot products become cosine similarities in [-1, 1].
        # Normalizing the item table once, then looking items up, is the same as normalizing each
        # looked-up vector, and much lighter: on ML-20M, per-position negatives look up about 3 million
        # vectors a batch.
        output_embeddings = F.normalize(output_embeddings, p=2, dim=-1, eps=L2_NORM_EPS)
        item_embeddings = F.normalize(item_embeddings, p=2, dim=-1, eps=L2_NORM_EPS)
    padding_idx = item_embedding_table.padding_idx  # padding never gets a gradient, as in the table itself
    per_position = neg_seq.dim() == 3  # each position has its own negatives (v9), not one set per user
    if per_position:
        # keep only the positions with a real target before looking anything up.
        # Each position's negatives cost num_negs x embedding_dim floats, and on ML-20M only about
        # half the positions are real, so this roughly halves the loss's memory. The math is the
        # same, since padding positions are left out of the average anyway. HSTU gets a similar
        # saving from jagged tensors, which store only the real positions.
        # A short history keeps one position whose input is padding and whose target is its first
        # item (under 1% of the terms on ML-20M): the target is real, so it counts.
        real = pos_seq != 0  # (batch_size, seq_len)
        output_embeddings = output_embeddings[real]  # (num_real, embedding_dim)
        pos_seq, neg_seq = pos_seq[real], neg_seq[real]  # (num_real,), (num_real, num_negs)
    pos_embeddings = F.embedding(pos_seq, item_embeddings, padding_idx)  # (batch_size, seq_len | num_real, dim)
    neg_embeddings = F.embedding(neg_seq, item_embeddings, padding_idx)  # (batch_size | num_real, num_negs, dim)

    # score of the true next item at each position
    pos_logits = (output_embeddings * pos_embeddings).sum(dim=-1)  # (batch_size, seq_len) or (num_real,)
    if not per_position:
        # per user: score every position against the user's shared negatives with one matmul
        neg_logits = torch.matmul(output_embeddings, neg_embeddings.transpose(1, 2))  # (batch_size, seq_len, num_negs)
        # True where a position's target is one of the user's negatives: (batch_size, seq_len, 1) ==
        # (batch_size, 1, num_negs). Never true with sample_batch's negatives, which skip the user's
        # history; computed so both kinds of negatives take the same path below.
        collision = pos_seq.unsqueeze(-1) == neg_seq.unsqueeze(1)  # (batch_size, seq_len, num_negs)
    else:
        # per position: each real position against its own negatives. In the einsum, r is a real
        # position, n a negative and d the embedding dimension: one dot product per (r, n) pair
        neg_logits = torch.einsum("rd,rnd->rn", output_embeddings, neg_embeddings)  # (num_real, num_negs)
        collision = pos_seq.unsqueeze(-1) == neg_seq  # (num_real, num_negs)

    # a temperature below 1 sharpens the softmax. L2-normed scores lie in [-1, 1], where the target
    # can win at most e / (e + 256 / e), about 3% of the softmax against 256 negatives, so the loss
    # could never get near 0. Dividing by 0.05 spreads the scores over [-20, 20], which lets it.
    pos_logits = pos_logits / temperature
    neg_logits = neg_logits / temperature
    # collision masking: a negative that happens to be the target shouldn't count against it
    neg_logits = neg_logits.masked_fill(collision, COLLISION_LOGIT)

    # -log( exp(pos) / (exp(pos) + sum(exp(neg))) ), in the stable logsumexp form
    logits = torch.cat([pos_logits.unsqueeze(-1), neg_logits], dim=-1)  # (..., 1 + num_negs)
    loss = torch.logsumexp(logits, dim=-1) - pos_logits  # (batch_size, seq_len) or (num_real,)

    # average over real targets only: padding positions have no next item (per position, every
    # remaining target is already real)
    mask = pos_seq != 0
    return (loss * mask).sum() / mask.sum()

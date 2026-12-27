"""
initialization.py - how v4+ start their embedding and bias tables

HSTU's init (Zhai et al. 2024). SASRec uses it from v4 on (sasrec.py) and HSTU from v8 on
(hstu.py), both through the functions here, so the two model families start these tables the
same way and a change here changes both. Each model starts its own linear layers. train_v4.py
keeps its own copy, so it stays a single file like v1-v3.

References:
    - Zhai et al., ICML 2024 (arxiv: 2402.17152) - HSTU
"""

from typing import Optional

import torch.nn as nn

from .bias import RelativeAttentionBias

# HSTU's init std: for the item embeddings and the relative bias tables here, and for HSTU's
# UVQK projection (hstu.py)
HSTU_INIT_STD = 0.02


def init_embeddings(item_table: nn.Embedding, position_table: Optional[nn.Embedding] = None):
    """HSTU's embedding init (Zhai et al. 2024), the same in v4-v7 and v8+.

    Items: a normal with std 0.02, cut at 2 std (which leaves a std of 0.018), and a zero padding
    row. The model multiplies them by sqrt(d) going in, as v1-v3 and HSTU do, and scores items
    against the unscaled table. Positions: Xavier normal, which is Glorot's init drawn from a
    normal with std sqrt(2 / (rows + columns)).

    v1-v3 start both tables with Glorot uniform, TensorFlow's default in the code released with the
    SASRec paper. Its std depends on the catalog size: 0.024 for the items on ML-1M, 0.0086 on ML-20M. HSTU's
    std is the same on every dataset. Both are far below PyTorch's default for an embedding table,
    N(0, 1), which trains much more slowly (DETAILS.md, "Why embedding tables start small").
    """
    nn.init.trunc_normal_(item_table.weight, std=HSTU_INIT_STD, a=-2 * HSTU_INIT_STD, b=2 * HSTU_INIT_STD)
    if item_table.padding_idx is not None:
        item_table.weight.data[item_table.padding_idx].zero_()
    if position_table is not None:
        nn.init.xavier_normal_(position_table.weight)


def init_relative_bias(relative_bias: RelativeAttentionBias):
    """HSTU's init for the relative bias tables, the same in v7 and v8+: a normal with std 0.02."""
    for table in relative_bias.children():
        if isinstance(table, nn.Embedding):
            nn.init.normal_(table.weight, std=HSTU_INIT_STD)

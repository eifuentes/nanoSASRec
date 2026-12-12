"""sasrec/model - the two model families: SASRec (Transformer blocks, v6-v7) and HSTU (v8+).

Both take item IDs of shape (batch_size, seq_len), plus timestamps of shape (batch_size, seq_len + 1)
when the time bias is on (each item's time, then now_ts), and return one embedding per position,
(batch_size, seq_len, embedding_dim). Scoring an item is a
dot product with its row of item_embedding_table.
"""

from .hstu import HSTU  # noqa: F401
from .sasrec import SASRec  # noqa: F401

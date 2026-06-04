"""The message vocabulary for belief propagation.

A *message* is a normalized log-vector over a single node's states (so it
exponentiates to a distribution; `logsumexp == 0`). Factors (CPDs) produce
factor->variable messages through the CPD contract; the engine forms the
variable->factor messages and the final beliefs by adding messages in log-space.
"""
from __future__ import annotations

import numpy as np

from .._logmath import normalize

# A message is just a 1-D float array of log-probabilities. The alias documents
# intent at call sites without adding a wrapper type.
Message = np.ndarray


def uniform(card: int) -> Message:
    """The uninformative message over `card` states (normalized)."""
    return np.full(card, -np.log(card))


def combine(*msgs: Message) -> Message:
    """Pointwise product of messages in log-space (a sum), normalized. The empty
    product is left to the caller (there is no shape to default to)."""
    acc = msgs[0].astype(float).copy()
    for m in msgs[1:]:
        acc = acc + m
    return normalize(acc)

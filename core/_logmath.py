"""Numerically stable log-space helpers (numpy only).

Everything in the core stores log-probabilities; these are the primitives for
combining and marginalizing them.
"""
from __future__ import annotations

import numpy as np


def logit(p):
    """log(p / (1 - p)). Returns +/-inf at p in {1, 0} (e.g. certain priors)."""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore"):
        return np.log(p) - np.log1p(-p)


def log_sigmoid(x):
    """log(sigmoid(x)) = -softplus(-x), stable."""
    return -np.logaddexp(0.0, -np.asarray(x, dtype=float))


def logsumexp(a, axis=None):
    """Stable log(sum(exp(a))). Reduces `axis` (or all of `a` if axis is None)."""
    a = np.asarray(a, dtype=float)
    amax = np.max(a, axis=axis, keepdims=True)
    amax = np.where(np.isfinite(amax), amax, 0.0)
    s = np.sum(np.exp(a - amax), axis=axis, keepdims=True)
    out = np.log(s) + amax
    if axis is None:
        return out.reshape(())[()]
    return np.squeeze(out, axis=axis)

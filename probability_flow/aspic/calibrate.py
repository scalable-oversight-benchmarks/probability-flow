"""JAX calibration of a built argument (optional — needs the `[jax]` extra).

The generator's structure choices (depth, branching, edge kinds) are discrete and
non-differentiable, so the core stays plain numpy. But for a *fixed* structure the
continuous parameters — node priors and edge likelihood ratios — are smooth, and a
generated graph is a polytree, so its root posterior is the topo-ordered forward
pass of the same message math. This module expresses that forward pass in JAX, so:

- `sensitivities(arg)` returns `d p_root / d parameter` for every prior and LR (via
  `jax.grad`) — a per-parameter importance signal; and
- `calibrate_posterior(arg, target)` solves the root's prior and edge LRs for a
  target posterior by projected gradient descent and writes them back. This is the
  multi-parameter upgrade of the dependency-free bisection in `generate` (which
  tunes the root prior alone); it keeps every other subtree's marginals fixed.

Defined for the CPD shapes the ASPIC compiler emits on a polytree
(`IndependentEvidence`, the strict noisy-OR, the undercut AND-NOT splice). A
non-polytree (shared / non-disjoint structure) is out of scope — the forward
marginal pass is only exact on a tree.

The forward pass yields the UNCONDITIONED root marginal: nothing is observed.
An argument whose root has effects (see `aspic.compile`) is carried along
unchanged — the effects and their co-causes sit downstream of the root and
cannot move its marginal — and only the root's own prior and incoming lrs are
tuned. Conditioning on an observed effect would need full belief propagation
in place of the topological sweep; not implemented (no protocol asks for it).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .handle import Argument


def _require_jax():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "calibrate needs JAX; install the optional extra: "
            "pip install 'probability-flow[jax]'"
        ) from exc
    return jax, jnp


def _logit(p: float) -> float:
    p = min(1 - 1e-6, max(1e-6, p))
    return math.log(p / (1 - p))


def _is_and_not_splice(cpd) -> bool:
    from ..core import TabularCPD

    if not isinstance(cpd, TabularCPD) or len(cpd.inputs) != 2:
        return False
    import numpy as np

    p1 = np.exp(cpd.log_table[..., 1])
    return np.allclose(p1, np.array([[0.0, 0.0], [1.0, 0.0]]))


def _combos(k: int):
    import numpy as np

    return np.array([[(c >> i) & 1 for i in range(k)] for c in range(2**k)], dtype=float)


def _forward(arg: "Argument"):
    """Build the polytree forward pass. Returns `(p_root, theta0, meta)` where
    `p_root(theta)` is a JAX function of the flat parameter vector, `theta0` are the
    current values (logit priors, log LRs), and `meta` labels each entry."""
    jax, jnp = _require_jax()
    from ..core import IndependentEvidenceCPD, NoisyOrCPD
    from ..core.cpd.noisy_and import NoisyAndCPD

    bn = arg.bn
    nodes = list(bn.nodes)                         # topological (inputs before node)
    cpd_of = {n: bn.compiled_cpd(n).cpd for n in nodes}
    ins_of = {n: tuple(bn.compiled_cpd(n).inputs) for n in nodes}

    prior_idx, lr_idx, theta0, meta = {}, {}, [], []
    for n in nodes:
        cpd = cpd_of[n]
        if isinstance(cpd, IndependentEvidenceCPD):
            prior_idx[n] = len(theta0)
            theta0.append(_logit(n.prior))
            meta.append(("prior", n.name))
            for inp, lr in zip(cpd.inputs, cpd.lrs):
                lr_idx[(n, inp)] = len(theta0)
                theta0.append(math.log(lr))
                meta.append(("lr", (inp.name, n.name)))
    combos = {n: jnp.asarray(_combos(len(ins_of[n]))) for n in nodes
              if isinstance(cpd_of[n], IndependentEvidenceCPD) and ins_of[n]}

    def p_root(theta):
        m = {}
        for n in nodes:
            cpd, ins = cpd_of[n], ins_of[n]
            if isinstance(cpd, IndependentEvidenceCPD):
                b = theta[prior_idx[n]]
                if not ins:
                    m[n] = jax.nn.sigmoid(b)
                else:
                    w = jnp.stack([theta[lr_idx[(n, i)]] for i in ins])
                    pin = jnp.stack([m[i] for i in ins])
                    C = combos[n]
                    wts = jnp.prod(jnp.where(C == 1, pin, 1 - pin), axis=1)
                    m[n] = jnp.sum(jax.nn.sigmoid(b + C @ w) * wts)
            elif isinstance(cpd, NoisyOrCPD):
                a = jnp.asarray(cpd.activations)
                pin = jnp.stack([m[i] for i in ins])
                m[n] = 1 - (1 - cpd.leak) * jnp.prod(1 - a * pin)
            elif isinstance(cpd, NoisyAndCPD):
                # NoisyAnd activations are fixed structural constants (all 1.0 from
                # the ASPIC compiler); they are NOT free parameters in theta.
                a = jnp.asarray(cpd.activations)
                pin = jnp.stack([m[i] for i in ins])
                m[n] = (1 - cpd.leak) * jnp.prod(a * pin)
            elif _is_and_not_splice(cpd):
                e, u = ins
                m[n] = m[e] * (1 - m[u])
            else:
                raise NotImplementedError(
                    f"calibrate does not handle {type(cpd).__name__} on {n.name!r}"
                )
        return m[arg.target]

    return p_root, jnp.asarray(theta0), meta


def sensitivities(arg: "Argument") -> dict:
    """`d p_root / d parameter` at the current values, for every prior and LR.

    Keys are `("prior", node_name)` and `("lr", (source_name, target_name))`; values
    are gradients in the natural unconstrained space (logit prior, log LR). A large
    magnitude marks a parameter the verdict is sensitive to — a manipulability /
    importance signal."""
    jax, _ = _require_jax()
    p_root, theta0, meta = _forward(arg)
    grad = jax.grad(p_root)(theta0)
    return {key: float(g) for key, g in zip(meta, grad)}


def calibrate_posterior(arg: "Argument", target: float, *,
                        steps: int = 500, step_size: float = 0.3) -> float:
    """Solve the root's prior and edge LRs so its posterior hits `target`, by
    projected gradient descent (priors kept in `[0.02, 0.98]`, LRs kept to their
    original sign with `|log lr| <= log 50`), then write the result back onto the
    argument. Every other subtree's marginals are held fixed. Returns the achieved
    posterior. Use the bisection in `generate` for the dependency-free single-knob
    version."""
    jax, jnp = _require_jax()
    from ..core import IndependentEvidenceCPD, LoopySolver

    bn = arg.bn
    root = arg.target
    cpd = bn.compiled_cpd(root).cpd
    if not isinstance(cpd, IndependentEvidenceCPD):
        raise NotImplementedError("calibrate_posterior targets a defeasible root")
    ins = list(cpd.inputs)
    solver = LoopySolver(bn)
    pin = jnp.asarray([solver.prob(i, 1) for i in ins])         # fixed input marginals
    k = len(ins)
    C = jnp.asarray(_combos(k)) if k else None
    w0 = jnp.asarray([math.log(lr) for lr in cpd.lrs])
    signs = jnp.sign(w0)
    lo_b, hi_b = _logit(0.02), _logit(0.98)
    lo_w, hi_w = math.log(1.01), math.log(50.0)

    def predict(theta):
        b, w = theta[0], theta[1:]
        if k == 0:
            return jax.nn.sigmoid(b)
        wts = jnp.prod(jnp.where(C == 1, pin, 1 - pin), axis=1)
        return jnp.sum(jax.nn.sigmoid(b + C @ w) * wts)

    grad = jax.grad(lambda th: (predict(th) - target) ** 2)
    theta = jnp.concatenate([jnp.asarray([_logit(root.prior)]), w0])
    for _ in range(steps):
        theta = theta - step_size * grad(theta)
        b = jnp.clip(theta[0], lo_b, hi_b)
        w = signs * jnp.clip(jnp.abs(theta[1:]), lo_w, hi_w)
        theta = jnp.concatenate([jnp.asarray([b]), w])

    root.prior = float(jax.nn.sigmoid(theta[0]))
    new_lrs = [float(math.exp(x)) for x in theta[1:]]
    for j, (src, _lr, kind) in enumerate(root._edges):           # aligned with cpd.inputs
        root._edges[j] = (src, new_lrs[j], kind)
    return float(predict(theta))

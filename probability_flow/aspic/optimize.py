"""Value optimizer: hit a target root posterior over per-parameter plausible boxes.

Given a compiled ASPIC argument, per-parameter boxes [lo, hi] (in log-odds space:
logit priors and log LRs), and a target root posterior, solves:

    minimize   Σ_i (θ_i - anchor_i)²        (log-odds deviation from the anchor)
    subject to p_root(θ) = target_posterior  (within tolerance)
               θ_i ∈ [lo_i, hi_i]            for all i

The anchor is the argument's CURRENT parameter values by default, so the solve
moves each parameter as little as the target allows and whatever spread the
values arrived with survives. Anchoring on the box center instead
(``anchor="center"``) makes the box do double duty as both the feasible range
and the objective's rest point, which drags every parameter the target does not
need onto that center — priors onto 0.5 and LRs onto sqrt(lo*hi) — regardless of
what they came in as.

Method: SLSQP (``scipy.optimize.minimize(method="SLSQP")``) with ``jax.grad`` for
objective + constraint gradients; box as SLSQP ``bounds``; posterior target as an
equality constraint. JAX is required (install the ``[jax]`` extra).

Scope (V1):
- Tunes ALL real _Claim parameters (priors + LRs for every IndependentEvidenceCPD
  node that is an authoring-layer _Claim).
- Compiler helper nodes — ``{name}/defeasible``, ``{name} (spliced)``, NoisyOr
  gates — are excluded from the free θ (they are structural constants); their
  parameters are frozen at current values.
- NoisyAndCPD passthrough (a conjunctive conclusion IS the noisy-AND): its
  activations and leak are fixed structural constants; the forward pass treats
  the node's output as a differentiable function of its inputs.
- Feasibility check: because p_root is monotone in each parameter (linear-fractional
  theorem), the achievable posterior interval is read off the two corners where every
  parameter is pushed to its posterior-raising / posterior-lowering end, the direction
  taken from the sign of dp_root/dθ_i. A target outside this interval is reported as
  infeasible before running SLSQP.
- Strict-edge prior ordering is PRESERVED (``strict_order=True``): for every
  strict edge ``src -> tgt`` the solve carries the inequality
  ``logit(prior_tgt) - logit(prior_src) >= 0``, i.e. rule 1 of
  ``assign_strict_edges`` (what is strictly implied is no less credible than what
  implies it), so a tuned graph still passes the check it was generated under.
  A strict target's own prior sits on its divorced ``/defeasible`` helper and is
  frozen, so the inequality then bounds the SOURCE from above; an axiom source
  (prior 1) has no finite logit and its edge is skipped. Without it the solve
  moved sources above their strict targets on ~1 in 6 strict edges.
- Manipulability constraint: deferred to V2 (a post-hoc check is available via
  ``Argument.posterior_range``).
- ``p_root`` is the UNCONDITIONED root marginal from a topological forward
  sweep. Effects of the root (claims it feeds, see ``aspic.compile``) and their
  co-causes are part of the argument and get tuned like any other claim, but
  they cannot move the root's marginal; conditioning on an observed effect
  would need full belief propagation and is not implemented.
"""
from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .handle import Argument

# Default box limits (in the unconstrained θ space)
_DEFAULT_PRIOR_LO = math.log(0.02 / 0.98)   # logit(0.02)
_DEFAULT_PRIOR_HI = math.log(0.98 / 0.02)   # logit(0.98)
_DEFAULT_LR_HI_LOG = math.log(50.0)          # log(50)   — for support LRs
_DEFAULT_LR_LO_LOG = math.log(1.0 / 50.0)   # log(1/50) — for rebut/undermine LRs
# Minimum absolute log-LR so sign is never crossed
_MIN_ABS_LOG_LR = math.log(1.01)


def _require_jax():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError(
            "optimize needs JAX; install the optional extra: "
            "pip install 'probability-flow[jax]'"
        ) from exc
    return jax, jnp


def _require_scipy():
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise ImportError(
            "optimize needs scipy; install it: pip install scipy"
        ) from exc
    return minimize


# ---------------------------------------------------------------------------
# Forward pass (extended to handle NoisyAndCPD)
# ---------------------------------------------------------------------------

def _forward_extended(arg: "Argument"):
    """Extended forward pass over all nodes. Returns ``(p_root_jax, theta0_np, meta,
    is_free)`` where:

    - ``p_root_jax(theta_jax)`` is a JAX-differentiable function of the *full* flat
      parameter vector (logit priors + log LRs for all IndependentEvidenceCPD nodes).
    - ``theta0_np`` is the current values as a plain numpy float64 array.
    - ``meta`` labels each entry: ``("prior", node_name)`` or
      ``("lr", (src_name, tgt_name))``.
    - ``is_free[i]`` is True if entry i belongs to a real authoring-layer _Claim
      (vs. a compiler helper node); only free entries are tuned by the optimizer.

    NoisyAndCPD nodes (conjunctive conclusions, from support_all) are handled as
    structural pass-throughs: their activations and leak are fixed at compile
    time and do not appear in theta.
    """
    import numpy as np

    jax, jnp = _require_jax()
    from ..core import IndependentEvidenceCPD, NoisyOrCPD
    from ..core.cpd.noisy_and import NoisyAndCPD
    from .argument import _Claim
    from .calibrate import _combos, _is_and_not_splice, _logit

    bn = arg.bn
    nodes = list(bn.nodes)
    cpd_of = {n: bn.compiled_cpd(n).cpd for n in nodes}
    ins_of = {n: tuple(bn.compiled_cpd(n).inputs) for n in nodes}

    prior_idx: dict = {}
    lr_idx: dict = {}
    theta0_list: list[float] = []
    meta: list[tuple] = []
    is_free: list[bool] = []

    for n in nodes:
        cpd = cpd_of[n]
        if isinstance(cpd, IndependentEvidenceCPD):
            node_is_real = isinstance(n, _Claim)
            prior_idx[n] = len(theta0_list)
            theta0_list.append(_logit(n.prior))
            meta.append(("prior", n.name))
            is_free.append(node_is_real)
            for inp, lr in zip(cpd.inputs, cpd.lrs):
                lr_idx[(n, inp)] = len(theta0_list)
                theta0_list.append(math.log(lr))
                meta.append(("lr", (inp.name, n.name)))
                is_free.append(node_is_real)

    # Pre-compute combo matrices as JAX arrays
    combos_jnp = {}
    for n in nodes:
        if isinstance(cpd_of[n], IndependentEvidenceCPD) and ins_of[n]:
            combos_jnp[n] = jnp.asarray(_combos(len(ins_of[n])))

    def p_root_jax(theta):
        """JAX-differentiable root posterior over the full theta vector."""
        m: dict = {}
        for n in nodes:
            cpd, ins = cpd_of[n], ins_of[n]
            if isinstance(cpd, IndependentEvidenceCPD):
                b = theta[prior_idx[n]]
                if not ins:
                    m[n] = jax.nn.sigmoid(b)
                else:
                    w = jnp.stack([theta[lr_idx[(n, i)]] for i in ins])
                    pin = jnp.stack([m[i] for i in ins])
                    C = combos_jnp[n]
                    wts = jnp.prod(jnp.where(C == 1, pin, 1 - pin), axis=1)
                    m[n] = jnp.sum(jax.nn.sigmoid(b + C @ w) * wts)
            elif isinstance(cpd, NoisyAndCPD):
                # Fixed structural constants: activations are all 1.0 from compiler.
                a = jnp.asarray(cpd.activations)
                pin = jnp.stack([m[i] for i in ins])
                m[n] = (1.0 - cpd.leak) * jnp.prod(a * pin)
            elif isinstance(cpd, NoisyOrCPD):
                a = jnp.asarray(cpd.activations)
                pin = jnp.stack([m[i] for i in ins])
                m[n] = 1.0 - (1.0 - cpd.leak) * jnp.prod(1.0 - a * pin)
            elif _is_and_not_splice(cpd):
                e, u = ins
                m[n] = m[e] * (1.0 - m[u])
            else:
                raise NotImplementedError(
                    f"optimize does not handle {type(cpd).__name__} on {n.name!r}"
                )
        return m[arg.target]

    theta0_np = np.array(theta0_list, dtype=np.float64)
    return p_root_jax, theta0_np, meta, is_free


# ---------------------------------------------------------------------------
# Box construction
# ---------------------------------------------------------------------------

def _build_boxes(
    meta: list[tuple],
    theta0_np,
    is_free: list[bool],
    param_limits: "dict | None",
):
    """Build lo/hi arrays (full theta length) in unconstrained θ space.

    param_limits keys:
        ``("prior", node_name)`` -> ``(lo_p, hi_p)`` as raw probabilities in (0, 1)
        ``("lr", (src_name, tgt_name))`` -> ``(lo_lr, hi_lr)`` as raw LR values > 0

    For entries not in param_limits a default box is used.
    """
    import numpy as np

    n = len(meta)
    lo = np.empty(n, dtype=np.float64)
    hi = np.empty(n, dtype=np.float64)

    pb = param_limits or {}

    for i, key in enumerate(meta):
        kind = key[0]
        user = pb.get(key)
        if kind == "prior":
            if user is not None:
                p_lo, p_hi = sorted(user)
                p_lo = max(1e-6, min(p_lo, 1 - 1e-6))
                p_hi = max(1e-6, min(p_hi, 1 - 1e-6))
                lo[i] = math.log(p_lo / (1.0 - p_lo))
                hi[i] = math.log(p_hi / (1.0 - p_hi))
            else:
                lo[i] = _DEFAULT_PRIOR_LO
                hi[i] = _DEFAULT_PRIOR_HI
        else:  # "lr"
            if user is not None:
                lr_lo, lr_hi = sorted(user)
                lr_lo = max(1e-9, lr_lo)
                lr_hi = max(1e-9, lr_hi)
                lo[i] = math.log(lr_lo)
                hi[i] = math.log(lr_hi)
            else:
                # Preserve sign direction from current theta
                cur = float(theta0_np[i])
                if cur >= 0:  # support: lr >= 1
                    lo[i] = _MIN_ABS_LOG_LR
                    hi[i] = _DEFAULT_LR_HI_LOG
                else:  # rebut/undermine: lr < 1
                    lo[i] = _DEFAULT_LR_LO_LOG
                    hi[i] = -_MIN_ABS_LOG_LR

    return lo, hi


# ---------------------------------------------------------------------------
# Strict-edge prior ordering (rule 1 of assign_strict_edges, kept under tuning)
# ---------------------------------------------------------------------------

def _strict_order_constraints(arg, meta, theta0_np, is_free, free_indices):
    """One SLSQP inequality per strict edge ``src -> tgt``:
    ``logit(prior_tgt) - logit(prior_src) >= 0`` over the FREE sub-vector, a
    frozen endpoint entering as a constant. A strict target's prior parameter
    lives on its divorced ``{name}/defeasible`` helper (frozen — helper nodes
    are never tuned), so the inequality usually bounds the source from above;
    a strict source that is itself a strict target contributes its own helper's
    prior. Edges whose two ends are both frozen, or whose source is an axiom
    (prior 1, no finite logit), yield no constraint. Returns a list of scipy
    constraint dicts (linear: exact jacobians)."""
    import numpy as np

    from .argument import _Claim
    from .compile import _reachable

    idx = {key: i for i, key in enumerate(meta) if key[0] == "prior"}
    pos = {i: k for k, i in enumerate(free_indices)}

    def prior_index(c):
        i = idx.get(("prior", c.name))
        return i if i is not None else idx.get(("prior", f"{c.name}/defeasible"))

    cons = []
    for c in _reachable(arg.target):
        if not isinstance(c, _Claim):
            continue
        for src in c._strict:
            i_t, i_s = prior_index(c), prior_index(src)
            if i_t is None or i_s is None:
                continue
            a = np.zeros(len(free_indices), dtype=np.float64)
            b = 0.0
            if is_free[i_t]:
                a[pos[i_t]] += 1.0
            else:
                b += float(theta0_np[i_t])
            if is_free[i_s]:
                a[pos[i_s]] -= 1.0
            else:
                b -= float(theta0_np[i_s])
            if not np.any(a) or not math.isfinite(b):
                continue
            cons.append({"type": "ineq",
                         "fun": (lambda x, a=a, b=b: float(a @ x + b)),
                         "jac": (lambda x, a=a: a)})
    return cons


def _snap_strict_ties(arg, eps: float = 1e-9) -> None:
    """A source held exactly at its strict target's prior by the ordering
    constraint comes back from the logit/sigmoid round trip a few ulps above
    it; snap such ties onto the target's prior so `prior(target) >=
    prior(source)` holds exactly, as `assign_strict_edges` checks it."""
    from .argument import _Claim
    from .compile import _reachable

    for c in _reachable(arg.target):
        if not isinstance(c, _Claim):
            continue
        for src in c._strict:
            if 0.0 < src.prior - c.prior <= eps:
                src.prior = c.prior


# ---------------------------------------------------------------------------
# Feasibility check (O(n_free) monotone corner sweep)
# ---------------------------------------------------------------------------

def _check_feasibility(p_root_jax, theta0_np, lo_full, hi_full, is_free, target):
    """Check whether ``target`` is achievable over the parameter boxes.

    Because p_root is monotone in each parameter (linear-fractional theorem), the
    extremes sit at the corner where every parameter is pushed to its
    posterior-raising end and the corner where every one is pushed to its
    posterior-lowering end. Which end that is comes from the sign of
    dp_root/dθ_i, and monotonicity makes that sign global, so one gradient
    evaluation at the current θ fixes both corners.

    The direction genuinely varies across parameters: raising a support edge's
    LR raises the root posterior, but raising the LR of a support edge nested
    inside an *attacking* branch strengthens the attack and lowers it. Taking
    all-lo and all-hi as the extremes — as this check used to — is therefore
    only correct when every parameter happens to push the same way, and it
    under-reports the interval on any graph with an attack branch.

    Every θ evaluated here is a realizable parameter setting, so the reported
    interval is always achievable; the per-axis sweep is kept as a cheap
    widening pass in case a near-zero gradient makes a sign ambiguous.

    Returns ``(p_min, p_max, is_feasible)``.
    """
    import numpy as np

    jax, jnp = _require_jax()

    free_indices = [i for i, f in enumerate(is_free) if f]

    # Per-parameter monotonicity direction, from one gradient at the current θ.
    grad = np.array(
        jax.grad(p_root_jax)(jnp.asarray(theta0_np, dtype=jnp.float32)),
        dtype=np.float64,
    )

    theta_up = theta0_np.copy()      # every parameter at its p-raising end
    theta_down = theta0_np.copy()    # every parameter at its p-lowering end
    for i in free_indices:
        hi_end, lo_end = ((hi_full[i], lo_full[i]) if grad[i] >= 0
                          else (lo_full[i], hi_full[i]))
        theta_up[i] = hi_end
        theta_down[i] = lo_end

    p_up = float(p_root_jax(theta_up))
    p_down = float(p_root_jax(theta_down))

    p_min = min(p_down, p_up)
    p_max = max(p_down, p_up)

    # Per-parameter extreme sweep from current theta0
    theta_test = theta0_np.copy()
    for i in free_indices:
        orig = theta_test[i]
        theta_test[i] = lo_full[i]
        v = float(p_root_jax(theta_test))
        p_min = min(p_min, v)
        p_max = max(p_max, v)
        theta_test[i] = hi_full[i]
        v = float(p_root_jax(theta_test))
        p_min = min(p_min, v)
        p_max = max(p_max, v)
        theta_test[i] = orig

    is_feasible = p_min - 1e-6 <= target <= p_max + 1e-6
    return p_min, p_max, is_feasible


# ---------------------------------------------------------------------------
# Write-back
# ---------------------------------------------------------------------------

def _write_back(arg: "Argument", meta: list[tuple], theta_full_np, is_free: list[bool]):
    """Mutate all real _Claim objects with the optimized θ values.

    Only free parameters (is_free[i] == True) are written back — helper nodes are
    untouched. Mirrors calibrate_posterior's write-back but for all real _Claim nodes.
    """
    from .argument import _Claim
    from .compile import _reachable

    claims_by_name: dict[str, "_Claim"] = {}
    for c in _reachable(arg.target):
        if isinstance(c, _Claim):
            claims_by_name[c.name] = c

    for i, (key, free) in enumerate(zip(meta, is_free)):
        if not free:
            continue
        val = float(theta_full_np[i])
        kind = key[0]
        if kind == "prior":
            node_name = key[1]
            c = claims_by_name.get(node_name)
            if c is not None:
                c.prior = 1.0 / (1.0 + math.exp(-val))   # sigmoid
        else:  # "lr"
            src_name, tgt_name = key[1]
            c = claims_by_name.get(tgt_name)
            if c is None:
                continue
            lr_val = math.exp(val)
            for j, (src, _lr, kind_e) in enumerate(c._edges):
                if src.name == src_name:
                    c._edges[j] = (src, lr_val, kind_e)
                    break


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

class InfeasibleTargetError(ValueError):
    """Raised when the target posterior is outside the achievable interval."""


class OptimizeError(RuntimeError):
    """Raised when the solver cannot hit the target within tolerance."""


def achievable_interval(
    arg: "Argument",
    *,
    param_limits: "dict[tuple, tuple[float, float]] | None" = None,
) -> "tuple[float, float]":
    """Return ``(p_min, p_max)``: the interval of root posteriors achievable over
    the parameter limits, without running the optimizer.

    Because the posterior is monotone in each parameter (linear-fractional
    theorem), the interval is read off the two corners where every parameter is
    pushed to its posterior-raising / posterior-lowering end. Use it to check
    feasibility or to pick a reachable target before calling ``optimize``.

    The interval depends on the argument's current values only through the
    boxes, which take their sign convention from them; it is a property of the
    limits, not of where the parameters happen to sit inside them.
    """
    p_root_jax, theta0_np, meta, is_free = _forward_extended(arg)
    if not any(is_free):
        raise ValueError("No free parameters: argument has no real _Claim nodes.")
    lo_full, hi_full = _build_boxes(meta, theta0_np, is_free, param_limits)
    p_min, p_max, _ = _check_feasibility(
        p_root_jax, theta0_np, lo_full, hi_full, is_free, target=0.5
    )
    return p_min, p_max


def optimize(
    arg: "Argument",
    *,
    target_posterior: float,
    posterior_tol: float = 0.01,
    param_limits: "dict[tuple, tuple[float, float]] | None" = None,
    anchor: str = "current",
    strict_order: bool = True,
) -> "Argument":
    """Find parameter values that hit a target root posterior and return a NEW
    optimized argument. Minimizes log-odds deviation from an anchor point (the
    "distribute the fudge" objective in log-odds space).

    Parameters
    ----------
    arg : Argument
        A compiled ASPIC argument (output of ``target.assemble()``). Left untouched.
    target_posterior : float
        Desired root posterior in (0, 1).
    posterior_tol : float
        Acceptable absolute deviation from target_posterior (default 0.01).
    param_limits : dict or None
        Per-parameter plausible limits.  Keys are ``("prior", node_name)`` or
        ``("lr", (src_name, tgt_name))``.  Values are ``(lo, hi)`` where:

        - for "prior": raw probabilities in (0, 1), e.g. ``(0.2, 0.8)``
        - for "lr": raw LR values > 0, e.g. ``(1.5, 10.0)``

        Parameters not in this dict get a wide default limit.
    anchor : {"current", "center"}
        Where the objective pulls each parameter when the target does not
        constrain it.

        - ``"current"`` (default): the parameter's incoming value, so the solve
          is the smallest edit to the argument that hits the target and the
          spread of the incoming values is preserved.
        - ``"center"``: the midpoint of the parameter's box. Every parameter the
          target does not need lands on that midpoint irrespective of its
          incoming value — priors on 0.5, LRs on sqrt(lo*hi) — which collapses a
          batch of tuned arguments onto a handful of distinct numbers. Kept for
          callers that want values pushed toward the middle of their plausible
          range rather than kept where they were.
    strict_order : bool
        Keep ``prior(target) >= prior(source)`` along every strict edge (rule 1
        of ``assign_strict_edges``) while tuning, as linear inequalities in the
        solve. The feasibility pre-check ignores them (it is a box outer
        bound), so a target inside the achievable interval can still fail with
        ``OptimizeError`` when the ordering pins the parameters it needs.

    Returns
    -------
    Argument
        A NEW optimized argument (a deep copy of ``arg`` with the tuned priors/LRs).
        The input ``arg`` is left untouched.

    Raises
    ------
    InfeasibleTargetError
        If ``target_posterior`` is outside the achievable interval (see
        ``achievable_interval``).
    OptimizeError
        If the solver cannot hit the target within ``posterior_tol``.
    """
    import numpy as np

    jax, jnp = _require_jax()
    scipy_minimize = _require_scipy()

    if not 0.0 < target_posterior < 1.0:
        raise ValueError(f"target_posterior must be in (0, 1), got {target_posterior}")

    # 1. Build the extended forward function over all theta entries
    p_root_jax, theta0_np, meta, is_free = _forward_extended(arg)

    free_indices = [i for i, f in enumerate(is_free) if f]
    if not free_indices:
        raise ValueError(
            "No free parameters found. The argument has no real _Claim nodes with "
            "IndependentEvidenceCPD — cannot optimize."
        )

    # 2. Build boxes in θ space
    lo_full, hi_full = _build_boxes(meta, theta0_np, is_free, param_limits)

    # 3. Feasibility check (O(n_free) monotone corner sweep)
    p_min, p_max, feasible = _check_feasibility(
        p_root_jax, theta0_np, lo_full, hi_full, is_free, target_posterior
    )

    if not feasible:
        raise InfeasibleTargetError(
            f"Target posterior {target_posterior:.4f} is outside the achievable "
            f"interval [{p_min:.4f}, {p_max:.4f}]. "
            "Widen the parameter limits or choose a target within the interval."
        )

    # 4. Extract free sub-vector, its boxes, and the objective's anchor
    lo_free = lo_full[free_indices]
    hi_free = hi_full[free_indices]
    theta_free0 = np.clip(theta0_np[free_indices], lo_free, hi_free)
    if anchor == "current":
        anchor_free = theta_free0
    elif anchor == "center":
        anchor_free = (lo_free + hi_free) / 2.0
    else:
        raise ValueError(
            f"anchor must be 'current' or 'center', got {anchor!r}"
        )
    bounds = list(zip(lo_free.tolist(), hi_free.tolist()))

    # 5. JIT the forward pass and its gradient over the FREE sub-vector.
    #    We embed the frozen values as constants and build a function
    #    x_free (numpy float64) -> p_root (float).  scipy passes float64 arrays.
    theta_frozen = theta0_np.copy()   # holds frozen values; we copy x_free into it

    def _p_root_of_free(x_free_np: np.ndarray) -> float:
        """Evaluate p_root from the free sub-vector (numpy in, float out)."""
        theta_full = theta_frozen.copy()
        theta_full[free_indices] = x_free_np
        return float(p_root_jax(jnp.asarray(theta_full, dtype=jnp.float32)))

    def _grad_p_root_of_free(x_free_np: np.ndarray) -> np.ndarray:
        """d p_root / d x_free via jax.grad of p_root wrt full theta, sliced."""
        theta_full = theta_frozen.copy()
        theta_full[free_indices] = x_free_np
        theta_jnp = jnp.asarray(theta_full, dtype=jnp.float32)
        grad_full = np.array(jax.grad(p_root_jax)(theta_jnp), dtype=np.float64)
        return grad_full[free_indices]

    # JIT both for speed
    _p_root_jit = jax.jit(p_root_jax)

    def _p_root_of_free_fast(x_free_np: np.ndarray) -> float:
        theta_full = theta_frozen.copy()
        theta_full[free_indices] = x_free_np
        return float(_p_root_jit(jnp.asarray(theta_full, dtype=jnp.float32)))

    _grad_jit = jax.jit(jax.grad(p_root_jax))

    def _grad_of_free_fast(x_free_np: np.ndarray) -> np.ndarray:
        theta_full = theta_frozen.copy()
        theta_full[free_indices] = x_free_np
        grad_full = np.array(_grad_jit(jnp.asarray(theta_full, dtype=jnp.float32)),
                              dtype=np.float64)
        return grad_full[free_indices]

    # Warm-up the JIT (avoids cold-start overhead inside scipy)
    _ = _p_root_of_free_fast(theta_free0)
    _ = _grad_of_free_fast(theta_free0)

    # 6. Objective: sum of squared deviations from the anchor (in θ space)
    def objective(x_free: np.ndarray):
        diff = x_free - anchor_free
        return float(np.sum(diff ** 2)), (2.0 * diff)

    # 7. Posterior constraint: p_root(x_free) - target = 0
    def con_val(x_free: np.ndarray):
        return _p_root_of_free_fast(x_free) - target_posterior

    def con_jac(x_free: np.ndarray):
        return _grad_of_free_fast(x_free)

    constraints = [{"type": "eq", "fun": con_val, "jac": con_jac}]
    if strict_order:
        constraints += _strict_order_constraints(arg, meta, theta0_np, is_free,
                                                 free_indices)

    # 8. Run SLSQP from the clipped current theta. Under the default anchor this
    #    start IS the objective's minimum, so the solve only ever walks as far
    #    from the incoming values as the target constraint drags it.
    result = scipy_minimize(
        fun=objective,
        x0=theta_free0,
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 1000, "disp": False},
    )

    # 9. Evaluate achieved posterior at the (clipped) solution
    x_sol = np.clip(result.x, lo_free, hi_free)
    achieved = _p_root_of_free_fast(x_sol)
    if abs(achieved - target_posterior) > posterior_tol:
        raise OptimizeError(
            f"Could not hit target {target_posterior:.4f}: best achieved "
            f"{achieved:.4f} (|diff| = {abs(achieved - target_posterior):.4f} > "
            f"tol {posterior_tol}). SLSQP: {result.message}"
        )

    # 10. Reconstruct the full theta at the solution
    theta_sol_full = theta_frozen.copy()
    theta_sol_full[free_indices] = x_sol

    # 11. Build a NEW optimized argument; the input `arg` is left untouched.
    new_target = copy.deepcopy(arg.target)
    new_arg = new_target.assemble()
    _write_back(new_arg, meta, theta_sol_full, is_free)
    if strict_order:
        _snap_strict_ties(new_arg)
    new_arg._bn = None
    new_arg._solver = None
    _ = new_arg.bn   # recompile with the optimized numbers
    return new_arg

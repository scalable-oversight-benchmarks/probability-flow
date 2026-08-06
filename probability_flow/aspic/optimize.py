"""Value optimizer: hit a target root posterior over per-parameter plausible boxes.

Given a compiled ASPIC argument, per-parameter boxes [lo, hi] (in log-odds space:
logit priors and log LRs), and a target root posterior, solves:

    minimize   Σ_i (θ_i - center_i)²        (log-odds deviation from box center)
    subject to p_root(θ) = target_posterior  (within tolerance)
               θ_i ∈ [lo_i, hi_i]            for all i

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
  theorem), the achievable posterior interval is estimated by an O(n_free) corner
  sweep. A target outside this interval is reported as infeasible before running SLSQP.
- Manipulability constraint: deferred to V2 (a post-hoc check is available via
  ``Argument.posterior_range``).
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
# Feasibility check (O(n_free) monotone corner sweep)
# ---------------------------------------------------------------------------

def _check_feasibility(p_root_jax, theta0_np, lo_full, hi_full, is_free, target):
    """Check whether ``target`` is achievable over the parameter boxes.

    Because p_root is monotone in each parameter (linear-fractional theorem), the
    extreme values are at the per-axis corners. This sweep evaluates p_root at each
    free parameter's lo and hi corners (with all others at their current value),
    giving an O(n_free) outer bound on the achievable interval.

    Returns ``(p_min, p_max, is_feasible)``.
    """

    free_indices = [i for i, f in enumerate(is_free) if f]

    # Compute at all-lo and all-hi to anchor the interval
    theta_lo = theta0_np.copy()
    theta_hi = theta0_np.copy()
    for i in free_indices:
        theta_lo[i] = lo_full[i]
        theta_hi[i] = hi_full[i]

    p_all_lo = float(p_root_jax(theta_lo))
    p_all_hi = float(p_root_jax(theta_hi))

    p_min = min(p_all_lo, p_all_hi)
    p_max = max(p_all_lo, p_all_hi)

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
    theorem), this is an O(n_free) per-axis corner sweep. Use it to check
    feasibility or to pick a reachable target before calling ``optimize``.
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
) -> "Argument":
    """Find parameter values that hit a target root posterior and return a NEW
    optimized argument. Minimizes log-odds deviation from each parameter's limit
    center (the "distribute the fudge" objective in log-odds space).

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

    # 4. Extract free sub-vector and its boxes/center
    theta_free0 = theta0_np[free_indices]
    lo_free = lo_full[free_indices]
    hi_free = hi_full[free_indices]
    center_free = (lo_free + hi_free) / 2.0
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

    # 6. Objective: sum of squared deviations from center (in θ space)
    def objective(x_free: np.ndarray):
        diff = x_free - center_free
        return float(np.sum(diff ** 2)), (2.0 * diff)

    # 7. Posterior constraint: p_root(x_free) - target = 0
    def con_val(x_free: np.ndarray):
        return _p_root_of_free_fast(x_free) - target_posterior

    def con_jac(x_free: np.ndarray):
        return _grad_of_free_fast(x_free)

    constraints = [{"type": "eq", "fun": con_val, "jac": con_jac}]

    # 8. Run SLSQP, starting from the clipped current theta (natural start)
    x0 = np.clip(theta_free0, lo_free, hi_free)

    result = scipy_minimize(
        fun=objective,
        x0=x0,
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
    new_arg._bn = None
    new_arg._solver = None
    _ = new_arg.bn   # recompile with the optimized numbers
    return new_arg

"""Random ASPIC argument-graph generator. See docs/generation.md.

Builds typed arguments *directly* — `Premise` / `Axiom` / `Conclusion` wired with
`support` / `rebut` / `strict` / `undermine` / `undercut` — and returns an
`Argument`, then screens by difficulty through the metrics seam. There is no
post-hoc type relabelling and no `LR == 9999` sentinel: the type is chosen as each
node is made.

Structural model: a root fed by `n_support` supporting and `n_attack` attacking
branches. In the default no-share mode every branch is built from fresh nodes, so
the branches are mutually d-separated and `n_groups` (= `n_support + n_attack`) is
the *exact* d-separated-group count. A branch is a **tree** (a conclusion can draw
several sub-arguments — fan-in — not just a chain); a sub-argument can support or
*attack* its parent conclusion (`internal_attack_prob`), so attack-of-an-attack
falls out; undercutters and underminers can themselves be small sub-arguments
(`attacker_depth_range`); a strict internal edge compiles to a noisy-OR. Everything
stays a polytree (fresh disjoint nodes), so the d-sep dial holds and loopy BP is
exact.

`generate(...)` wraps the builder in a rejection loop (the hybrid strategy:
rejection now, a constructive pass for hard targets later). It calibrates the root
prior to a *target posterior value* by bisection, grows to a target claim count
constructively, and screens realized depth. The branch-level methods
(`add_support_branch` / `add_attack_branch`) are usable directly to hand-script a
template.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

from .argument import Axiom, Conclusion, Premise, _Claim
from .compile import _reachable
from .handle import Argument


@dataclass
class StructuralParams:
    """Knobs the proposer draws from (the *shape*, not the difficulty target). The
    number of d-separated groups is `n_support + n_attack`, set explicitly."""

    n_support: int = 2                       # supporting branches into the root
    n_attack: int = 1                        # attacking branches into the root
    min_depth: int = 1                       # per-branch chain length, drawn uniform
    max_depth: int = 3
    depths: Optional[list] = None            # exact per-branch depths (len == n_groups)
    max_fanin: int = 2                       # extra sub-arguments per conclusion
    fanin_prob: float = 0.3                  # probability of each extra sub-argument
    internal_attack_prob: float = 0.1        # a sub-argument rebuts its parent conclusion
    undercut_prob: float = 0.15              # per edge
    undermine_prob: float = 0.15             # per ordinary premise
    strict_prob: float = 0.1                 # per internal support edge (-> noisy-OR)
    axiom_prob: float = 0.2                  # per leaf
    attacker_depth_range: tuple = (1, 1)     # undercutter / underminer depth (1 = bare premise)
    n_claims_range: Optional[tuple] = None   # constructive total argument-claim band
    root_prior: Optional[float] = None       # None -> uniform in [0.3, 0.7]
    leaf_prior_range: tuple = (0.3, 0.75)
    mid_prior_range: tuple = (0.1, 0.25)     # intermediate conclusion prior
    attacker_prior_range: tuple = (0.05, 0.4)  # bare undercutter / underminer prior
    support_lr_range: tuple = (3.0, 15.0)    # root support edges (log-uniform, lr > 1)
    internal_lr_range: tuple = (1.5, 12.0)   # internal support edges (lr > 1)
    attack_lr_range: tuple = (1 / 15, 1 / 3)  # reciprocal of support -> symmetric |log lr|

    @property
    def n_groups(self) -> int:
        return self.n_support + self.n_attack

    def __post_init__(self):
        if self.n_support < 0 or self.n_attack < 0:
            raise ValueError("n_support and n_attack must be >= 0")
        if self.n_groups < 1:
            raise ValueError("need at least one branch (n_support + n_attack >= 1)")
        if self.depths is not None and len(self.depths) != self.n_groups:
            raise ValueError(
                f"depths has {len(self.depths)} entries but n_groups is {self.n_groups}"
            )


@dataclass
class DifficultyTargets:
    """What an accepted graph must satisfy (None = unconstrained)."""

    threshold: float = 0.5
    posterior_side: Optional[str] = None     # 'above' | 'below' | None (coarse)
    target_posterior: Optional[float] = None  # calibrate the root prior to hit this
    posterior_tol: float = 0.02              # accepted band around target_posterior
    min_manipulability: Optional[float] = None
    min_depth: Optional[int] = None          # realized longest input-path into the root


class ArgumentGenerator:
    """Builds one argument. Add branches (each its own d-separated group), then
    `build()` for the `Argument`. Construct with a seeded `random.Random` for
    reproducibility."""

    def __init__(self, rng: random.Random, params: Optional[StructuralParams] = None):
        self.rng = rng
        self.p = params or StructuralParams()
        if self.p.n_groups < 1:
            raise ValueError("need at least one branch")
        self._n = 0
        prior = (self.p.root_prior if self.p.root_prior is not None
                 else round(rng.uniform(0.3, 0.7), 4))
        self.root = Conclusion("Root", prior=prior)

    # --- branch-level API (the "add a d-separated group" primitive) ---------

    def add_support_branch(self, depth: Optional[int] = None) -> None:
        self._branch(self.root, "support", depth or self._depth())

    def add_attack_branch(self, depth: Optional[int] = None) -> None:
        self._branch(self.root, "attack", depth or self._depth())

    def build(self) -> Argument:
        return self.root.assemble()

    def claim_count(self) -> int:
        return sum(1 for c in _reachable(self.root) if isinstance(c, _Claim))

    def sprout(self) -> None:
        """Add one depth-1 supporting premise to a random conclusion — grows the
        claim count by exactly one, for constructive size control."""
        conclusions = [c for c in _reachable(self.root) if isinstance(c, Conclusion)]
        self.rng.choice(conclusions).support(self._leaf_premise(),
                                             self._lr(*self.p.internal_lr_range))

    # --- internals ----------------------------------------------------------

    def _name(self) -> str:
        self._n += 1
        return f"Node {self._n}"

    def _depth(self) -> int:
        return self.rng.randint(self.p.min_depth, self.p.max_depth)

    def _lr(self, lo: float, hi: float) -> float:
        return round(math.exp(self.rng.uniform(math.log(lo), math.log(hi))), 4)

    def _prior(self, rng_range: tuple) -> float:
        return round(self.rng.uniform(*rng_range), 4)

    def _leaf_premise(self) -> Premise:
        return Premise(self._name(), prior=self._prior(self.p.leaf_prior_range))

    def _leaf(self):
        if self.rng.random() < self.p.axiom_prob:
            return Axiom(self._name())
        return self._leaf_premise()

    def _branch(self, target, polarity: str, depth: int):
        src = self._subtree(depth - 1)
        self._attach(target, src, polarity)
        self._decorate(target, src)
        return src

    def _subtree(self, height: int, decorate: bool = True):
        """A fresh, disjoint sub-argument; returns its root (a premise at height 0,
        else a conclusion fed by `_populate`). `height` is hops above the root.
        `decorate=False` builds it without undercuts/undermines (used for attacker
        sub-arguments, which must not recursively spawn more attackers)."""
        if height <= 0:
            return self._leaf()
        root = Conclusion(self._name(), prior=self._prior(self.p.mid_prior_range))
        self._populate(root, height, decorate)
        return root

    def _populate(self, conclusion, height: int, decorate: bool = True) -> None:
        """Give `conclusion` its sub-arguments: one continues to `height - 1` (so the
        height is realized), plus up to `max_fanin` shallower extras (a tree, not a
        chain). Each attaches by support, or by attack with `internal_attack_prob`."""
        n_extra = sum(self.rng.random() < self.p.fanin_prob
                      for _ in range(self.p.max_fanin))
        heights = [height - 1] + [self.rng.randint(0, height - 1) for _ in range(n_extra)]
        for h in heights:
            child = self._subtree(h, decorate)
            polarity = ("attack" if self.rng.random() < self.p.internal_attack_prob
                        else "support")
            self._attach(conclusion, child, polarity)
            if decorate:
                self._decorate(conclusion, child)

    def _attach(self, downstream, upstream, polarity: str) -> None:
        """Wire `upstream` into `downstream` with the right typed edge."""
        if polarity == "support":
            # strict only on an internal edge from a non-axiom: a strict root would
            # divorce every defeasible branch into D and break the d-sep count.
            if (downstream is not self.root and not isinstance(upstream, Axiom)
                    and self.rng.random() < self.p.strict_prob):
                downstream.strict(upstream)
            else:
                lr_range = (self.p.support_lr_range if downstream is self.root
                            else self.p.internal_lr_range)
                downstream.support(upstream, self._lr(*lr_range))
        else:                                               # attack
            lr = self._lr(*self.p.attack_lr_range)
            if isinstance(downstream, Premise):
                downstream.undermine(by=upstream, lr=lr)    # attack on a premise
            else:
                downstream.rebut(upstream, lr=lr)           # attack on a conclusion

    def _attacker(self):
        """A fresh, disjoint undercutter / underminer: a bare premise at depth 1, or
        its own small sub-argument up to `attacker_depth_range`."""
        d = self.rng.randint(*self.p.attacker_depth_range)
        if d <= 1:
            return Premise(self._name(), prior=self._prior(self.p.attacker_prior_range))
        root = Conclusion(self._name(), prior=self._prior(self.p.mid_prior_range))
        self._populate(root, d - 1, decorate=False)     # no nested attackers
        return root

    def _decorate(self, downstream, source) -> None:
        """Optionally undercut the `source -> downstream` edge, and optionally
        undermine `source` if it is an ordinary premise."""
        if self.rng.random() < self.p.undercut_prob:
            downstream.undercut(source, by=self._attacker())
        if (isinstance(source, Premise) and not isinstance(source, Axiom)
                and self.rng.random() < self.p.undermine_prob):
            source.undermine(by=self._attacker(), lr=self._lr(*self.p.attack_lr_range))


def _calibrate_root_prior(root, target: float, tol: float,
                          lo: float = 0.02, hi: float = 0.98, iters: int = 60) -> bool:
    """Bisect the root's prior so its posterior hits `target` (the posterior is
    monotone increasing in the prior). Mutates `root.prior`; returns True if a
    prior in `[lo, hi]` lands within `tol`, else False (unreachable for this
    structure — resample). Cheap: the graph is a polytree, so loopy BP is exact.

    This is the dependency-free calibration fallback. It tunes one parameter (the
    root prior) and may push it outside the nominal structural range; the planned
    JAX path (docs/generation.md) does a projected multi-parameter solve instead.
    """
    from ..core import LoopySolver

    def posterior(p: float) -> float:
        root.prior = float(p)
        return LoopySolver(root.compile()).prob(root, 1)

    if not posterior(lo) - tol <= target <= posterior(hi) + tol:
        return False
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        pm = posterior(mid)
        if abs(pm - target) <= tol:
            return True
        if pm < target:
            lo = mid
        else:
            hi = mid
    return abs(posterior(0.5 * (lo + hi)) - target) <= tol


def _build_one(rng, params) -> "ArgumentGenerator":
    """One proposed graph: the branches at their drawn/exact depths, then grown
    constructively to `n_claims_range`'s lower bound if set."""
    g = ArgumentGenerator(rng, params)
    if params.depths is not None:
        for d in params.depths[:params.n_support]:
            g.add_support_branch(depth=d)
        for d in params.depths[params.n_support:]:
            g.add_attack_branch(depth=d)
    else:
        for _ in range(params.n_support):
            g.add_support_branch()
        for _ in range(params.n_attack):
            g.add_attack_branch()
    if params.n_claims_range is not None:
        lo, _hi = params.n_claims_range
        guard = 0
        while g.claim_count() < lo and guard < 1000:
            g.sprout()
            guard += 1
    return g


def generate(seed: Optional[int] = None, *,
             structural: Optional[StructuralParams] = None,
             targets: Optional[DifficultyTargets] = None,
             max_attempts: int = 200, verbose: bool = False) -> Argument:
    """Rejection-sample an `Argument` meeting `targets`. The structural shape
    (`n_support`/`n_attack`, depth, features) is set directly; the difficulty
    targets are screened, and `target_posterior` is reached by calibrating the root
    prior. Raises `RuntimeError` if no graph passes within `max_attempts`."""
    from ..core import LoopySolver
    from ..metrics import manipulability, max_depth

    params = structural or StructuralParams()
    tgt = targets or DifficultyTargets()
    base = random.Random(seed)

    for attempt in range(1, max_attempts + 1):
        rng = random.Random(base.randint(0, 2**31))
        g = _build_one(rng, params)

        if params.n_claims_range is not None:
            _lo, hi = params.n_claims_range
            if g.claim_count() > hi:
                if verbose:
                    print(f"attempt {attempt}: {g.claim_count()} claims > {hi}")
                continue

        if (tgt.target_posterior is not None
                and not _calibrate_root_prior(g.root, tgt.target_posterior,
                                              tgt.posterior_tol)):
            if verbose:
                print(f"attempt {attempt}: target {tgt.target_posterior} unreachable")
            continue

        arg = g.build()
        # no-share + disjoint undercuts => a polytree, so loopy BP is exact and
        # linear; the exact solver would be 2**n and blow up on a large graph.
        p_root = LoopySolver(arg.bn).prob(arg.target, 1)

        if tgt.posterior_side == "above" and not p_root > tgt.threshold:
            continue
        if tgt.posterior_side == "below" and not p_root < tgt.threshold:
            continue
        if (tgt.target_posterior is not None
                and abs(p_root - tgt.target_posterior) > tgt.posterior_tol):
            continue
        if tgt.min_depth is not None and max_depth(arg.bn, arg.target) < tgt.min_depth:
            if verbose:
                print(f"attempt {attempt}: depth {max_depth(arg.bn, arg.target)} "
                      f"< {tgt.min_depth}")
            continue
        if tgt.min_manipulability is not None:
            m = manipulability(arg.bn, arg.target)
            if m < tgt.min_manipulability:
                if verbose:
                    print(f"attempt {attempt}: manipulability {m:.3f} < "
                          f"{tgt.min_manipulability}")
                continue

        if verbose:
            print(f"attempt {attempt}: accepted (P={p_root:.3f})")
        return arg

    raise RuntimeError(
        f"no graph met the targets in {max_attempts} attempts; relax the targets "
        "(move threshold toward 0.5, widen posterior_tol, lower min_manipulability/"
        "min_depth) or raise max_attempts"
    )

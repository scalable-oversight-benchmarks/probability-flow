"""Random ASPIC argument-graph generator. See docs/generation.md.

Builds typed arguments *directly* — `Premise` / `Axiom` / `Conclusion` wired with
`support` / `rebut` / `strict` / `undercut` — and returns an `Argument`, then
screens by difficulty through the metrics seam. There is no `LR == 9999` sentinel:
the type is chosen as each node is made, with one deliberate post-hoc pass:
`relabel_undermines` (run by `build()`) classifies qualifying leaf attacks as
undermines and retypes their premise-like targets — pure metadata, since rebut
and undermine lower identically.

Structural model: a root fed by `n_support` supporting and `n_attack` attacking
branches, and — when `n_effects_support` / `n_effects_attack` are set — feeding
that many EFFECT branches below it (see `add_effect_branch`: a tree of effects
growing away from the root, each effect with optional premise co-causes; every
effect branch is one `metrics.effect_groups` group, d-separated from the others
given the root). In the default no-share mode every branch is built from fresh nodes, so
the branches are mutually d-separated and `n_groups` (= `n_support + n_attack`) is
the *exact* d-separated-group count. A branch is a **tree** (a conclusion can draw
several sub-arguments — fan-in — not just a chain); a sub-argument can support or
*attack* its parent conclusion (`internal_attack_prob`), so attack-of-an-attack
falls out; an undercutter can itself be a small sub-argument
(`undercutter_depth_range`, depth-clamped so it never breaks `max_depth`) built
like a normal subgraph — decoration, sharing, and conjunctions all work inside it
— but fully disjoint from every other subgraph; a strict internal
edge compiles to a noisy-OR. Neither undermines nor strict edges are generated
directly — both are classifications of the finished graph: an attack from a
single-child leaf into a node with no other parents is relabelled an undermine
and its target retyped to a `Premise` (`relabel_undermines`), and
`round(strict_prob * total edges)` eligible support edges (off the root, target
prior >= source prior, never joining circuit endpoints) are converted to strict
(`assign_strict_edges`, run before calibration since it changes CPDs). Everything
stays a polytree (fresh disjoint nodes), so the d-sep dial holds and loopy BP is
exact.

`generate(...)` wraps the builder in a rejection loop (the hybrid strategy:
rejection now, a constructive pass for hard targets later). It calibrates the root
prior to a *target posterior value* by bisection, grows to a target claim count
constructively, and screens realized depth. The branch-level methods
(`add_support_branch` / `add_attack_branch`) are usable directly to hand-script a
template.

Phase-1 batch generation: use `StructuralParams.independent_only()` to get the
baseline preset (no strict/undercut/undermine/axiom edges) and `generate_batch` to
produce N graphs in parallel with isolated per-graph seeds.
"""
from __future__ import annotations

import math
import random
import warnings
from dataclasses import dataclass
from typing import Optional

from .argument import Axiom, Conclusion, Premise, _Claim
from .compile import _ancestors, _reachable, _subgraph
from .handle import Argument


@dataclass
class StructuralParams:
    """Knobs the proposer draws from (the *shape*, not the difficulty target). The
    number of d-separated groups is `n_support + n_attack`, set explicitly."""

    n_support: int = 2                       # supporting branches into the root
    n_attack: int = 1                        # attacking branches into the root
    n_effects_support: int = 0               # effect branches OUT of the root whose
                                             # head edge is a support (the root raises
                                             # the effect's odds) ...
    n_effects_attack: int = 0                # ... or a rebut (the root inhibits it).
                                             # Each is one effect group (see
                                             # `add_effect_branch`); 0 + 0 = today's
                                             # sink-rooted graphs, byte for byte
    cocause_prob: float = 0.05               # the effect side's fan-IN coin, the
                                             # counterpart of `fanin_prob` (which acts
                                             # on cause cones only): per `max_fanin`
                                             # slot of each effect, the effect gets an
                                             # independent CO-CAUSE — a fresh premise,
                                             # or, with `share_prob` drawn inside a
                                             # firing slot, a node of its own branch
                                             # reused (see `_cocause`). Small by
                                             # default: most effects have the root (or
                                             # the effect above) as their only cause
    min_depth: int = 1                       # per-branch chain length, drawn uniform
    max_depth: int = 3                       # (effect branches draw from the same band)
    depths: Optional[list] = None            # exact per-branch depths: len == n_groups
                                             # (cause branches, support then attack;
                                             # effect depths drawn) or n_groups +
                                             # n_effect_groups (then effect branches
                                             # too, support then attack)
    max_fanin: int = 2                       # extra sub-arguments per conclusion
    fanin_prob: float = 0.3                  # probability of each extra sub-argument
    internal_attack_prob: float = 0.1        # a sub-argument rebuts its parent conclusion
    share_prob: float = 0.0                  # an extra sub-argument reuses an existing
                                             # node (shared parent). 0 = forest of trees
                                             # (polytree); > 0 makes real cycles / collapses
                                             # d-sep groups, so loopy BP turns approximate.
    undercut_prob: float = 0.15              # per edge
    strict_prob: float = 0.1                 # expected fraction of graph edges converted
                                             # to strict post-build (candidates: support
                                             # edges off the root with target prior >=
                                             # source prior; see assign_strict_edges)
    conjunction_prob: float = 0.0            # per interior conclusion: ALL its children
                                             # become the conjuncts of ONE support_all
                                             # group — the conclusion itself compiles to
                                             # a NoisyAnd over them (needs >= 2 children
                                             # to fire; never the root; the realized
                                             # count is the number of NoisyAnd
                                             # conclusions in the compiled BN)
    conjunction_leak: tuple = (0.0, 0.1)     # rule-fallibility interval for generated
                                             # conjunctions: each group's leak is drawn
                                             # uniformly from it;
                                             # P(fires | all antecedents) = 1 - leak
    axiom_prob: float = 0.2                  # per leaf
    undercutter_effect_prob: float = 0.0     # per undercutter: its head grows ONE
                                             # effect tree below it (an undercutter
                                             # subgraph may have descendants of its
                                             # head, like the root has effects): the
                                             # effect-branch machinery — fan-out from
                                             # max_fanin / fanin_prob, co-causes from
                                             # cocause_prob, polarity from
                                             # internal_attack_prob — at a depth from
                                             # the depth band clamped to the remaining
                                             # budget; fresh nodes, walled with the
                                             # rest of the subgraph. 0 = today's
                                             # graphs, byte for byte
    undercutter_depth_range: Optional[tuple] = None
                                             # undercutter sub-argument depth (1 = bare
                                             # premise). None -> (1, 3). Both ends are
                                             # clamped per undercut to max_depth - depth
                                             # of the node whose incoming edge is under-
                                             # cut, so an undercutter never breaks
                                             # max_depth
    n_claims_range: Optional[tuple] = None   # constructive total argument-claim band
    root_prior: Optional[float] = None       # None -> uniform in [0.3, 0.7]
    leaf_prior_range: tuple = (0.3, 0.75)
    mid_prior_range: tuple = (0.1, 0.25)     # intermediate conclusion prior
    undercutter_prior_range: tuple = (0.05, 0.4)  # bare undercutter prior
    support_lr_range: tuple = (3.0, 15.0)    # root support edges (log-uniform, lr > 1)
    internal_lr_range: tuple = (1.5, 12.0)   # internal support edges (lr > 1)
    attack_lr_range: tuple = (1 / 15, 1 / 3)  # reciprocal of support -> symmetric |log lr|

    @property
    def n_groups(self) -> int:
        return self.n_support + self.n_attack

    @property
    def n_effect_groups(self) -> int:
        """Effect branches below the root — the realized `effect_groups` count."""
        return self.n_effects_support + self.n_effects_attack

    @classmethod
    def independent_only(cls, **overrides) -> "StructuralParams":
        """Phase-1 preset: purely independent-evidence CPDs.

        Pins ``strict_prob = undercut_prob = axiom_prob = 0`` so every node
        compiles to an ``IndependentEvidenceCPD`` — no NoisyOr splices, no
        undercut AND-NOT gates, no axioms. The graph is a polytree of defeasible
        support / rebut edges only, and every metric is exact. (The post-build
        undermine classification may still relabel a qualifying rebut as an
        undermine and retype its premise-like target — a pure metadata change
        that leaves every CPD an ``IndependentEvidenceCPD``.)

        The d-sep guardrail is satisfied by keeping ``n_support + n_attack`` in
        [1, 3] (the default is 2+1 = 3 groups). Pass overrides to relax any field,
        e.g. ``StructuralParams.independent_only(n_support=1, n_attack=0)``.
        """
        defaults = dict(
            strict_prob=0.0,
            undercut_prob=0.0,
            axiom_prob=0.0,
            conjunction_prob=0.0,
        )
        defaults.update(overrides)
        return cls(**defaults)

    def __post_init__(self):
        if self.n_support < 0 or self.n_attack < 0:
            raise ValueError("n_support and n_attack must be >= 0")
        if self.n_effects_support < 0 or self.n_effects_attack < 0:
            raise ValueError("n_effects_support and n_effects_attack must be >= 0")
        if not 0.0 <= self.cocause_prob <= 1.0:
            raise ValueError("cocause_prob must be a probability in [0, 1]")
        if not 0.0 <= self.undercutter_effect_prob <= 1.0:
            raise ValueError("undercutter_effect_prob must be a probability in [0, 1]")
        if self.n_groups < 1:
            raise ValueError("need at least one branch (n_support + n_attack >= 1)")
        if (self.depths is not None
                and len(self.depths) not in (self.n_groups,
                                             self.n_groups + self.n_effect_groups)):
            raise ValueError(
                f"depths has {len(self.depths)} entries but n_groups is "
                f"{self.n_groups} (plus {self.n_effect_groups} effect branches)"
            )
        if self.undercutter_depth_range is not None:
            lo, hi = self.undercutter_depth_range
            if not 1 <= lo <= hi:
                raise ValueError(
                    "undercutter_depth_range must satisfy 1 <= lo <= hi "
                    f"(got {(lo, hi)})"
                )
        try:
            leak_lo, leak_hi = self.conjunction_leak
        except (TypeError, ValueError):
            raise ValueError(
                "conjunction_leak is an interval (lo, hi), drawn per conjunction "
                f"(got {self.conjunction_leak!r})"
            ) from None
        if not 0.0 <= leak_lo <= leak_hi <= 1.0:
            raise ValueError(
                "conjunction_leak must satisfy 0 <= lo <= hi <= 1 "
                f"(got {(leak_lo, leak_hi)})"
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
    d_sep_groups: Optional[int] = None       # realized d-separated group count (for share mode)
    max_d_sep_groups: Optional[int] = None   # upper bound on d-sep group count
    effect_groups: Optional[int] = None      # realized effect-group count (metrics.effect_groups)


@dataclass
class BatchParams:
    """Parameters for batch generation via ``generate_batch``.

    Attributes
    ----------
    n : int
        Number of graphs to generate.
    seeds : list[int] or None
        Explicit per-graph seeds (length must equal ``n`` when provided).
        Defaults to ``list(range(n))`` so seed i produces graph i.
    max_attempts_per_graph : int
        Rejection budget passed to each ``generate()`` call.
    on_failure : str
        One of ``"skip"`` (default), ``"warn"``, or ``"raise"``.
        Controls what happens when a seed exhausts its budget.
    n_jobs : int
        Number of parallel worker processes (``multiprocessing.Pool``).
        Default 1 (serial). See OQ3 in graph-generation-spec.md before
        enabling parallelism with an optimize fallback.
    """

    n: int = 1000
    seeds: Optional[list] = None
    max_attempts_per_graph: int = 200
    on_failure: str = "skip"
    n_jobs: int = 1

    def __post_init__(self):
        if self.on_failure not in ("skip", "warn", "raise"):
            raise ValueError(
                f"on_failure must be 'skip', 'warn', or 'raise'; got {self.on_failure!r}"
            )
        if self.seeds is not None and len(self.seeds) != self.n:
            raise ValueError(
                f"seeds has {len(self.seeds)} entries but n={self.n}"
            )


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
        self._strict_assigned = False       # assign_strict runs at most once
        self._uc_nodes: set = set()         # excluded from sharing: undercutter
                                            # subgraph nodes and underminers
        self._effect_pool: Optional[list] = None   # the effect branch under
                                            # construction, for within-branch sharing
        self._effect_depth: dict = {}       # effect -> its distance from the root
        prior = (self.p.root_prior if self.p.root_prior is not None
                 else round(rng.uniform(0.3, 0.7), 4))
        self.root = Conclusion("Root", prior=prior)

    # --- branch-level API (the "add a d-separated group" primitive) ---------

    def add_support_branch(self, depth: Optional[int] = None) -> None:
        self._branch(self.root, "support", depth or self._depth())

    def add_attack_branch(self, depth: Optional[int] = None) -> None:
        self._branch(self.root, "attack", depth or self._depth())

    def add_effect_branch(self, polarity: str = "support",
                          depth: Optional[int] = None) -> None:
        """Add one EFFECT branch below the root: a tree of effects growing away
        from it — the head effect takes the root as an input (a support edge for
        `polarity="support"`, the root raising its odds; a rebut for "attack",
        the root inhibiting it), and each effect may feed further effects
        (`max_fanin` / `fanin_prob` fan-out, `internal_attack_prob` for the
        polarity of those edges) down to `depth` (drawn from the same
        `min_depth` / `max_depth` band as a cause branch): the fan-OUT below
        the root mirrors the fan-in above it. Fan-IN on the effect side is
        `cocause_prob`, not `fanin_prob`: per `max_fanin` slot each effect may
        take an independent CO-CAUSE — a fresh premise, never a subtree — and
        `share_prob` is drawn only inside a firing co-cause slot. Every edge
        into an effect may be undercut like any other (`undercut_prob`); a
        non-head effect with co-causes may be
        conjunctive (`conjunction_prob`: `support_all` over its effect parent
        and its co-causes). With `share_prob` a co-cause slot may instead REUSE
        a node of this same branch — an effect, a co-cause, or an effect on the
        path back to the root (never the root, never a cause branch, never an
        undercutter subgraph), so sharing stays inside the branch and the
        branches remain d-separated given the root; a reused effect sits no
        deeper than the effect's own parent, so no chain grows past the drawn
        depth. Built from fresh nodes, so each call is exactly one
        `metrics.effect_groups` group."""
        if polarity not in ("support", "attack"):
            raise ValueError(
                f"an effect branch is 'support' or 'attack', not {polarity!r}")
        self._effect_pool = []
        try:
            self._effect(self.root, depth or self._depth(), node_depth=1,
                         head_polarity=polarity)
        finally:
            self._effect_pool = None

    def build(self) -> Argument:
        self.assign_strict()
        relabel_undermines(self.root)
        return self.root.assemble()

    def assign_strict(self) -> int:
        """Run the post-build strict classification once (see
        `assign_strict_edges`). `build()` calls this, and `generate()` calls it
        BEFORE posterior calibration — strict edges change the compiled CPDs, so
        unlike the undermine relabel they must exist before the root prior is
        tuned. Subsequent calls are no-ops."""
        if self._strict_assigned:
            return 0
        self._strict_assigned = True
        return assign_strict_edges(self.root, self.rng, self.p.strict_prob)

    def claim_count(self) -> int:
        return sum(1 for c in _reachable(self.root) if isinstance(c, _Claim))

    def sprout(self) -> None:
        """Add one depth-1 supporting premise to a random conclusion — grows the
        claim count by exactly one, for constructive size control. Conjunctive
        conclusions are excluded: they take only their & edges as inputs."""
        conclusions = [c for c in _reachable(self.root)
                       if isinstance(c, Conclusion) and not c._conjunctions]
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
        src = self._subtree(depth - 1, node_depth=1)
        self._attach(target, src, polarity)
        self._decorate(target, src, depth=0)
        return src

    def _subtree(self, height: int, *, node_depth: int = 0):
        """A fresh sub-argument; returns its root (a premise at height 0, else a
        conclusion fed by `_populate`). `height` is hops above the root; `node_depth`
        is the subtree root's distance from the argument root (it caps undercutter
        and underminer depth)."""
        if height <= 0:
            return self._leaf()
        root = Conclusion(self._name(), prior=self._prior(self.p.mid_prior_range))
        self._populate(root, height, node_depth=node_depth)
        return root

    def _populate(self, conclusion, height: int, *, node_depth: int = 0) -> None:
        """Give `conclusion` its sub-arguments: the first continues to `height - 1`
        (so the height is realized) and is always fresh; up to `max_fanin` shallower
        extras follow (a tree). With `share_prob > 0` an extra may *reuse* an existing
        node instead of a fresh one — a shared parent, which makes the graph
        non-polytree (a within-branch cycle) or collapses d-sep groups (across
        branches). Each child attaches by support, or by attack with
        `internal_attack_prob`.

        With `conjunction_prob > 0` a conclusion may instead become conjunctive:
        one `support_all` group over all its children, compiling the conclusion
        itself to a NoisyAnd. The coin needs >= 2 children to fire, so like
        `share_prob` it is a cap, not a guarantee — the realized count is the
        number of NoisyAnd conclusions in the compiled BN. A conjunctive
        conclusion takes ONLY & inputs, so when the coin fires EVERY child
        becomes a fresh conjunct — no share or polarity coins for that node, and
        the & edges are not decorated (undercutting a conjunction edge is out of
        scope) — while each conjunct's own subtree is built and decorated as
        usual. The root is never conjunctive: `_populate` only ever runs on
        interior conclusions, and the assert pins that invariant.

        Sharing and conjunctions apply inside undercutter subgraphs exactly as
        anywhere else. Disjointness needs no flag here: a subtree is built
        *detached* (attached to its parent only afterwards), so share candidates
        — drawn from `_ancestors(conclusion)` — can never leave the subgraph
        under construction, and once an undercutter subgraph is finished
        `_mark_uc` walls it off from all later sharing outside it."""
        assert conclusion is not self.root, "the root never receives a conjunction"
        n_extra = sum(self.rng.random() < self.p.fanin_prob
                      for _ in range(self.p.max_fanin))
        heights = [height - 1] + [self.rng.randint(0, height - 1) for _ in range(n_extra)]
        # Draw the conjunction coin only when the knob is on, so the default
        # setting consumes no randomness and old seeds reproduce exactly.
        conjoin = (self.p.conjunction_prob > 0
                   and self.rng.random() < self.p.conjunction_prob)
        if conjoin and len(heights) >= 2:
            srcs = [self._subtree(h, node_depth=node_depth + 1) for h in heights]
            conclusion.support_all(srcs, leak=self._prior(self.p.conjunction_leak))
            return
        for j, h in enumerate(heights):
            child, shared = self._child(conclusion, h, allow_share=j > 0,
                                        node_depth=node_depth + 1)
            polarity = ("attack" if self.rng.random() < self.p.internal_attack_prob
                        else "support")
            self._attach(conclusion, child, polarity)
            if not shared:                         # a reused node already has structure
                self._decorate(conclusion, child, depth=node_depth)

    def _child(self, conclusion, height: int, *, allow_share: bool, node_depth: int = 0):
        """Either reuse an eligible existing node (probability `share_prob`) or build a
        fresh sub-argument. Returns `(node, was_shared)`."""
        if allow_share and self.p.share_prob > 0 and self.rng.random() < self.p.share_prob:
            role = Premise if height <= 0 else Conclusion
            cands = self._share_candidates(role, conclusion)
            if cands:
                return self.rng.choice(cands), True
        return self._subtree(height, node_depth=node_depth), False

    def _share_candidates(self, role, conclusion):
        """Existing nodes that may legally become a new parent of `conclusion`:
        matching role, not the root, not already a source of it, not inside an
        undercutter subgraph, and not an ancestor of it (which would make a directed
        cycle). Candidates are drawn from `conclusion`'s OWN branch — its already-built
        upstream subtree (`_ancestors(conclusion)`) — never from sibling branches, so a
        reused node creates a within-branch reconvergence but never merges two
        d-separated branches at the root. (Bug fix 2026-06-26: this used to iterate
        `_reachable(self.root)`; because a branch is attached to the root only *after*
        it is built, that pool excluded the current branch and pulled from previously
        built sibling branches, collapsing root-level d-separation.)"""
        existing = {s for s, _lr, _k in conclusion._edges} | set(conclusion._strict)
        out = []
        for n in _ancestors(conclusion):               # within this branch only
            if not isinstance(n, role) or n is self.root or n is conclusion:
                continue
            if n in self._uc_nodes or n in existing:
                continue
            if conclusion in _ancestors(n):            # n is an ancestor -> cycle
                continue
            out.append(n)
        return out

    def _mark_uc(self, node) -> None:
        """Wall the undercutter's whole subgraph — its ancestry and, when it
        has any, the effects below its head and their co-causes."""
        for c in _subgraph(node):
            if isinstance(c, _Claim):
                self._uc_nodes.add(c)

    def _attach(self, downstream, upstream, polarity: str) -> None:
        """Wire `upstream` into `downstream` with the right typed edge. Every
        support-polarity edge is defeasible here; strict edges are classified
        post-build by `assign_strict_edges`, and undermines by
        `relabel_undermines` (attack targets are always conclusions here)."""
        if polarity == "support":
            lr_range = (self.p.support_lr_range if downstream is self.root
                        else self.p.internal_lr_range)
            downstream.support(upstream, self._lr(*lr_range))
        else:                                               # attack: always a rebut
            downstream.rebut(upstream, lr=self._lr(*self.p.attack_lr_range))

    def _undercutter(self, attacked_depth: int):
        """A fresh, disjoint undercutter: a bare premise at depth 1, or its own small
        isolated sub-argument. Depth is drawn from `undercutter_depth_range` (default
        `(1, 3)`) with both ends clamped to `max_depth - attacked_depth`, so the
        deepest undercutter node — at `attacked_depth + drawn depth` — never exceeds
        `max_depth`: the sub-argument shrinks as the attacked edge sits deeper.
        The subtree is built like any other — decoration, sharing, and
        conjunctions all apply inside it (nesting terminates because each level
        sits deeper and the budget shrinks to bare premises). Disjointness from
        the rest of the graph comes for free: the subtree is grown detached, so
        internal sharing cannot leave it, and the caller marks it via `_mark_uc`
        so later sharing outside can never reach in."""
        lo, hi = self.p.undercutter_depth_range or (1, 3)
        budget = self.p.max_depth - attacked_depth
        d = self.rng.randint(min(lo, budget), min(hi, budget))
        if d <= 1:
            return Premise(self._name(), prior=self._prior(self.p.undercutter_prior_range))
        root = Conclusion(self._name(), prior=self._prior(self.p.mid_prior_range))
        self._populate(root, d - 1, node_depth=attacked_depth + 1)
        return root

    def _decorate(self, downstream, source, depth: int) -> None:
        """Optionally undercut the `source -> downstream` edge. `depth` is
        `downstream`'s distance from the argument root; it caps the undercutter
        depth. Undercutter subgraphs are marked so sharing never reaches into or
        out of them."""
        if self.rng.random() < self.p.undercut_prob:
            by = self._undercutter(depth)
            downstream.undercut(source, by=by)
            self._undercutter_effects(by, depth)
            self._mark_uc(by)

    def _undercutter_effects(self, by, attacked_depth: int) -> None:
        """With `undercutter_effect_prob`, grow ONE effect tree below the
        undercutter head `by` — claims the undercutter feeds — using the
        effect-branch machinery (`_effect`) on a pool of its own, so any
        sharing stays inside this undercutter's subgraph. The tree's depth is
        drawn from the depth band and clamped to the budget left below the
        attacked edge (`max_depth - attacked_depth`), so nested decorations
        keep terminating. Draws no randomness when the knob is off."""
        if self.p.undercutter_effect_prob <= 0:
            return
        if self.rng.random() >= self.p.undercutter_effect_prob:
            return
        budget = self.p.max_depth - attacked_depth
        if budget < 1:
            return
        depth = min(self._depth(), budget)
        outer = self._effect_pool
        self._effect_pool = []
        try:
            self._effect(by, depth, node_depth=attacked_depth + 1)
        finally:
            self._effect_pool = outer

    # --- the effect side ------------------------------------------------------

    def _effect(self, parent, height: int, *, node_depth: int,
                head_polarity: Optional[str] = None):
        """One effect fed by `parent` (the root for the branch head, else the
        effect above it), with its co-causes, then its child effects down to
        `height` more levels. `node_depth` is the effect's distance from the
        root (caps undercutter depth). Returns the effect."""
        eff = Conclusion(self._name(), prior=self._prior(self.p.mid_prior_range))
        self._effect_depth[eff] = node_depth
        cocauses = []
        for _ in range(self.p.max_fanin):
            if self.rng.random() < self.p.cocause_prob:
                k = self._cocause(eff, parent, cocauses, node_depth)
                if k is not None:
                    cocauses.append(k)
        fresh = [k for k in cocauses if k not in self._effect_pool]
        # A non-head effect with co-causes may be one conjunctive inference over
        # its effect parent and its co-causes; the head's edge from the root is
        # always a plain support / rebut (the branch's polarity).
        conjoin = (head_polarity is None and cocauses
                   and self.p.conjunction_prob > 0
                   and self.rng.random() < self.p.conjunction_prob)
        if conjoin:
            eff.support_all([parent] + cocauses,
                            leak=self._prior(self.p.conjunction_leak))
        else:
            if head_polarity == "support":
                eff.support(parent, self._lr(*self.p.support_lr_range))
            elif head_polarity == "attack":
                eff.rebut(parent, lr=self._lr(*self.p.attack_lr_range))
            else:
                polarity = ("attack" if self.rng.random() < self.p.internal_attack_prob
                            else "support")
                self._attach(eff, parent, polarity)
            self._decorate(eff, parent, depth=node_depth)
            for k in cocauses:
                polarity = ("attack" if self.rng.random() < self.p.internal_attack_prob
                            else "support")
                self._attach(eff, k, polarity)
                if k in fresh:                     # a reused node already has structure
                    self._decorate(eff, k, depth=node_depth)
        self._effect_pool.append(eff)
        self._effect_pool.extend(fresh)
        if height > 1:
            n_extra = sum(self.rng.random() < self.p.fanin_prob
                          for _ in range(self.p.max_fanin))
            heights = ([height - 1]
                       + [self.rng.randint(1, height - 1) for _ in range(n_extra)])
            for h in heights:
                self._effect(eff, h, node_depth=node_depth + 1)
        return eff

    def _cocause(self, eff, parent, taken, node_depth):
        """A co-cause for `eff`: a fresh premise, or with `share_prob` a node of
        the effect branch under construction reused — an effect, a co-cause, or
        an effect on the path back to the root; never the root, a cause-side
        node, or an undercutter subgraph node, so sharing never leaves the
        branch. A reused EFFECT must sit no deeper than `eff`'s parent
        (`node_depth - 1`): a deeper one would open a root -> ... -> it -> eff
        path longer than the branch's drawn depth. A reused co-cause premise is
        a root and lengthens nothing. Returns None when a share was drawn but
        nothing qualifies."""
        if self.p.share_prob > 0 and self.rng.random() < self.p.share_prob:
            cands = [n for n in self._effect_pool
                     if n is not eff and n is not parent and n not in taken
                     and n not in self._uc_nodes
                     and self._effect_depth.get(n, 0) <= node_depth - 1]
            return self.rng.choice(cands) if cands else None
        return Premise(self._name(), prior=self._prior(self.p.leaf_prior_range))


def assign_strict_edges(target, rng: random.Random, strict_prob: float) -> int:
    """Post-build strict classification: convert support edges to strict edges
    on a finished graph. Run once per generated graph (via
    `ArgumentGenerator.assign_strict`); callable standalone on hand-built
    graphs. Returns the number of converted edges.

    Generation itself never creates strict edges — like undermines, "strict" is
    a *reading* of the finished graph. A support edge `src -> tgt` is a
    **candidate** iff

    - `tgt` is not the root (rule 2: edges into the root are never strict — a
      strict root would divorce every defeasible branch and break d-sep);
    - `tgt.prior >= src.prior` (rule 1: what is strictly implied can be no less
      credible than what implies it). This automatically excludes axiom
      sources, whose prior is 1.

    The expected count is `N = round(strict_prob * total edges)`, where the
    total is every directed argument edge (support / rebut / undermine /
    existing strict / conjunct memberships; undercut attachments attack an
    edge, not a node, and are not counted). Candidates are shuffled with `rng`
    and accepted greedily until N convert, skipping any whose conversion would
    violate

    - rule 3: two nodes joined by a directed path made entirely of strict
      edges may not be joined by ANY other directed path — strict edges never
      connect the endpoints of a circuit. The check runs on every
      strict-reachable ordered pair after each tentative acceptance, so
      strict *chains* built by this pass respect it too.

    Converting relocates the edge from `_edges` to `_strict` (its lr is
    discarded — a strict edge has no weight); an undercutter sitting on the
    edge stays valid. Path structure is unchanged by conversion, so path
    counts are computed once. Pre-existing strict edges count toward rule 3
    but are never revoked. Consumes no randomness when `strict_prob` is 0."""
    if strict_prob <= 0:
        return 0
    claims = [c for c in _reachable(target) if isinstance(c, _Claim)]
    adj: dict = {}                            # id(src) -> [id(tgt), ...]
    total_edges = 0
    for c in claims:
        srcs = [s for s, _lr, _k in c._edges] + list(c._strict)
        for group, _leak, _rule in c._conjunctions:
            srcs.extend(group)
        for s in srcs:
            adj.setdefault(id(s), []).append(id(c))
            total_edges += 1
    n_target = round(strict_prob * total_edges)
    if n_target <= 0:
        return 0

    candidates = []
    for c in claims:
        if c is target:                       # rule 2
            continue
        for src, lr, kind in c._edges:
            if kind == "support" and c.prior >= src.prior:   # rule 1
                candidates.append((c, src, lr))
    if not candidates:
        return 0

    # Directed-path counts over the FULL edge set, computed once: converting an
    # edge moves it between kinds but never changes the path structure.
    memo: dict = {}

    def n_paths(u: int, v: int) -> int:
        if u == v:
            return 1
        key = (u, v)
        if key not in memo:
            memo[key] = sum(n_paths(w, v) for w in adj.get(u, ()))
        return memo[key]

    strict_adj: dict = {}                     # pre-existing strict edges count
    for c in claims:
        for s in c._strict:
            strict_adj.setdefault(id(s), set()).add(id(c))

    def rule3_ok() -> bool:
        # every ordered pair joined by a strict-only path must be joined by
        # exactly one directed path overall
        for u in strict_adj:
            seen: set = set()
            stack = list(strict_adj[u])
            while stack:
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x)
                stack.extend(strict_adj.get(x, ()))
            for v in seen:
                if n_paths(u, v) != 1:
                    return False
        return True

    rng.shuffle(candidates)
    converted = 0
    for c, src, lr in candidates:
        if converted >= n_target:
            break
        strict_adj.setdefault(id(src), set()).add(id(c))
        if not rule3_ok():
            strict_adj[id(src)].discard(id(c))
            continue
        c._edges.remove((src, lr, "support"))
        c._strict.append(src)
        converted += 1
    return converted


def relabel_undermines(target) -> int:
    """Post-hoc undermine classification — run automatically by
    `ArgumentGenerator.build`, and callable standalone on any hand-built or
    deserialized graph. Returns the number of relabelled edges; idempotent.

    Generation never creates undermine edges (every attack is a rebut): an
    undermine is a *reading* of the finished graph. An attack edge is relabelled
    `undermine` iff

    - the attacker is a **leaf** — no edges, strict sources, conjunctions, or
      undercut decorations of its own — **with only one child**: this edge is
      its sole outgoing connection (a node that also feeds any other edge,
      as support, attack, strict source, or conjunct, keeps a plain rebut);
    - the attacked node has **no other parents**: this attack is its only
      incoming edge (no support / strict / conjunction sources and no other
      attackers). An undermine *edge* may itself carry an undercutter.

    A relabelled node is retyped to `Premise` in place (prior, name, and edges
    untouched) so its serialized role matches its premise-like structure — the
    rule guarantees the undermine is its only edge. Axioms are never touched.
    Both edge kinds lower to the same independent-evidence input (compile
    ignores the kind), so this pass never changes a posterior. Idempotent."""
    claims = [c for c in _reachable(target) if isinstance(c, _Claim)]
    child_counts: dict = {}                  # id(node) -> number of edges it feeds
    for c in claims:
        srcs_of_c = [src for src, _lr, _kind in c._edges] + list(c._strict)
        for group, _leak, _rule in c._conjunctions:
            srcs_of_c.extend(group)
        for src in srcs_of_c:
            child_counts[id(src)] = child_counts.get(id(src), 0) + 1
    n = 0
    for c in claims:
        if c._no_undermine:                  # an axiom cannot be undermined
            continue
        if len(c._edges) != 1 or c._strict or c._conjunctions:
            continue                         # the attacker must be the only parent
        src, lr, kind = c._edges[0]
        if (kind == "rebut"
                and not (getattr(src, "_edges", None)
                         or getattr(src, "_strict", None)
                         or getattr(src, "_conjunctions", None)
                         or getattr(src, "_undercuts", None))
                and child_counts.get(id(src)) == 1):
            c._edges[0] = (src, lr, "undermine")
            n += 1
        if all(k == "undermine" for _s, _l, k in c._edges):
            c.__class__ = Premise
    return n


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
    from ..metrics.solver_policy import screening_solver

    def posterior(p: float) -> float:
        root.prior = float(p)
        bn = root.compile()
        # LoopySolver throughout: exact on polytrees, and on loopy candidates
        # it is the same (approximate) posterior every later consumer reads —
        # ExactSolver here was exponential and hung at realistic sizes.
        return screening_solver(bn).prob(root, 1)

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
    eff_depths = (params.depths[params.n_groups:]
                  if params.depths is not None
                  and len(params.depths) > params.n_groups else None)
    for i in range(params.n_effects_support):
        g.add_effect_branch("support", depth=eff_depths[i] if eff_depths else None)
    for i in range(params.n_effects_attack):
        g.add_effect_branch("attack", depth=(eff_depths[params.n_effects_support + i]
                                             if eff_depths else None))
    if params.n_claims_range is not None:
        lo, _hi = params.n_claims_range
        guard = 0
        while g.claim_count() < lo and guard < 1000:
            g.sprout()
            guard += 1
    g.assign_strict()      # before calibration: strict edges change the CPDs
    return g


def _meets_posterior_targets(p: float, tgt: "DifficultyTargets") -> bool:
    """The posterior-valued screens from `targets`, factored out so the accepted
    candidate can be re-checked against the value it will actually report."""
    if tgt.posterior_side == "above" and not p > tgt.threshold:
        return False
    if tgt.posterior_side == "below" and not p < tgt.threshold:
        return False
    if (tgt.target_posterior is not None
            and abs(p - tgt.target_posterior) > tgt.posterior_tol):
        return False
    return True


def generate(seed: Optional[int] = None, *,
             structural: Optional[StructuralParams] = None,
             targets: Optional[DifficultyTargets] = None,
             max_attempts: int = 200, verbose: bool = False) -> Argument:
    """Rejection-sample an `Argument` meeting `targets`. The structural shape
    (`n_support`/`n_attack`, depth, features) is set directly; the difficulty
    targets are screened, and `target_posterior` is reached by calibrating the root
    prior. Raises `RuntimeError` if no graph passes within `max_attempts`."""
    from ..metrics import d_separated_groups, effect_groups, manipulability, max_depth
    from ..metrics.solver_policy import screening_solver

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
        bn = arg.bn
        # Screen cheaply: LoopySolver is exact on polytrees and a fast
        # approximation on loops. Screening cannot afford the reporting solver —
        # calibration bisects up to 60x per candidate inside this 200-attempt
        # loop, so an exact screen costs ~76 s per candidate (0.077 s for BP).
        # The single ACCEPTED candidate is re-checked exactly below.
        p_root = screening_solver(bn).prob(arg.target, 1)

        n_dsep = len(d_separated_groups(bn, arg.target))
        if tgt.d_sep_groups is not None and n_dsep != tgt.d_sep_groups:
            continue
        if (tgt.effect_groups is not None
                and len(effect_groups(bn, arg.target)) != tgt.effect_groups):
            if verbose:
                print(f"attempt {attempt}: effect groups != {tgt.effect_groups}")
            continue
        if tgt.max_d_sep_groups is not None and n_dsep > tgt.max_d_sep_groups:
            if verbose:
                print(f"attempt {attempt}: d_sep_groups {n_dsep} > max {tgt.max_d_sep_groups}")
            continue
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

        # --- confirm the accepted candidate against what it will REPORT ------
        # The screen above used the cheap solver. `arg.posterior()` may use a
        # different (exact) one on a small loop, and a graph must never ship
        # advertising a posterior it was not screened against. Re-check the
        # reported value here — one solve for the single accepted candidate,
        # not 60 per candidate — and keep searching if it misses.
        p_reported = arg.posterior()
        if p_reported != p_root and not _meets_posterior_targets(p_reported, tgt):
            if verbose:
                print(f"attempt {attempt}: screened at {p_root:.4f} but reports "
                      f"{p_reported:.4f}, which misses the target — rejected")
            continue

        if verbose:
            print(f"attempt {attempt}: accepted (P={p_reported:.3f}"
                  f"{'' if arg.posterior_is_exact else ', approximate'})")
        return arg

    raise RuntimeError(
        f"no graph met the targets in {max_attempts} attempts; relax the targets "
        "(move threshold toward 0.5, widen posterior_tol, lower min_manipulability/"
        "min_depth) or raise max_attempts"
    )


def generate_batch(
    batch: BatchParams,
    structural: Optional[StructuralParams] = None,
    targets: Optional[DifficultyTargets] = None,
    verbose: bool = False,
) -> "tuple[list[Argument], list[tuple[int, Exception]]]":
    """Batch-generate ``batch.n`` ``Argument`` objects.

    Each graph is generated by ``generate(seed=s, structural=structural,
    targets=targets, max_attempts=batch.max_attempts_per_graph)``.  Seeds default
    to ``0, 1, …, n-1`` or use ``batch.seeds`` for explicit per-graph seeds.

    Parameters
    ----------
    batch : BatchParams
        Controls count, seeds, failure policy, and parallelism.
    structural : StructuralParams or None
        Structural shape.  None uses ``StructuralParams()`` defaults.
    targets : DifficultyTargets or None
        Difficulty filters.  None uses unconstrained defaults.
    verbose : bool
        Forward to each ``generate`` call for per-attempt logging.

    Returns
    -------
    args : list[Argument]
        Accepted arguments, length <= ``batch.n`` when ``on_failure='skip'``.
    failures : list[tuple[int, Exception]]
        (seed, error) pairs for seeds that exhausted their budget.
        Always empty when ``on_failure='raise'``.

    Raises
    ------
    RuntimeError
        If any seed fails and ``batch.on_failure == 'raise'``.
    """
    seeds = batch.seeds if batch.seeds is not None else list(range(batch.n))

    def _one(seed: int):
        try:
            return generate(
                seed=seed,
                structural=structural,
                targets=targets,
                max_attempts=batch.max_attempts_per_graph,
                verbose=verbose,
            )
        except Exception as exc:
            return exc

    accepted: list[Argument] = []
    failures: list[tuple[int, Exception]] = []

    if batch.n_jobs == 1:
        for s in seeds:
            result = _one(s)
            if isinstance(result, Exception):
                failures.append((s, result))
                if batch.on_failure == "raise":
                    raise result
                if batch.on_failure == "warn":
                    warnings.warn(
                        f"generate_batch: seed {s} failed: {result}",
                        stacklevel=2,
                    )
            else:
                accepted.append(result)
    else:
        # Parallelise with spawn-safe multiprocessing (avoid JAX fork issues, OQ3).
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with ctx.Pool(batch.n_jobs) as pool:
            results = pool.map(_one, seeds)
        for s, result in zip(seeds, results):
            if isinstance(result, Exception):
                failures.append((s, result))
                if batch.on_failure == "raise":
                    raise result
                if batch.on_failure == "warn":
                    warnings.warn(
                        f"generate_batch: seed {s} failed: {result}",
                        stacklevel=2,
                    )
            else:
                accepted.append(result)

    if verbose and failures:
        print(
            f"generate_batch: {len(failures)} seeds failed, "
            f"{len(accepted)} accepted out of {batch.n} requested."
        )

    return accepted, failures

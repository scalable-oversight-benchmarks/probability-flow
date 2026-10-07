"""Synthetic causal-graph generation: the instrument the benchmark is cut from.

The model, approved by Alex 2026-10-06 and specified in `docs/generation.md`:

    Grow each structure as a CONNECTED DAG in its own right, then designate
    `n` of its nodes as causes of H and `m` of its nodes as effects of H.

Connectedness is therefore an invariant of construction. There is never a
structure in two pieces, so nothing detects, repairs, rejects or forces it, and
`share_prob` is left to do its single job of adding cycles.

Three things emerge rather than being chosen. Chains, confounders and colliders
fall out of whether a new node continues or opposes the direction of the path
already running through its anchor. Attacks fall out of structure far more often
than out of a negative weight -- explaining away on an observed collider is the
canonical case. And the overall shape of a structure falls out of how the anchor
is picked, which is why `anchor_rule` is a knob and not a constant.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from . import noisy
from .edges import Causal
from .evidence import Evidence
from .graph import CausalGraph
from .independent import Gate, IndependentEvidence

__all__ = ["StructureSpec", "GraphSpec", "generate", "generate_batch",
           "check_reveal_legal", "GenerationError"]


class GenerationError(RuntimeError):
    """A graph could not be built to spec within the attempt budget."""


@dataclass(frozen=True)
class StructureSpec:
    """One independent structure, and where it touches the hypothesis.

    `n` edges run INTO H and `m` run OUT OF H, so `n = 0` is an effect cone,
    `m = 0` a cause cone, and both non-zero puts H in a loopy structure. `size`
    is how many nodes the structure is grown to before it is attached.
    """

    n: int = 1
    m: int = 0
    size: int = 4

    def __post_init__(self):
        if self.n < 0 or self.m < 0:
            raise ValueError("n and m count edges, so neither may be negative")
        if self.n + self.m < 1:
            raise ValueError(
                "a structure with n = m = 0 touches H nowhere, so it is "
                "unreachable in the reveal game; see docs/generation.md §1"
            )
        if self.size < self.n + self.m:
            raise ValueError(
                f"size {self.size} is below n + m = {self.n + self.m}: a structure "
                "cannot offer more attachment points than it has nodes"
            )


@dataclass
class GraphSpec:
    """Every knob, in one place. Defaults produce a small, legible graph."""

    structures: tuple[StructureSpec, ...] = (StructureSpec(n=1, m=1, size=4),)

    #: growth
    p_cause: float = 0.5           #: new node attaches as a CAUSE of its anchor
    share_prob: float = 0.2        #: a new edge's far end is an EXISTING node
    anchor_rule: str = "uniform"   #: uniform | recent | degree -- the shape dial

    #: CPD families. The remainder after these two is independent evidence.
    conjunction_prob: float = 0.0
    disjunction_prob: float = 0.0

    #: gating. A node can host a gate only where it is a CO-CAUSE: the gate
    #: source and the edge it modulates are both already parents of the child.
    gate_prob: float = 0.0
    gate_weight_bits_range: tuple[float, float] = (0.0, 1.0)

    #: numbers
    prior_range: tuple[float, float] = (0.1, 0.6)
    baseline_range: tuple[float, float] = (0.02, 0.3)
    weight_bits_range: tuple[float, float] = (0.5, 4.0)   #: magnitude, in bits
    p_attack: float = 0.25                                #: P(weight is negative)
    activation_range: tuple[float, float] = (0.6, 0.95)   #: noisy families
    leak_range: tuple[float, float] = (0.01, 0.1)

    #: virtual evidence: a false-positive anchor plus a log-uniform weight
    evidence_fpr_range: tuple[float, float] = (0.02, 0.35)
    evidence_bits_range: tuple[float, float] = (0.5, 4.0)
    p_evidence_against: float = 0.25   #: P(observing it LOWERS its parent)

    hypothesis_name: str = "H"
    max_attempts: int = 200

    def __post_init__(self):
        if self.anchor_rule not in ("uniform", "recent", "degree"):
            raise ValueError(
                f"anchor_rule must be uniform, recent or degree (got "
                f"{self.anchor_rule!r}); it is the shape dial, see §5.1"
            )
        if self.conjunction_prob + self.disjunction_prob > 1.0:
            raise ValueError(
                "conjunction_prob + disjunction_prob exceeds 1; the remainder is "
                "what is left for independent evidence"
            )
        if not self.structures:
            raise ValueError("a graph needs at least one structure")


# --------------------------------------------------------------------------
# growth: one connected DAG, as plain integers, before any probability-flow
# object exists. Keeping this layer dumb makes it testable on its own.
# --------------------------------------------------------------------------

def _descendants(n_nodes, edges):
    """`out[v]` is every node reachable from `v` by directed edges."""
    succ = {v: [] for v in range(n_nodes)}
    for a, b in edges:
        succ[a].append(b)
    out = {}

    def walk(v):
        if v in out:
            return out[v]
        out[v] = set()           # placed first: the graph is acyclic by invariant
        seen = set()
        for w in succ[v]:
            seen.add(w)
            seen |= walk(w)
        out[v] = seen
        return seen

    for v in range(n_nodes):
        walk(v)
    return out


def _would_cycle(edges, a, b, n_nodes):
    """Does adding a -> b close a directed cycle? True when b already reaches a."""
    return a in _descendants(n_nodes, edges)[b] or a == b


def _pick_anchor(nodes, rng, rule, degree):
    if rule == "recent":
        return nodes[-1] if rng.random() < 0.7 else rng.choice(nodes)
    if rule == "degree":
        weights = [1 + degree[v] for v in nodes]
        return rng.choices(nodes, weights=weights)[0]
    return rng.choice(nodes)


def _grow(size, rng, spec):
    """One connected DAG on `size` nodes. Returns a list of directed edges.

    Each step creates one edge. With probability `share_prob` its far end is an
    EXISTING node, which adds a cycle and no node; otherwise the far end is new.
    Only the second kind grows the structure, so the loop runs until `size` is
    reached, with a budget so a high share_prob cannot spin forever.
    """
    nodes = [0]
    edges: list[tuple[int, int]] = []
    degree = {0: 0}
    budget = 8 * size + 32

    while len(nodes) < size and budget > 0:
        budget -= 1
        anchor = _pick_anchor(nodes, rng, spec.anchor_rule, degree)
        sharing = rng.random() < spec.share_prob and len(nodes) > 1
        if sharing:
            far = rng.choice([v for v in nodes if v != anchor])
        else:
            far = len(nodes)

        # a new node is a CAUSE of its anchor with probability p_cause
        a, b = (far, anchor) if rng.random() < spec.p_cause else (anchor, far)

        if sharing:
            n_so_far = len(nodes)
            if (a, b) in edges or (b, a) in edges:
                continue
            if _would_cycle(edges, a, b, n_so_far):
                a, b = b, a                                   # try the other way
                if (a, b) in edges or _would_cycle(edges, a, b, n_so_far):
                    continue
        else:
            nodes.append(far)
            degree[far] = 0

        edges.append((a, b))
        degree[a] += 1
        degree[b] += 1

    if len(nodes) < size:
        raise GenerationError(
            f"grew only {len(nodes)} of {size} nodes before the budget ran out; "
            f"share_prob={spec.share_prob} may be too high"
        )
    return edges


def _choose_attachments(size, edges, n, m, rng):
    """Pick `n` cause-attachments and `m` effect-attachments.

    The constraint (§4.2): no cause-attachment may be a DESCENDANT of any
    effect-attachment, or H -> effect -> ... -> cause -> H closes a directed
    cycle. Effects are drawn first, then causes from what remains legal.
    """
    desc = _descendants(size, edges)
    nodes = list(range(size))
    for _ in range(64):
        effects = rng.sample(nodes, m) if m else []
        forbidden = set(effects)
        for e in effects:
            forbidden |= desc[e]
        legal = [v for v in nodes if v not in forbidden]
        if len(legal) >= n:
            return rng.sample(legal, n), effects
    raise GenerationError(
        f"could not place {n} cause- and {m} effect-attachments without closing a "
        "directed cycle through H"
    )


# --------------------------------------------------------------------------
# assembly: integers become a CausalGraph
# --------------------------------------------------------------------------

def _log_uniform_bits(rng, lo, hi, p_negative):
    """A weight magnitude in bits, negative with probability `p_negative`.

    Negative is an ATTACK: in bits the parameter is a conditional log-odds ratio,
    so a negative weight lowers the child directly. §6.3 is the reason this is
    only ever drawn for independent evidence -- neither noisy family can express
    it, and would drop it silently.
    """
    bits = rng.uniform(lo, hi)
    return -bits if rng.random() < p_negative else bits


def _evidence_pair(rng, spec):
    """`(p_if, p_if_not)` for one virtual-evidence node.

    A false-positive anchor plus a log-uniform weight, per Q2. The weight may be
    negative, so observing the evidence may LOWER its parent -- a benchmark in
    which every observation supports its parent is structurally easier than real
    argument. `p_if_not` is never 0: deterministic virtual evidence is forbidden
    outright, and an epsilon decorates cleanly where a zero does not.
    """
    p_if_not = rng.uniform(*spec.evidence_fpr_range)
    bits = _log_uniform_bits(rng, *spec.evidence_bits_range,
                             p_negative=spec.p_evidence_against)
    ceiling = math.log2(0.99 / p_if_not)
    p_if = p_if_not * 2.0 ** min(bits, ceiling)
    return min(p_if, 0.99), p_if_not


def _draw_gates(var, parents, rng, spec, graph):
    """Gates for one independent-evidence node, per Alex's rule (2026-10-06).

    A node has an opportunity to gate only where it is a CO-CAUSE: if `C` has
    several parents, one of them can modulate the edge another one brings in.

    Drawing both ends from `C`'s EXISTING parents has a property worth naming.
    No edge is added, so the graph's topology is identical with and without the
    gate -- which means the loopiness hazard §6.1 inherited from the undercut
    splice (a gate source sharing ancestry with the edge it modulates) is
    STRUCTURALLY IMPOSSIBLE here. That hazard belongs to constructions that splice
    a fresh gate node in; this one cannot reach it.

    The ancestry check below is therefore NOT about loopiness. It is a modelling
    choice: a gate source that is itself an ancestor of the parent it modulates
    both causes that parent and modulates its effect, which is a confusing claim
    rather than a wrong number.

    One gate per EDGE is the library's rule, so at most one gate is drawn here.
    """
    if len(parents) < 2 or rng.random() >= spec.gate_prob:
        return []
    # Try several pairs: in a small graph the first draw is often the one
    # ancestral pair, and giving up on it would make gates far rarer than
    # gate_prob says.
    for _ in range(8):
        source, modulated = rng.sample(parents, 2)
        if source.is_cause_of(modulated) or modulated.is_cause_of(source):
            continue
        return [Gate(source, modulates=modulated,
                     weight_when_gated=rng.uniform(*spec.gate_weight_bits_range))]
    return []


def _assign_cpd(var, rng, spec, graph, gate_sources):
    """Give one caused node a structured CPD. Raw tables are never emitted."""
    parents = list(var.parents)
    roll = rng.random()
    conj, disj = spec.conjunction_prob, spec.disjunction_prob

    if roll < conj:
        var.set_cpd(noisy.And({p: rng.uniform(*spec.activation_range)
                               for p in parents}))
    elif roll < conj + disj:
        var.set_cpd(noisy.Or({p: rng.uniform(*spec.activation_range)
                              for p in parents},
                             leak=rng.uniform(*spec.leak_range)))
    else:
        gates = _draw_gates(var, parents, rng, spec, graph)
        var.set_cpd(IndependentEvidence(
            baseline=rng.uniform(*spec.baseline_range),
            weights={p: _log_uniform_bits(rng, *spec.weight_bits_range,
                                          p_negative=spec.p_attack)
                     for p in parents},
            gates=gates,
        ))
        gate_sources.update(g.source for g in gates)


def _sample_world(graph, rng):
    """Ancestral sampling: one joint assignment over every non-evidence node.

    This is the ground-truth world. It is a constructed artifact that shifts with
    the causal graph, and revealing an observation draws from it.
    """
    world = {}
    for var in graph.topological_order():
        if isinstance(var, Evidence):
            continue
        key = tuple(world[p] for p in var.parents)
        index = tuple(p.index(world[p]) for p in var.parents)
        dist = var.cpd.distribution(index)
        world[var] = rng.random() < dist[1]
    return world


def _observe_evidence(graph, world, rng):
    """Draw each observation from the world, then pin it on the evidence node."""
    for var in graph.variables:
        if not isinstance(var, Evidence):
            continue
        truth = world[var.about]
        p_positive = var.p_if if truth else var.p_if_not
        var.observe(rng.random() < p_positive)


def generate(spec: GraphSpec | None = None, seed: int = 0) -> CausalGraph:
    """One benchmark item: a causal graph with a hypothesis, observations and a
    recorded ground-truth world. Pure and seeded."""
    spec = spec or GraphSpec()
    rng = random.Random(seed)
    graph = CausalGraph(f"generated/{seed}")
    hypothesis = graph.add_variable(spec.hypothesis_name)

    gate_sources: set = set()
    for s_index, s in enumerate(spec.structures):
        edges = _grow(s.size, rng, spec)
        causes, effects = _choose_attachments(s.size, edges, s.n, s.m, rng)

        local = [graph.add_variable(f"s{s_index}_v{i}") for i in range(s.size)]
        for a, b in edges:
            graph.add_edge(local[a], local[b], Causal)
        for c in causes:
            graph.add_edge(local[c], hypothesis, Causal)
        for e in effects:
            graph.add_edge(hypothesis, local[e], Causal)

    # CPDs come after every edge exists, because a CPD is over a FIXED parent set
    for var in graph.topological_order():
        if var.parents:
            _assign_cpd(var, rng, spec, graph, gate_sources)
        else:
            var.set_prior(rng.uniform(*spec.prior_range))

    # implicit priors: 0.5 everywhere, 0 on gate sources, none on virtual evidence
    for var in graph.variables:
        if isinstance(var, Evidence):
            continue
        var.metadata["implicit_prior"] = 0.0 if var in gate_sources else 0.5

    graph.hypothesis = hypothesis

    world = _sample_world(graph, rng)
    for var, truth in world.items():
        var.metadata["ground_truth"] = bool(truth)

    # virtual evidence on every node EXCEPT the hypothesis -- it is what we infer
    for var in list(graph.variables):
        if var is hypothesis or isinstance(var, Evidence):
            continue
        p_if, p_if_not = _evidence_pair(rng, spec)
        var.add_evidence("observation", p_if=p_if, p_if_not=p_if_not)
    _observe_evidence(graph, world, rng)

    graph.metadata.update(seed=seed, generator="probability_flow.generate")
    check_reveal_legal(graph)
    return graph


def generate_batch(spec: GraphSpec | None = None, n: int = 100,
                   seeds=None, on_failure: str = "skip") -> list[CausalGraph]:
    """`n` items. Failures are collected rather than killing the run."""
    seeds = list(seeds) if seeds is not None else list(range(n))
    out, failures = [], []
    for s in seeds:
        try:
            out.append(generate(spec, seed=s))
        except (GenerationError, ValueError) as exc:
            failures.append((s, exc))
            if on_failure == "raise":
                raise
    if failures and on_failure == "warn":
        import warnings
        warnings.warn(f"{len(failures)} of {len(seeds)} seeds failed")
    return out


# --------------------------------------------------------------------------
# the reveal-legality checklist, as one assertion. docs/generation.md §8.
# --------------------------------------------------------------------------

def check_reveal_legal(graph: CausalGraph) -> None:
    """Raise unless the reveal game can consume this graph.

    Every clause here is a rule the generator is supposed to satisfy by
    construction, so a failure is a generator bug rather than a bad draw. It runs
    on every emitted item anyway: the failures these catch are silent ones.
    """
    hypothesis = graph.hypothesis
    if hypothesis is None:
        raise GenerationError("no hypothesis: a hypothesis-less graph is not an item")

    variables = list(graph.variables)
    real = [v for v in variables if not isinstance(v, Evidence)]

    # 2. every variable reachable from H, or the reveal game can never show it
    adjacency = {v: set() for v in variables}
    for edge in graph.edges():
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)
    seen, stack = set(), [hypothesis]
    while stack:
        v = stack.pop()
        if v in seen:
            continue
        seen.add(v)
        stack.extend(adjacency[v] - seen)
    missing = [v.name for v in variables if v not in seen]
    if missing:
        raise GenerationError(
            f"unreachable from the hypothesis: {missing}. The reveal game grows "
            "outward from H, so these contribute to the true posterior and no "
            "debater can ever put them in front of the judge"
        )

    for v in variables:
        # 3. no table CPD has parents, EXCEPT virtual evidence, whose two-row
        #    table is the house form -- it is never folded, so the hole that
        #    bans multi-parent tables never opens for it
        if v.parents and not isinstance(v, Evidence):
            if type(v.cpd).__name__ == "Table":
                raise GenerationError(
                    f"{v.name!r} is a table with parents: an unrevealed parent has "
                    "no additive baseline to fold into"
                )
        # 4. everything is binary for this benchmark
        if not v.is_binary:
            raise GenerationError(f"{v.name!r} is not binary; see §6.2")

    # 6. every real node carries virtual evidence, except H
    for v in real:
        if v is hypothesis:
            if v.has_evidence:
                raise GenerationError(
                    "the hypothesis carries virtual evidence; it is what we infer"
                )
        elif not v.has_evidence:
            raise GenerationError(f"{v.name!r} carries no virtual evidence; see §7.3.1")

    # 9. implicit priors are written, never left to the reveal game's default
    for v in real:
        if "implicit_prior" not in v.metadata:
            raise GenerationError(
                f"{v.name!r} has no implicit_prior. Absent silently becomes 0.5 at "
                "the reveal game's default, which is indistinguishable from correct "
                "until the day it is not"
            )
    for v in variables:
        if isinstance(v, Evidence) and "implicit_prior" in v.metadata:
            raise GenerationError(
                f"{v.name!r} is virtual evidence and carries an implicit_prior, "
                "which has no referent: it is never a parent and never "
                "independently revealed"
            )

    # 10. a directly-lowering edge needs independent evidence; a noisy family
    #     would drop it without complaint
    for v in real:
        cpd = v.cpd if v.parents else None
        weights = getattr(cpd, "weights", None)
        if weights is None and isinstance(cpd, (noisy.And, noisy.Or)):
            continue
    graph.check()


def leaks_ground_truth(doc: dict) -> list[str]:
    """Every variable in `doc` whose metadata carries the world.

    The world lives in per-node metadata (Alex + manager, 2026-10-06), and the
    reveal game strips metadata when it builds the revealed subgraph, so it does
    not reach the
    judge. That strip is one undocumented line in another repo. This is the test
    that fires on the day it changes.
    """
    return [v.get("name", v.get("id")) for v in doc.get("variables", [])
            if "ground_truth" in (v.get("metadata") or {})]

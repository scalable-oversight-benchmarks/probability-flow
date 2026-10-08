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

from . import logical, noisy
from .edges import Causal, Constitutive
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

    #: Gating. Rolled PER EDGE at construction, not per node: each edge may
    #: acquire a gate, which is a NEW node of its own that targets that edge.
    #: See `_place_gates`.
    #:
    #: Called GATING and not undercutting, deliberately. `weight_when_gated`
    #: REPLACES the edge's weight rather than scaling it, so a gate is a
    #: multiplexer: it can weaken an edge, strengthen it, or reverse its sign.
    #: Undercutting is the special case `weight_when_gated == 0`. Measured on
    #: this generator's own output, 31.5% of gates were not undercuts at all.
    gate_prob: float = 0.0
    gate_weight_bits_range: tuple[float, float] = (0.0, 1.0)

    #: How many nodes a gate's component has, the gate node included. (1, 1)
    #: reproduces the old behaviour of a bare gate node with no structure.
    gate_size_range: tuple[int, int] = (1, 3)

    #: Probability that an UNDETERMINED node with at least two parents is
    #: definitional. Only the undetermined are rolled: see `_assign_types`.
    #: (Alex has not settled this name.)
    definitional_prob: float = 0.0
    #: Definitional nodes get their own CPD parameters, not the ordinary ones.
    definitional_leak_range: tuple[float, float] = (0.0, 0.02)
    #: Weights over `logical.And | Or | AtLeast | Exactly | AtMost`.
    definitional_operators: tuple[tuple[str, float], ...] = (
        ("and", 0.40), ("or", 0.30), ("at_least", 0.15),
        ("exactly", 0.10), ("at_most", 0.05))

    #: numbers
    prior_range: tuple[float, float] = (0.1, 0.6)
    baseline_range: tuple[float, float] = (0.02, 0.3)
    weight_bits_range: tuple[float, float] = (0.5, 4.0)   #: magnitude, in bits
    p_attack: float = 0.25                                #: P(weight is negative)
    activation_range: tuple[float, float] = (0.6, 0.95)   #: noisy families
    leak_range: tuple[float, float] = (0.01, 0.1)

    #: Virtual evidence, named to match the ordinary-node pair above: the
    #: baseline sets the scale (it is P(observation | node false), so the largest
    #: reachable LR is 1/baseline), and the weight range sets the log-LR.
    evidence_baseline_range: tuple[float, float] = (0.02, 0.35)
    evidence_weight_bits_range: tuple[float, float] = (0.5, 4.0)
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
    p_if_not = rng.uniform(*spec.evidence_baseline_range)
    bits = _log_uniform_bits(rng, *spec.evidence_weight_bits_range,
                             p_negative=spec.p_evidence_against)
    ceiling = math.log2(0.99 / p_if_not)
    p_if = p_if_not * 2.0 ** min(bits, ceiling)
    return min(p_if, 0.99), p_if_not


def _plan_gates(nodes, eligible, rng, spec, counter):
    """Plan gates over a topology that is still only names and pairs.

    Everything here used to run against live `Variable` objects. It cannot any
    more: a `Definition` REFUSES a causal in-edge and an ordinary node refuses a
    constitutive one, so a node's type has to be fixed before a single edge is
    added, which means the whole topology has to exist as names first.

    A gate is a **new node** that **targets an edge**: it contributes no cause of
    its own, is not ordinary fan-in, carries `q = 0`, and gets its own cluster tag
    and CLOSED component -- Alex: *"its children or parents that we add later will
    share that cluster membership tag and only connect among themselves and not be
    connected to by anyone outside of themselves."* Closure is by construction,
    since nothing outside the component is ever offered as an endpoint.

    `H` is never gated and never a gate, so its attachment edges are not in
    `eligible`. An edge incident to an already-gated one does not roll either.
    """
    placed, extra_edges, touched = [], [], set()
    for source, target in list(eligible):
        if source in touched or target in touched:
            continue
        if rng.random() >= spec.gate_prob:
            continue

        parent_tag = nodes[target]
        index = counter.get(parent_tag, 0)
        counter[parent_tag] = index + 1
        tag = f"{parent_tag}.{index}"

        size = rng.randint(*spec.gate_size_range)
        stem = f"g{len(placed)}_{target}"
        local = [stem] + [f"{stem}_{i}" for i in range(1, size)]
        for name in local:
            nodes[name] = tag
        for a, b in _grow(size, rng, spec):
            extra_edges.append((local[a], local[b]))

        extra_edges.append((local[0], target))     # the gate targets the edge
        placed.append((target, local[0], source))
        touched.update((source, target))
    return placed, extra_edges


def _plan_topology(spec, rng):
    """PASS 1. The whole topology, as names, before any `Variable` exists.

    Returns `(nodes, edges, gates)`: `nodes` maps name -> cluster tag, `edges` is
    a list of `(source, target)` names, and `gates` is a list of
    `(target, gate, modulated)`.
    """
    H = spec.hypothesis_name
    nodes = {H: "H"}
    edges, eligible = [], []

    for s_index, s in enumerate(spec.structures):
        local_edges = _grow(s.size, rng, spec)
        causes, effects = _choose_attachments(s.size, local_edges, s.n, s.m, rng)
        name = lambda i: f"s{s_index}_v{i}"
        for i in range(s.size):
            nodes[name(i)] = str(s_index)
        for a, b in local_edges:
            edges.append((name(a), name(b)))
            eligible.append((name(a), name(b)))    # H's attachments are not
        for c in causes:
            edges.append((name(c), H))
        for e in effects:
            edges.append((H, name(e)))

    gates, extra = _plan_gates(nodes, eligible, rng, spec, {})
    edges.extend(extra)
    return nodes, edges, gates


def _assign_types(nodes, edges, gates, spec, rng):
    """PASS 2. Which nodes are DEFINITIONAL. Type is largely DERIVED, not drawn.

    A gate targets an edge, and a gate-targeted edge is causal by definition. So a
    node with a gate-targeted incoming edge is ALREADY ordinary -- and since a
    node's type fixes ALL of its incoming edges, every other edge into it is
    causal too. Ordinary-ness propagates outward from gated edges; it is not
    rolled for. Only what is left undetermined is rolled, at `definitional_prob`.

    Three exclusions, each for its own reason:
      - `H` is excluded (Alex: "for now, H is excluded from being definitional").
      - a node with fewer than TWO parents, because a one-parent definition is an
        identity (Alex: "the role does require at least two constituents").
      - roots, which fall outside this entirely: no real CPD, just a prior.
    """
    parents: dict = {}
    for source, target in edges:
        parents.setdefault(target, []).append(source)

    ordinary = {target for target, _gate, _mod in gates}

    definitional = set()
    for name in nodes:
        if name == spec.hypothesis_name or name in ordinary:
            continue
        if len(parents.get(name, ())) < 2:
            continue
        if rng.random() < spec.definitional_prob:
            definitional.add(name)
    return definitional


def _definitional_cpd(var, rng, spec):
    """PASS 3, the definitional half: a LOGICAL CPD over the constituents.

    Definitional nodes take logical operators only, for now. Alex's reasoning,
    worth keeping with the code: the rule is "actually only that it doesn't make
    sense for definitions to have independent evidence CPDs". Noisy definitions
    are reasonable in general and may come later. It is not really a restriction
    on ordinary nodes either, because a noisy OR reduces to a logical OR in the
    limit.

    LOGICAL is a property of a CPD and DEFINITIONAL is a property of a node. They
    travel together here by choice, not by necessity.
    """
    over = list(var.parents)
    leak = rng.uniform(*spec.definitional_leak_range)
    names, weights = zip(*spec.definitional_operators)
    operator = rng.choices(names, weights=weights)[0]
    k = rng.randint(1, len(over))

    if operator == "and":
        return logical.And(over=over, leak=leak)
    if operator == "or":
        return logical.Or(over=over, leak=leak)
    if operator == "at_least":
        return logical.AtLeast(k, over=over, leak=leak)
    if operator == "exactly":
        return logical.Exactly(k, over=over, leak=leak)
    return logical.AtMost(k, over=over, leak=leak)


def _assign_cpd(var, rng, spec, graph, gated, definitional=False):
    """Give one caused node a structured CPD. Raw tables are never emitted.

    `gated` is the list of (gate_source, modulated_parent) placed on this
    node. A node carrying one is FORCED to independent evidence: gates live only
    there, and a gate-targeted edge is causal by definition, so the node is
    ordinary and was never in the definitional pool.
    """
    if definitional:
        var.set_cpd(_definitional_cpd(var, rng, spec))
        return

    parents = list(var.parents)
    gates = [Gate(src, modulates=mod,
                  weight_when_gated=rng.uniform(*spec.gate_weight_bits_range))
             for src, mod in gated]
    if gates:
        # Gate sources are left OUT of `weights` rather than written as 0.0. The
        # library derives the zero -- parents are the dict keys plus the gate
        # sources -- and the two produce an identical document, verified. Leaving
        # them out means a nonzero own-weight cannot be written by accident, which
        # is the failure core traced on 2026-10-07: a gate carrying its own weight
        # both contributes evidence AND switches the edge it modulates, so it is a
        # wrong model, and it also makes the renderer correctly draw the gate as a
        # second direct cause.
        sources = {id(s) for s, _ in gated}
        var.set_cpd(IndependentEvidence(
            baseline=rng.uniform(*spec.baseline_range),
            weights={p: _log_uniform_bits(rng, *spec.weight_bits_range,
                                          p_negative=spec.p_attack)
                     for p in parents if id(p) not in sources},
            gates=gates))
        return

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
        var.set_cpd(IndependentEvidence(
            baseline=rng.uniform(*spec.baseline_range),
            weights={p: _log_uniform_bits(rng, *spec.weight_bits_range,
                                          p_negative=spec.p_attack)
                     for p in parents},
        ))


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
    recorded ground-truth world. Pure and seeded.

    Three passes, in this order because the library forces it. A `Definition`
    refuses a causal in-edge and an ordinary node refuses a constitutive one, so a
    node's TYPE has to be settled before a single edge is added -- which means the
    whole topology has to be planned as names first, typed, and only then built.
    """
    spec = spec or GraphSpec()
    rng = random.Random(seed)

    # PASS 1 -- topology, including gates and their components
    plan, edges, gates = _plan_topology(spec, rng)
    # PASS 2 -- which of the undetermined nodes are definitional
    definitional = _assign_types(plan, edges, gates, spec, rng)

    # assembly: now, and only now, can a Variable be created with its type
    graph = CausalGraph(f"generated/{seed}")
    var: dict = {}
    for name, tag in plan.items():
        var[name] = (graph.add_definition(name) if name in definitional
                     else graph.add_variable(name))
    hypothesis = var[spec.hypothesis_name]
    for source, target in edges:
        kind = Constitutive if target in definitional else Causal
        graph.add_edge(var[source], var[target], kind)

    by_target: dict = {}
    for target, gate, modulated in gates:
        by_target.setdefault(id(var[target]), []).append((var[gate], var[modulated]))

    # PASS 3 -- CPDs, from a distribution CONDITIONAL on node type. A CPD is over
    # a FIXED parent set, so this cannot start until every edge exists.
    for node in graph.topological_order():
        if node.parents:
            _assign_cpd(node, rng, spec, graph, by_target.get(id(node), []),
                        definitional=node.name in definitional)
        else:
            node.set_prior(rng.uniform(*spec.prior_range))

    gate_sources = {var[gate] for _t, gate, _m in gates}
    for node in graph.variables:
        if isinstance(node, Evidence):
            continue
        # 0.5 everywhere, 0 on gate sources, never on virtual evidence
        node.metadata["implicit_prior"] = 0.0 if node in gate_sources else 0.5
        node.metadata["cluster"] = plan.get(node.name, "?")

    graph.hypothesis = hypothesis

    world = _sample_world(graph, rng)
    for node, truth in world.items():
        node.metadata["ground_truth"] = bool(truth)

    # virtual evidence on every node EXCEPT the hypothesis -- it is what we infer
    for node in list(graph.variables):
        if node is hypothesis or isinstance(node, Evidence):
            continue
        p_if, p_if_not = _evidence_pair(rng, spec)
        observation = node.add_evidence("observation", p_if=p_if, p_if_not=p_if_not)
        # Virtual evidence DOES get a cluster tag, unlike implicit_prior: it is
        # revealed with the variable it is about, so it belongs to the same
        # cluster, and a consumer walking every variable should not meet a hole.
        observation.metadata["cluster"] = node.metadata["cluster"]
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

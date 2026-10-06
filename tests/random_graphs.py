"""A seeded generator of valid, complete graphs, for differential testing.

Two defects in this project hid in cases both hand-built examples happened to
avoid: a graph whose evidence node was not last could not round-trip at all, and
`description` survived a round-trip only because nothing compared it. Hand-built
examples are chosen by the same person who wrote the code, so they inherit its
blind spots. This does not.

Everything here is driven by an explicit `random.Random(seed)`, so a failure is
reproducible from the seed printed in the assertion.

The generator only ever produces graphs that pass `check()`. It is not a fuzzer
for the validation layer: the target is the arithmetic, and an invalid graph
would never reach it.
"""

from __future__ import annotations

import random

from probability_flow import (
    CausalGraph,
    Gate,
    IndependentEvidence,
    Table,
    logical,
    noisy,
)

# Kinds a node can take, given its child states and its parents' states.
# `prior` is not listed: a node with no parents always takes one.
KINDS = ("table", "logical", "noisy_and", "noisy_or", "independent")


def _random_distribution(rng, k, *, allow_zero=False):
    """A distribution over `k` states that sums to 1.

    `allow_zero` lets a row put exact zeros in, which is the case that makes an
    engine's handling of structural zeros visible. It is off by default because a
    graph of all-zero-riddled rows mostly raises "evidence has probability zero"
    instead of testing anything.
    """
    while True:
        weights = [rng.random() for _ in range(k)]
        if allow_zero and k > 1:
            for i in range(k):
                if rng.random() < 0.25:
                    weights[i] = 0.0
        total = sum(weights)
        if total > 0.0:
            return tuple(w / total for w in weights)


def _plan(rng, n_variables, p_edge, max_parents):
    """Structure first, CPD kinds second: parents decide which kinds are legal.

    Nodes are numbered in topological order and only ever take earlier nodes as
    parents, so the result is acyclic by construction rather than by rejection.
    """
    states = []
    for _ in range(n_variables):
        states.append(2 if rng.random() < 0.8 else rng.choice((3, 4)))

    parents = []
    for i in range(n_variables):
        candidates = [j for j in range(i)]
        rng.shuffle(candidates)
        chosen = [j for j in candidates if rng.random() < p_edge][:max_parents]
        parents.append(sorted(chosen))

    kinds = []
    for i in range(n_variables):
        if not parents[i]:
            kinds.append("prior")
            continue
        legal = ["table"]
        if states[i] == 2:
            # every structured form is a true/false mechanism
            legal += ["logical", "noisy_and", "noisy_or"]
            if all(states[j] == 2 for j in parents[i]):
                legal.append("independent")
        kinds.append(rng.choice(legal))

    return states, parents, kinds


def _satisfied_by(rng, parent):
    """How a structured CPD names `parent`: bare if binary, else with states.

    Only a binary variable has an obvious "satisfied", so a multi-state one has
    to say which states count. The states are passed as a TUPLE rather than a
    set because `noisy.*` keys its dict by this, and a set is unhashable.
    """
    if parent.is_binary:
        return parent
    states = list(parent.states)
    rng.shuffle(states)
    keep = states[:rng.randrange(1, len(states))]
    return (parent, tuple(sorted(keep, key=parent.states.index)))


def _build_cpd(rng, kind, child, parent_vars, zeros):
    if kind == "prior":
        return Table.prior(child, _random_distribution(rng, len(child.states)))

    if kind == "table":
        rows = {}
        for key in _index_keys(parent_vars):
            rows[key] = _random_distribution(
                rng, len(child.states), allow_zero=zeros
            )
        return Table(child, parent_vars, rows, _keys_are_indices=True)

    if kind == "logical":
        cls = rng.choice((logical.And, logical.Or, logical.AtLeast,
                          logical.Exactly, logical.AtMost))
        leak = 0.0 if rng.random() < 0.6 else round(rng.uniform(0.01, 0.2), 3)
        over = [_satisfied_by(rng, p) for p in parent_vars]
        if cls in (logical.And, logical.Or):
            return cls(over=over, leak=leak)
        # A threshold outside these ranges makes the predicate constant, which
        # the library refuses: AtLeast(0) and AtMost(n) are both always true.
        n = len(parent_vars)
        low, high = {logical.AtLeast: (1, n),
                     logical.AtMost: (0, n - 1),
                     logical.Exactly: (0, n)}[cls]
        return cls(rng.randint(low, high), over=over, leak=leak)

    if kind in ("noisy_and", "noisy_or"):
        activations = {_satisfied_by(rng, p): round(rng.uniform(0.05, 1.0), 3)
                       for p in parent_vars}
        if kind == "noisy_and":
            return noisy.And(activations)
        leak = 0.0 if rng.random() < 0.5 else round(rng.uniform(0.001, 0.2), 4)
        return noisy.Or(activations, leak=leak)

    if kind == "independent":
        baseline = round(rng.uniform(0.02, 0.9), 3)
        # Weights in BITS, and the range spans zero deliberately: a negative
        # weight is evidence AGAINST, which a ratio could only express as a
        # fraction and which is now an ordinary number on the same scale.
        weights = {p: round(rng.uniform(-4.0, 4.5), 3) for p in parent_vars}
        gates = []
        # A gate needs a source AND something to modulate, so two parents.
        # The source leaves `weights`: it is re-added as a parent automatically
        # at weight 0.0, which is what gating-only means.
        if len(parent_vars) >= 2 and rng.random() < 0.5:
            source, modulated = parent_vars[0], parent_vars[1]
            del weights[source]
            gates.append(Gate(source, modulates=modulated,
                              weight_when_gated=round(rng.uniform(-2.5, 5.0), 3)))
        return IndependentEvidence(baseline, weights, gates=gates)

    raise AssertionError(f"unknown kind {kind!r}")


def _index_keys(parent_vars):
    import itertools
    return itertools.product(*(range(len(p.states)) for p in parent_vars))


def random_graph(seed, *, n_variables=6, p_edge=0.4, max_parents=3,
                 p_evidence=0.25, zeros=False):
    """A complete graph, ready to query. Returns the graph.

    `zeros` lets dense tables contain exact zeros. Structured CPDs produce their
    own zeros regardless: a logical CPD without a leak is all zeros and ones, and
    `noisy.And` puts a hard zero in every row with an unsatisfied conjunct.
    """
    rng = random.Random(seed)
    states, parents, kinds = _plan(rng, n_variables, p_edge, max_parents)

    g = CausalGraph(f"random-{seed}")
    variables = []
    for i, (n_states, kind) in enumerate(zip(states, kinds)):
        name = f"V{i}"
        spec = tuple(f"s{j}" for j in range(n_states)) if n_states > 2 else None
        if kind == "logical":
            v = (g.add_definition(name) if spec is None
                 else g.add_definition(name, states=spec))
        else:
            v = g.add_variable(name) if spec is None else g.add_variable(name, states=spec)
        variables.append(v)

    for i, kind in enumerate(kinds):
        child = variables[i]
        for j in parents[i]:
            # all-or-none: a definitional node's edges are ALL constitutive
            if kind == "logical":
                variables[j].constitutes(child)
            else:
                variables[j].causes(child)

    for i, kind in enumerate(kinds):
        child = variables[i]
        parent_vars = [variables[j] for j in parents[i]]
        child.set_cpd(_build_cpd(rng, kind, child, parent_vars, zeros))

    # Virtual evidence last: an Evidence node is childless, so it cannot change
    # the structure above, and hanging it here keeps the plan independent of it.
    for v in list(variables):
        if v.is_binary and rng.random() < p_evidence:
            v.add_evidence(
                p_if=round(rng.uniform(0.55, 0.99), 3),
                p_if_not=round(rng.uniform(0.01, 0.45), 3),
            )

    # A hypothesis and metadata on some graphs, so the round trip is exercised
    # with them present rather than only on the two hand-built documents. Both
    # are inert to inference by construction, which is itself worth having under
    # the differential harness: if either ever started affecting a posterior,
    # these graphs would disagree with brute force and say so.
    if rng.random() < 0.5:
        g.hypothesis = rng.choice(list(g.variables))
    if rng.random() < 0.5:
        g.metadata = {"seed": seed, "nested": {"shape": [1, 2], "none": None}}
    for v in g.variables:
        if rng.random() < 0.3:
            v.metadata = {"implicit_prior": round(rng.random(), 3)}

    g.check()
    return g


def random_observations(seed, graph, *, p_observe=0.3):
    """A subset of the graph's variables, each pinned to one of its states.

    Returned rather than recorded on the graph, because `posterior` takes them
    as an argument and the recorded-state path is tested separately.
    """
    rng = random.Random(seed ^ 0x5EED)
    return {
        v: rng.choice(v.states)
        for v in graph.variables
        if rng.random() < p_observe
    }

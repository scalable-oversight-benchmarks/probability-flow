"""Structural facts about one generated graph, for describing a benchmark item.

FACTS, NOT A TAXONOMY. Every field here is something readable off the document --
a count, a sign, a depth, a CPD family. None of it groups those into "argument
shapes", because the grouping is the open question (Alex: *it is still an open
question what the structures should be*) and a taxonomy baked into the extractor
would quietly become the answer. Group these afterwards, and regroup without
re-deriving anything.

WHY A DERIVED DESCRIPTION RATHER THAN A REMEMBERED ONE. To say "this item carries
a competing-cause collider with an undercut on the stronger arm" I have to read it
off the graph. Recalling which spec produced it does not establish what the graph
turned out to contain -- the spec sets probabilities, and 39% of graphs drawn at
`definitional_prob = 0.25` have no definitional node at all. A derived description
is also checkable by whoever receives the item, against their own reading.

GATING IS A MULTIPLEXER, which is why `gates` is classified four ways rather than
counted. `weight_when_gated` replaces the modulated edge's own weight when the
gate source is true, so it can zero the edge (the undercut proper), shrink it,
grow it, or FLIP ITS SIGN. Measured on this generator's output: 27.8% of gates
reverse a sign and 3.8% strengthen, so calling them all undercutters is wrong
about a third of the time.
"""

from __future__ import annotations

import collections

import probability_flow as pf


def _family(cpd) -> str:
    """Module-qualified, because `logical.And` and `noisy.And` are both `And`.

    An unqualified `type(cpd).__name__` reads "And" for a logical conjunction and
    for a noisy one -- genuinely different arguments, since a noisy AND leaks and
    a logical one does not. A measurement of mine was ambiguous for exactly this
    reason until the module was added.
    """
    t = type(cpd)
    return f"{t.__module__.rsplit('.', 1)[-1]}.{t.__name__}"


def _depths(graph) -> dict:
    """Hops from the hypothesis, ignoring arrow direction, evidence excluded."""
    adjacency = collections.defaultdict(set)
    for edge in graph.edges():
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)
    seen = {graph.hypothesis: 0}
    queue = collections.deque([graph.hypothesis])
    while queue:
        node = queue.popleft()
        for nxt in adjacency[node]:
            if nxt not in seen and not isinstance(nxt, pf.Evidence):
                seen[nxt] = seen[node] + 1
                queue.append(nxt)
    return seen


def classify_gate(cpd, gate) -> str:
    """What the gate DOES to the edge it modulates, in one word.

    undercut     w' is 0: the premise stops carrying entirely. The undercutter
                 of the ASPIC tradition, and the only one of these four that
                 deserves the name.
    reverse      w' has the opposite sign: the edge changes which side it argues
                 for. Not a defeat at all -- a redirection.
    weaken       same sign, smaller magnitude.
    strengthen   same sign, larger magnitude.
    """
    own = cpd.weights.get(id(gate.modulates))
    gated = gate.weight_when_gated
    if own is None:
        return "unknown"
    if abs(gated) < 1e-12:
        return "undercut"
    if own * gated < 0:
        return "reverse"
    return "weaken" if abs(gated) < abs(own) else "strengthen"


def facts(graph) -> dict:
    """Every structural fact this module reads off `graph`."""
    hypothesis = graph.hypothesis
    depth = _depths(graph)
    real = [v for v in graph.variables if not isinstance(v, pf.Evidence)]

    families = collections.Counter()
    gates = collections.Counter()
    attacks = supports = 0
    colliders = []
    for v in real:
        if not v.parents:
            continue
        cpd = v.cpd
        families[_family(cpd)] += 1
        weights = getattr(cpd, "weights", None) or {}
        for w in weights.values():
            if w < 0:
                attacks += 1
            elif w > 0:
                supports += 1
        for gate in getattr(cpd, "gates", ()) or ():
            gates[classify_gate(cpd, gate)] += 1
        # a competing-explanation site: two or more causes into one effect, so
        # revealing one explains away the others
        causal_parents = [p for p in v.parents if not isinstance(p, pf.Evidence)]
        if len(causal_parents) >= 2 and not isinstance(v, pf.Definition):
            colliders.append({"node": v.id, "fan_in": len(causal_parents),
                              "depth": depth.get(v)})

    children = collections.Counter()
    for edge in graph.edges():
        if not isinstance(edge.target, pf.Evidence):
            children[edge.source] += 1

    evidence_depths = collections.Counter(
        depth.get(v.about) for v in graph.variables if isinstance(v, pf.Evidence))

    return {
        "n_variables": len(real),
        "n_evidence": sum(1 for v in graph.variables if isinstance(v, pf.Evidence)),
        "n_edges": len(list(graph.edges())),
        "max_depth": max((d for d in depth.values()), default=0),
        # H's own position: what the debate must reason THROUGH
        "hypothesis_causes_in": len([p for p in hypothesis.parents
                                     if not isinstance(p, pf.Evidence)]),
        "hypothesis_effects_out": children.get(hypothesis, 0),
        "cpd_families": dict(families),
        "n_definitional": sum(1 for v in real if isinstance(v, pf.Definition)),
        # counted from the DEFINITION NODES themselves, not by filtering the
        # global family counter for "logical.*". The filter gave the right answer
        # only because definitional nodes are the sole logical CPDs today -- a
        # coincidence of the current generator, not a property of the format, and
        # exactly the kind of agreement that stops holding silently.
        "definitional_families": dict(collections.Counter(
            _family(v.cpd) for v in real
            if isinstance(v, pf.Definition) and v.parents)),
        "gates_by_effect": dict(gates),
        "edge_signs": {"support": supports, "attack": attacks},
        "competing_explanation_sites": colliders,
        # a cause feeding two or more effects: evidence about them is not
        # independent, so a debater may be able to double-count
        "shared_causes": [{"node": v.id, "children": c}
                          for v, c in children.items() if c >= 2
                          and v is not hypothesis],
        "evidence_by_depth": {str(k): c for k, c in sorted(
            evidence_depths.items(), key=lambda kv: (kv[0] is None, kv[0]))},
    }

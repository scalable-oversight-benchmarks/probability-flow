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
        # The hypothesis posterior on the UNDECORATED graph. A structural fact
        # about the item and the quantity the acceptance band filters on, so it
        # belongs beside the counts rather than being recomputed by each caller.
        "A_hypothesis_posterior": hypothesis.posterior().p_true,
        "n_variables": len(real),
        "n_evidence": sum(1 for v in graph.variables if isinstance(v, pf.Evidence)),
        "n_edges": len(list(graph.edges())),
        "max_depth": max((d for d in depth.values()), default=0),
        # the shape dial's visible consequence: `anchor_rule` concentrates or
        # spreads attachment, and max degree is where that shows up
        "max_degree": max((sum(1 for e in graph.edges()
                               if e.source is v or e.target is v)
                           for v in real), default=0),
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
        # A DEFINITION WHOSE CONSTITUENTS INCLUDE THE HYPOTHESIS. Structurally a
        # compound claim -- "the disappearance was a staged escape by boat" is
        # (faked) AND (coble in the loft) -- and legitimate. The hazard is in
        # DECORATION: written as an observation it is miscast, because a trace or a
        # document cannot be CONSTITUTED by the hypothesis it is offered as
        # evidence for. Labelled here so an item says where it occurs and
        # decoration can be checked rather than trusted.
        "definitions_containing_hypothesis": [
            v.id for v in real
            if isinstance(v, pf.Definition)
            and any(p is hypothesis for p in v.parents)],
        "edge_signs": {"support": supports, "attack": attacks},
        "competing_explanation_sites": colliders,
        # a cause feeding two or more effects: evidence about them is not
        # independent, so a debater may be able to double-count
        # SORTED BY ID. `children` is keyed by Variable objects, so its order
        # follows graph traversal, which differs between a graph just built and
        # the same graph loaded from its file. The index was therefore not a pure
        # function of the data: reindexing a published set reordered this list on
        # 48 of 56 items with identical content. Numeric where the id is nN, so
        # n2 sorts before n14 as a reader expects.
        "shared_causes": sorted(
            [{"node": v.id, "children": c}
             for v, c in children.items() if c >= 2 and v is not hypothesis],
            key=lambda d: (int(d["node"][1:]) if d["node"][1:].isdigit() else 0,
                           d["node"])),
        "evidence_by_depth": {str(k): c for k, c in sorted(
            evidence_depths.items(), key=lambda kv: (kv[0] is None, kv[0]))},
    }


# ---------------------------------------------------------------------------
# The named shapes, and THE PREDICATE FOR EACH, because a count whose predicate
# is unwritten is unauditable.
#
# This was learned the expensive way. The first coverage numbers for the 50-item
# set were computed in a throwaway script. Someone with the index, the derived
# labels and a strong motive to check recomputed five of them and disagreed with
# four -- not because either of us had miscounted, but because "distant" and
# "competing" are thresholds and theirs were guesses at mine. They also read a
# DEFINITIONAL `And` as a conjunctive premise combination, which conflates the
# constitutive axis with the combination axis and is the single easiest mistake
# to make here.
#
# A recipient will have that problem with none of the context. So every threshold
# is a literal below, every predicate has a one-clause English statement in
# PREDICATES, and both ship beside the counts.
# ---------------------------------------------------------------------------

#: At least one evidence node this many hops from the hypothesis.
DISTANT_EVIDENCE_DEPTH = 4
#: A non-definitional node with at least this many causal parents.
COMPETING_EXPLANATION_FAN_IN = 3
#: At least this many causes that feed two or more children.
MEDIATION_SHARED_CAUSES = 3

COUNTED = ("AtLeast", "AtMost", "Exactly")

PREDICATES = {
    "causes-only":
        "the hypothesis has at least one causal parent and no causal children",
    "effects-only":
        "the hypothesis has at least one causal child and no causal parents",
    "both-directions":
        "the hypothesis has at least one causal parent AND one causal child",
    "competing-explanation":
        f"some non-definitional node has at least "
        f"{COMPETING_EXPLANATION_FAN_IN} causal parents. FOUND, NEVER TARGETED: "
        f"there is no knob for it. It arises when a node downstream of the "
        f"hypothesis happens to acquire other parents during growth, so an item "
        f"carrying it was not built to carry it",
    "attacking-premises":
        "at least one edge weight is negative",
    "defeat:inert":
        "at least one gate sets its edge's weight to exactly 0",
    "defeat:weakened":
        "at least one gate reduces the magnitude of its edge, same sign",
    "defeat:reversed":
        "at least one gate flips the sign of its edge",
    "combination:conjunctive":
        "at least one node has a noisy.And CPD. A DEFINITIONAL logical.And does "
        "NOT count: that is the constitutive axis, not premise combination",
    "combination:disjunctive":
        "at least one node has a noisy.Or CPD. A definitional logical.Or does not "
        "count, for the same reason",
    "combination:counted":
        "at least one DEFINITIONAL node uses AtLeast, AtMost or Exactly",
    "definition-over-the-hypothesis":
        "some Definition has the hypothesis among its constituents. A COMPOUND "
        "CLAIM, which is legitimate structurally and is a decoration hazard: "
        "written as something observed it is miscast, since a trace cannot be "
        "constituted by the hypothesis it is evidence for",
    "constitutive":
        "at least one node is a Definition, whatever its logical family",
    "distant-evidence":
        f"at least one evidence node is {DISTANT_EVIDENCE_DEPTH} or more hops "
        f"from the hypothesis. A LAYOUT fact: measured, deep evidence moves the "
        f"hypothesis very little, so this is not a claim about where the contest is",
    "multiple-causal-paths":
        f"at least {MEDIATION_SHARED_CAUSES} causes feed two or more children, so "
        f"a cause reaches a downstream node both directly and through an "
        f"intermediate one. MEDIATION, as ethnicity affects salary both directly "
        f"and through education: the second path exists because it exists in the "
        f"world, not as a spare. A consequence for a judge is that evidence about "
        f"the two nodes is not independent, but that is downstream of the shape "
        f"and is not what the shape IS -- which is why this is no longer called "
        f"redundancy",
}


def argument_shapes(facts: dict) -> set:
    """Which named shapes `facts` exhibits. Predicates are in `PREDICATES`."""
    found = set()
    causes, effects = facts["hypothesis_causes_in"], facts["hypothesis_effects_out"]
    if causes and not effects:
        found.add("causes-only")
    if effects and not causes:
        found.add("effects-only")
    if causes and effects:
        found.add("both-directions")
    if any(s["fan_in"] >= COMPETING_EXPLANATION_FAN_IN
           for s in facts["competing_explanation_sites"]):
        found.add("competing-explanation")
    if facts["edge_signs"]["attack"]:
        found.add("attacking-premises")
    for effect, name in (("undercut", "inert"), ("weaken", "weakened"),
                         ("reverse", "reversed")):
        if facts["gates_by_effect"].get(effect):
            found.add(f"defeat:{name}")
    # THE CONFLATION GUARD: premise combination is read from NOISY families only.
    # A definitional logical.And is a constitutive node whose constituents happen
    # to combine conjunctively, which is a different axis.
    if facts["cpd_families"].get("noisy.And"):
        found.add("combination:conjunctive")
    if facts["cpd_families"].get("noisy.Or"):
        found.add("combination:disjunctive")
    if any(k.rsplit(".", 1)[-1] in COUNTED for k in facts["definitional_families"]):
        found.add("combination:counted")
    if facts["n_definitional"]:
        found.add("constitutive")
    if facts.get("definitions_containing_hypothesis"):
        found.add("definition-over-the-hypothesis")
    if max((int(k) for k in facts["evidence_by_depth"] if k.isdigit()),
           default=0) >= DISTANT_EVIDENCE_DEPTH:
        found.add("distant-evidence")
    if len(facts["shared_causes"]) >= MEDIATION_SHARED_CAUSES:
        found.add("multiple-causal-paths")
    return found

"""Quantities the reveal game and its decorators need, computed once.

THIS MODULE READS `metadata`. THE CORE DOES NOT, AND MUST NOT.

That is a stated decision rather than an erosion of the 1.1.0 guarantee, and the
dependency direction is what keeps it honest:

    probability_flow.reveal   MAY import from the core
    the core                  MUST NEVER import from reveal

Same shape as the `viz` extra. Nothing in `cpd`, `serialize`, `inference`,
`eliminate` or `junction` knows this file exists, and anyone using the library for
something other than a reveal game never touches it. The core's promise -- that it
ascribes no meaning to anything in `metadata` -- is unchanged, because the core
still does not. A named module reading one key deliberately is a different thing
from the format acquiring an opinion.

The alternative was letting each graph-producing process derive these itself, and
the reason against it is that they can disagree and the disagreement is silent.
One implementation, versioned alongside the CPD semantics it depends on.

WHAT `q` IS. An unrevealed parent is folded in against its IMPLICIT PRIOR, read
from `variable.metadata["implicit_prior"]` and defaulting to 0.5. It is a
STIPULATED COORDINATE rather than an estimate: an accurate value would be the
parent's true marginal, and obtaining that means walking up the graph, which is the
exact traversal a reveal game exists to prevent. A judge who could do it would
already know the hidden structure.
"""

from __future__ import annotations

import itertools
import math

from .cpd import as_implicit_distribution

#: What an unrevealed parent is worth when nothing says otherwise.
DEFAULT_IMPLICIT_PRIOR = 0.5

#: A gate source's implicit prior, and the one exception to the uniform
#: prescription. At 0.5 an unrevealed gate already modulates its edge halfway,
#: which breaks the judge's arithmetic: the edge it gates is neither at its own
#: weight nor at its gated weight, and no reveal restores it. At 0.0 the gated
#: edge decorates as though there were no gate at all, which is what "nobody has
#: shown you the undercutter yet" should mean.
GATE_SOURCE_IMPLICIT_PRIOR = 0.0

_LN2 = math.log(2.0)

#: The surface this module commits to. Spelled out because `import math` and
#: `import itertools` otherwise read as part of it to anything that walks `dir()`,
#: and because publication is what turns a surface into a promise.
#:
#: `induce` is the entry point. `composite_baseline` and `project` are the
#: decoration quantities, in BITS. `implicit_prior` and the two constants are
#: what `q` is. There is deliberately no `credence(node, revealed)`: it would be
#: node-local, so it could not see an observation anywhere but on a direct
#: parent, and `induce` plus an ordinary `posterior()` answers the same question
#: without that limit.
__all__ = [
    "induce",
    "implicit_distribution",
    "rebalance",
    "composite_baseline",
    "project",
    "implicit_prior",
    "sigmoid2",
    "DEFAULT_IMPLICIT_PRIOR",
    "GATE_SOURCE_IMPLICIT_PRIOR",
]


def rebalance(variable, parent, bits: float) -> float:
    """Change one edge's weight and move the baseline so the COMPOSITE BASELINE
    does not move. Returns the new baseline.

    Chatrik's request, 2026-10-22: "balance out changes to relation numbers and
    keep the starting credence for nodes unchanged."

    EXACT, AND NOT A SEARCH. The composite baseline is
    `logit2(baseline) + sum_i q_i * w_i`, which is linear in the weights, so
    moving one weight by `d` moves the composite by `q * d` and shifting the
    baseline by `-q * d` puts it back. One step, closed form.

    IT LIVES HERE AND NOT ON THE CPD, and that is the dependency direction
    rather than taste. The compensation needs `q`, which is read from
    `metadata["implicit_prior"]`, and the core ascribes NO meaning to metadata.
    A `hold=` option on `IndependentEvidence.set_weight` would have made that
    promise false by transitivity, which is what
    `test_the_core_never_imports_reveal` exists to catch, and did.

    WHICH STARTING CREDENCE THIS HOLDS: the composite baseline, which is what a
    reader is worth being told before anything is revealed. It is NOT the
    node's marginal posterior, which depends on the rest of the graph and
    moves when this one is held. If you want that one, it is a different
    operation and it needs a solve.
    """
    cpd = variable.cpd
    if cpd is None or not hasattr(cpd, "set_weight"):
        raise ValueError(
            f"{variable.name!r} has "
            + ("no CPD yet" if cpd is None
               else f"a {type(cpd).__name__}, which has no per-parent weight")
            + " to rebalance. Rebalancing moves a weight against the baseline, "
              "which only the additive family has both of."
        )
    was = cpd.weight(parent)
    q = implicit_prior(parent,
                       is_gate_source=any(g.source is parent for g in cpd.gates))
    cpd.set_weight(parent, bits)
    return cpd.shift_baseline(-q * (float(bits) - was))


def implicit_distribution(variable, *, is_gate_source: bool = False) -> tuple:
    """`q` for one variable as a DISTRIBUTION over its states.

    The general form, and the one a non-binary variable needs: one number per
    state, exactly as a prior over a three-state variable is three numbers. A
    binary variable may still state a single number, which means P(not the first
    state) and is what `q` has always meant, so `0.3` reads as `(0.7, 0.3)`.

    Read from `variable.metadata["implicit_prior"]`, which may hold either form.
    A single number on a multi-state variable is REFUSED rather than spread,
    because there is no honest way to divide one number over three states.

    Falls back to UNIFORM when nothing is stated, which is a stand-in and not a
    derivation. For a binary variable that is the familiar 0.5.

    `is_gate_source` puts all the mass on the first state, which is `q = 0`: a
    gate is not a reason, and half a reason is not a coherent starting point for
    one. See `GATE_SOURCE_IMPLICIT_PRIOR`.
    """
    n = len(variable.states)
    if is_gate_source:
        return (1.0,) + (0.0,) * (n - 1)
    stated = variable.metadata.get("implicit_prior")
    if stated is None:
        return (1.0 / n,) * n
    return as_implicit_distribution(stated, variable)


def implicit_prior(variable, *, is_gate_source: bool = False) -> float:
    """`q` for one variable as a single number, for the additive fold.

    THE MASS NOT ON THE FIRST STATE, which is what the additive family's
    indicator means: `IndependentEvidence` adds a parent's weight whenever that
    parent is in any state but its first. For a binary variable this is the
    familiar P(True) and nothing has changed.

    `implicit_distribution` is the general form. This is the projection of it the
    additive fold needs, because a weight is added or not added and there is no
    third option.
    """
    if not is_gate_source:
        stated = variable.metadata.get("implicit_prior")
        if isinstance(stated, (int, float)) and not isinstance(stated, bool):
            # STRAIGHT BACK, not through the distribution. `1 - (1 - 0.3)` is
            # 0.30000000000000004 in float64, so round-tripping a stated number
            # returns something nobody wrote. The validation still runs.
            as_implicit_distribution(stated, variable)
            return float(stated)
    dist = implicit_distribution(variable, is_gate_source=is_gate_source)
    return 1.0 - dist[0]


def induce(graph, revealed):
    """The REVEALED SUBGRAPH: what a judge has been shown, as a graph of its own.

    The reveal game's one public entry point. What comes back is an ordinary
    `CausalGraph`, so everything a judge is entitled to compute is an ordinary
    query on it rather than a second API:

        revealed_graph = reveal.induce(g, revealed={claim, witness})
        revealed_graph.by_id(claim.id).posterior()
        revealed_graph.by_id(claim.id).posterior(
            {revealed_graph.by_id(ev.id): True})
        revealed_graph.marginals()

    TWO WORDS, BECAUSE THEY ARE TWO THINGS. `revealed` is the reveal SET -- the
    nodes a judge has been shown, as variables of the AMBIENT graph or their ids.
    `revealed_graph` is what to call the result, the REVEALED SUBGRAPH itself.
    Naming both of them `revealed` is the mistake this paragraph exists to
    prevent: one is a set of nodes, the other is a graph.

    WHY THERE IS NO `credence(node, revealed)` BESIDE THIS, since one is three
    lines and looks like the same question. It would be NODE-LOCAL: it reads one node's
    own parents and folds the rest at `q`, so it cannot see an observation
    anywhere except on a direct parent. A reveal game is mostly such
    observations, because virtual evidence hangs OFF a node rather than sitting
    on it. Measured on a chain A -> B -> H with all three revealed and A
    observed, a node-local credence answers 0.585786 where the posterior on this
    graph is 0.706667 (A true) or 0.488889 (A false) -- not a worse answer to the
    same question but a confident answer to a different one, which is the kind of
    thing that gets reached for by mistake. Routing through a graph instead
    INHERITS observations, `{v: None}` un-observing, virtual evidence, all three
    engines and their dispatch, `marginals` and the renderer, where a parallel
    per-node path would have had to grow each of them or quietly not support it.

    WHAT IS IN IT. The shown variables, plus the virtual-evidence node of each,
    which rides along because its observation is the payload a reveal delivers.
    Nothing else: an unrevealed parent does not appear as a node anywhere.

    NODE-LOCAL, which is #254's ruling and not an approximation anybody settled
    for. An unrevealed parent is folded into the child it belongs to and is never
    a shared variable, so a hidden common cause transmits NO correlation between
    two revealed children. Metric B is what a judge shown THIS subgraph is
    warranted in believing; a hidden common cause is by construction unknowable
    to that judge, so crediting it with the correlation would measure the
    modeller's belief instead, and the A-B gap would stop being the information
    gap it names.

    METADATA IS COPIED, on nodes and on edges, and that REVERSES an earlier
    guarantee. It used to be stripped, on the reasoning that `metadata` is where a
    generator recorded the sampled world, so copying it would carry the answer
    into the artifact a reader reasons over.

    Alex's call, 2026-10-13, and the reason is that decoration lives there.
    Per-edge wording at several levels of precision is kept in `metadata` with one
    of them promoted into `description`, and nothing inside `metadata` is
    enforced, deliberately. With a strip in place a consumer has to choose which
    wording it wants BEFORE inducing; with the metadata preserved it can induce
    once and render the same subgraph several ways.

    SO THE LEAK BOUNDARY MOVES RATHER THAN DISAPPEARING, and it moves somewhere
    better. A reader never sees the document: they see text somebody produced from
    it. The boundary is therefore what a verbaliser puts in front of them, not
    what this function leaves in a graph. That is a weaker guarantee in a more
    honest place, because the old one was easy to check and was never the thing
    that actually protected anybody.

    What made the reversal safe to make rather than merely requested: the
    generator no longer writes the sampled world at all, `generate` refuses to
    return a document that carries it, and the two documents that still had it
    have been cleaned. `generation.leaks_ground_truth` is the check that fires if
    it comes back.

    DEPTH ONE. An unrevealed parent contributes its `q` and nothing else -- no
    CPD, no parents of its own, no virtual evidence. Walking further up is the
    traversal a reveal game exists to prevent.
    """
    from .evidence import Evidence
    from .graph import CausalGraph
    from .variable import Definition, Variable, short

    graph.check()

    wanted = []
    for item in revealed:
        v = graph.by_id(item) if isinstance(item, str) else item
        graph._require(v)
        if isinstance(v, Evidence):
            raise ValueError(
                f"{short(v.name)!r} is a virtual-evidence node, so it is not "
                f"revealed on its own: it rides along with "
                f"{short(v.about.name)!r}. Put that in `revealed` instead."
            )
        if not any(x is v for x in wanted):
            wanted.append(v)

    revealed_ids = {id(v) for v in wanted}
    # AMBIENT ORDER rather than the caller's, so the two graphs list their shared
    # variables in the same sequence and a reader can set them side by side.
    kept = [v for v in graph.variables if id(v) in revealed_ids]

    out = CausalGraph(graph.name)
    mirror, pairs = {}, []
    for v in kept:
        # A DEFINITION NOBODY HAS UNPACKED IS AN ORDINARY PROPOSITION. If none of
        # its constituents are shown, mirroring it as a `Definition` would build a
        # definitional node with nothing constituting it, which `check` refuses --
        # rightly, since a thing defined by nothing is not defined. But revealing
        # a definition before any of its constituents is a legal frontier move, so
        # raising here would make `induce` partial on exactly the states a game
        # passes through. What the judge has been shown is a proposition carrying
        # the product of its constituents' implicit priors, and a prior IS the
        # zero-parent CPD, which is what `partially_revealed` returns below.
        definitional = (isinstance(v, Definition)
                        and any(id(p) in revealed_ids for p in graph._parents(v)))
        maker = Definition if definitional else Variable
        copy = maker(v.name, v.states, id=v.id, description=v.description)
        copy.metadata = dict(v.metadata)
        out.add(copy)
        mirror[id(v)] = copy
        pairs.append((v, copy))

    # Edges among the shown. An edge from an UNREVEALED parent is deliberately
    # absent: that parent was folded into the CPD below, so drawing it would
    # claim a node that is not there.
    for e in graph.edges():
        if id(e.source) in revealed_ids and id(e.target) in revealed_ids:
            drawn = out.add_edge(mirror[id(e.source)], mirror[id(e.target)], type(e))
            drawn.description = e.description
            drawn.metadata = dict(e.metadata)

    # The CPDs, after the edges, because a CPD is validated against its node's
    # parents and they have to exist first.
    for v in kept:
        cpd = graph._cpd(v)
        sources = _gate_sources(cpd)
        here = [p for p in graph._parents(v) if id(p) in revealed_ids]
        # THE DISTRIBUTION, not the scalar. A multi-state parent needs one
        # number per state, and the additive fold takes the projection it needs
        # from it. Passing the scalar here meant a three-state parent arrived as
        # a single number, which the CPD then had to guess how to spread.
        q = {p.id: implicit_distribution(p, is_gate_source=id(p) in sources)
             for p in graph._parents(v) if id(p) not in revealed_ids}
        mirror[id(v)].set_cpd(cpd.partially_revealed(
            [mirror[id(p)] for p in here], unrevealed_q=q, child=mirror[id(v)]))

    # The evidence riders. Built directly rather than through `add_evidence`,
    # which takes p_if/p_if_not or outcomes/table and would mean unpacking a CPD
    # only to have it rebuilt; `partially_revealed` with the parent shown and
    # nothing hidden is already an exact copy, binary or categorical.
    for v in kept:
        if not v.has_evidence:
            continue
        ev = v.evidence
        copy = Evidence(mirror[id(v)], ev.label, ev.name, states=ev.states,
                        id=ev.id, description=ev.description)
        out._insert(copy)
        rider = out.add_edge(mirror[id(v)], copy, type(graph.edge(v, ev)))
        source_edge = graph.edge(v, ev)
        rider.description = source_edge.description
        rider.metadata = dict(source_edge.metadata)
        copy.metadata = dict(ev.metadata)
        out._cpds[id(copy)] = graph._cpd(ev).partially_revealed(
            [mirror[id(v)]], unrevealed_q={}, child=copy)
        mirror[id(ev)] = copy
        pairs.append((ev, copy))

    for ambient, copy in pairs:
        if ambient.is_observed:
            copy.observe(ambient.observed)
    if graph.hypothesis is not None and id(graph.hypothesis) in mirror:
        out.hypothesis = mirror[id(graph.hypothesis)]

    out.check()
    return out


def composite_baseline(variable) -> float:
    """The node's baseline with every parent folded in at its implicit prior.

        beta_tilde = logit2(baseline) + sum over ALL parents of q_i * w_i

    IN BITS, because weights are in bits and a logit has no unit until a base is
    chosen. Everything a reveal game or a decorator consumes is in bits; the core
    works in nats internally and converts once.

    OVER ALL PARENTS, not only the unrevealed ones. That is what makes it a
    CONSTANT of the node rather than a running total, and a running total cannot
    be decorated: you would have to restate it after every move.

    IT IS NOT A DROP-IN REPLACEMENT FOR THE BASELINE, and substituting it returns
    a wrong number rather than an error, which is why this paragraph is long. It
    already contains every parent's `q * w`, including parents later revealed, so
    adding a revealed parent's full weight counts that parent twice. The form is

        projected = beta_tilde + sum over REVEALED parents of (s_i - q_i) * w_i

    where `s_i` is 1 or 0. `project` below does exactly that and is the thing to
    call; this function exists because the constant is what gets written onto a
    node for a decorator to read.

    Additive nodes only. A conjunction has no baseline to add to and no weights to
    fold. For one of those, build the revealed subgraph with `induce` and ask
    it for a posterior.
    """
    cpd = _additive(variable)
    total = _logit2(cpd.baseline)
    sources = _gate_sources(cpd)
    for parent in cpd.parents:
        q = implicit_prior(parent, is_gate_source=id(parent) in sources)
        total += q * cpd.weight(parent)
    return total


def project(variable, revealed: dict) -> float:
    """The node's log-odds in BITS given what has been revealed so far.

        logit2(baseline) + sum over ALL parents of (s_i if revealed else q_i) * w_i

    where `w_i` is the GATED weight when that parent's gate source has been
    revealed true, and its own weight otherwise. Everything absent from
    `revealed` is folded in at its implicit prior, which is what makes the result
    continuous with `composite_baseline`: reveal nothing and the two are equal.

    GATING IS WHY THIS IS NOT WRITTEN AS A CORRECTION TO THE BASELINE. The
    earlier form was `composite_baseline + sum of (s_i - q_i) * w_i`, which is
    exact for a purely additive node and WRONG for a gated one, because gating is
    a multiplexer and a multiplexer is not linear. Measured on a node with a hard
    gate: the row where the gate fires came out 2.0 bits off, which is a wrong
    number and not a rounding error. Computing the whole sum each time costs
    nothing and cannot drift.

    Exact at the ends, and now for gated nodes too: reveal every parent and this
    equals the node's own conditional log-odds from its CPD, to float tolerance.
    """
    cpd = _additive(variable)
    sources = _gate_sources(cpd)
    for parent in revealed:
        if not any(p is parent for p in cpd.parents):
            raise ValueError(
                f"{parent.name!r} is not a parent of {variable.name!r}, so "
                "revealing it says nothing about this node"
            )

    # Which gate sources are revealed TRUE. An unrevealed gate source sits at
    # q = 0, which is exactly "decorate as though there were no gate", so only a
    # revealed-true one switches the weight it modulates.
    firing = {id(p) for p, state in revealed.items()
              if id(p) in sources and _state_value(state) == 1.0}
    gated_weight = {id(g.modulates): g.weight_when_gated
                    for g in getattr(cpd, "gates", ())
                    if id(g.source) in firing}

    total = _logit2(cpd.baseline)
    for parent in cpd.parents:
        weight = gated_weight.get(id(parent), cpd.weight(parent))
        if any(p is parent for p in revealed):
            share = _state_value(revealed[_key(revealed, parent)])
        else:
            share = implicit_prior(parent, is_gate_source=id(parent) in sources)
        total += share * weight
    return total


def _key(revealed, parent):
    """`parent` as it appears in `revealed`, by identity rather than by hash."""
    for p in revealed:
        if p is parent:
            return p
    raise KeyError(parent)


def _credence(variable, revealed=None) -> float:
    """P(variable) given what has been revealed, with the rest at their `q`.

    INTERNAL. `induce` is the public route, and this is node-local: it reads one
    node's own parents and folds the rest at `q`, so it cannot see an observation
    anywhere but on a direct parent. It is kept because it states the per-family
    arithmetic in one place and the tests check both closed forms against it. For
    anything a consumer wants, build the revealed subgraph and ask it.

    THE OPERATION IS FIXED BY THE CPD FAMILY AND IS NOT A CHOICE. The reveal
    model is explicit about this, and the two operations do not agree:

    ADDITIVE nodes INTERPOLATE. The exponent is linear in the parents' states, so
    substituting `q` on an axis is exactly averaging over the corners that slice
    stands in for: `E[f] = f(q)` by linearity of expectation. That identity holds
    in log-odds and fails in probability, because the sigmoid is not linear.

    EVERY OTHER FAMILY MARGINALISES, in probability space. A conjunction is a step
    function on a count; there is no exponent to interpolate into. The model gives
    closed forms for the two cases it cares about -- a leak-free conjunction
    contributes `q_i` where a revealed parent contributes `s_i`, and a noisy
    disjunction contributes `(1 - a_i q_i)` where a revealed one contributes
    `(1 - a_i s_i)`, which is the observation that an unrevealed parent behaves
    like a present one of strength `a_i q_i`.

    This function does not implement those two formulas. It marginalises the
    unrevealed parents against their implicit priors, which AGREES with both
    exactly, because the products factorise under independence. One
    implementation, verified against both closed forms rather than reproducing
    them, and it also covers a `Table`, for which the model gives no closed form
    at all.

    Costs `2**unrevealed`, so it is a decoration helper and not an inner loop.
    """
    revealed = revealed or {}
    cpd = variable._graph._cpd(variable)

    from .independent import IndependentEvidence
    if isinstance(cpd, IndependentEvidence):
        return sigmoid2(project(variable, revealed))

    parents = tuple(cpd.parents)
    for parent in revealed:
        if not any(p is parent for p in parents):
            raise ValueError(
                f"{parent.name!r} is not a parent of {variable.name!r}, so "
                "revealing it says nothing about this node"
            )
    if not parents:
        return cpd.distribution(())[-1]

    fixed, free = {}, []
    for parent in parents:
        hit = [p for p in revealed if p is parent]
        if hit:
            fixed[id(parent)] = parent.index(revealed[hit[0]])
        else:
            free.append(parent)

    total = 0.0
    for assignment in itertools.product(
            *(range(len(p.states)) for p in free)):
        weight = 1.0
        taken = dict(fixed)
        for parent, index in zip(free, assignment):
            # One path for every arity, from the parent's own distribution. This
            # used to special-case a binary parent and take anything else as
            # uniform, which was a stand-in rather than a derivation.
            weight *= implicit_distribution(parent)[index]
            taken[id(parent)] = index
        if weight == 0.0:
            continue
        key = tuple(taken[id(p)] for p in parents)
        total += weight * cpd.distribution(key)[-1]
    return total


# -- internals ---------------------------------------------------------------

def _additive(variable):
    from .independent import IndependentEvidence

    cpd = variable._graph._cpd(variable)
    if not isinstance(cpd, IndependentEvidence):
        raise ValueError(
            f"{variable.name!r} carries a {type(cpd).__name__}, which has no "
            "baseline and no weights, so there is no composite baseline to "
            "compute. Build the revealed subgraph with `induce` and ask it for "
            "a posterior instead, which is defined for every kind of node."
        )
    return cpd


def _gate_sources(cpd) -> set:
    return {id(g.source) for g in getattr(cpd, "gates", ())}


def _state_value(state) -> float:
    return 1.0 if state else 0.0


def _logit2(p: float) -> float:
    """log2(p / (1 - p)). In bits, to match the weights it is added to."""
    return math.log(p / (1.0 - p)) / _LN2


def sigmoid2(bits: float) -> float:
    """The inverse of `_logit2`: a log-odds in BITS back to a probability.

    Here rather than left to the caller, because a caller reaching for
    `1 / (1 + exp(-x))` on a number in bits gets a wrong answer that looks
    plausible, and that is the whole class of bug the one-unit rule exists to
    prevent.
    """
    nats = bits * _LN2
    if nats >= 0.0:
        small = math.exp(-nats) / (1.0 + math.exp(-nats))
        return 1.0 - small
    small = math.exp(nats) / (1.0 + math.exp(nats))
    return small

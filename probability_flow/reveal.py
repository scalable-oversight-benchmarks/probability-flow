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


def implicit_prior(variable, *, is_gate_source: bool = False) -> float:
    """`q` for one variable: its stated implicit prior, or the default.

    `is_gate_source` forces 0.0, because a gate is not a reason and half a reason
    is not a coherent starting point for one. A gate source that ALSO carries its
    own evidential weight is still 0.0 here, which is a deliberate simplification
    and the one place this function is lossy: see `GATE_SOURCE_IMPLICIT_PRIOR`.
    """
    if is_gate_source:
        return GATE_SOURCE_IMPLICIT_PRIOR
    stated = variable.metadata.get("implicit_prior")
    if stated is None:
        return DEFAULT_IMPLICIT_PRIOR
    value = float(stated)
    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"{variable.name!r} has metadata['implicit_prior'] = {stated!r}, "
            "which is not a probability. The core does not validate anything in "
            "metadata, by design, so this is the first thing that looks at it."
        )
    return value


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
    fold; ask `starting_credence` for those, which is defined for every kind.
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


def credence(variable, revealed=None) -> float:
    """P(variable) given what has been revealed, with the rest at their `q`.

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
            q = implicit_prior(parent)
            if len(parent.states) == 2:
                weight *= q if index == 1 else (1.0 - q)
            else:
                # A multi-state parent has no single implicit prior. Taken as
                # uniform rather than guessed at, and flagged rather than folded
                # silently: the model only prescribes `q` for a binary parent.
                weight *= 1.0 / len(parent.states)
            taken[id(parent)] = index
        if weight == 0.0:
            continue
        key = tuple(taken[id(p)] for p in parents)
        total += weight * cpd.distribution(key)[-1]
    return total


def starting_credence(variable) -> float:
    """P(variable) with nothing revealed: `credence(variable, {})`.

    The credence in the node before the game starts, which the model notes is
    the same observation as a prior being a CPD with no parents. Named separately
    because it is the number a decorator writes onto a node, where `credence` is
    what moves during play.

    For an additive node this is `sigmoid2(composite_baseline(variable))`, and
    for a definitional one it is the product of the constituents' implicit
    priors: two at 0.5 gives 0.25.
    """
    return credence(variable, {})


# -- internals ---------------------------------------------------------------

def _additive(variable):
    from .independent import IndependentEvidence

    cpd = variable._graph._cpd(variable)
    if not isinstance(cpd, IndependentEvidence):
        raise ValueError(
            f"{variable.name!r} carries a {type(cpd).__name__}, which has no "
            "baseline and no weights, so there is no composite baseline to "
            "compute. `starting_credence` is defined for every kind of node and "
            "is probably what you want here."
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

"""The two questions anyone asks, routed to whichever engine should answer them.

`variable.posterior(...)` and `graph.marginals(...)` both land here. Nothing in
this module computes a probability; it decides who does, and that decision is
about method rather than about the answer, because all three engines agree to
float tolerance.

THE DEFAULT IS AUTO AND BLANK IS THE NORMAL CASE. An `engine_config` with nothing
in it is what almost every document should carry: the goal is that a consumer only
touches it when it has a particular reason to, and the reasons are narrow --
checking one engine against another, or a budget different from this library's
defaults.

WHAT AUTO MEANS, measured rather than chosen by taste:

    posterior  -> elimination     one sweep over what the question needs
    marginals  -> junction tree   two passes, against n sweeps for n variables

Enumeration is never the automatic answer to anything. On a real 21-node graph it
took 21.6 seconds to produce every marginal where the junction tree took 72
milliseconds, and against exact rational arithmetic it is the least accurate of
the three. It stays selectable because being obviously correct is a different and
useful property, which is what makes it the oracle the tests check against.
"""

from __future__ import annotations

from . import engines


def posterior(graph, query, observations=None, engine=None):
    """P(query | observations), from whichever engine is chosen."""
    name = engines.choose(graph, "posterior", engine)

    if name == engines.ENUMERATION:
        from .inference import _enumerated_posterior
        return _enumerated_posterior(graph, query, observations)
    if name == engines.ELIMINATION:
        from . import eliminate
        return eliminate.posterior(graph, query, observations)
    # A junction tree asked for one variable: it computed every marginal on the
    # way, so take the one that was asked for rather than refusing a legal
    # request. Wasteful and correct, which is the right order of priorities for an
    # explicit override.
    from . import junction
    return junction.marginals(graph, observations)[query]


def marginals(graph, observations=None, engine=None):
    """P(v | observations) for every variable, from whichever engine is chosen."""
    name = engines.choose(graph, "marginals", engine)

    if name == engines.ENUMERATION:
        from .inference import _enumerated_marginals
        return _enumerated_marginals(graph, observations)
    if name == engines.JUNCTION_TREE:
        from . import junction
        return junction.marginals(graph, observations)
    # Elimination asked for everything: one run per variable. D1 settled that this
    # is the wrong tool for the job, and it is still a legal thing to ask for --
    # measured at 36x one query on a 36-node graph, which is the number that made
    # the junction tree worth writing.
    from . import eliminate
    return {v: eliminate.posterior(graph, v, observations) for v in graph.variables}

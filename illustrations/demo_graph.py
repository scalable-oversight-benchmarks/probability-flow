"""One small graph that carries every mark the renderer can draw.

WHY THIS EXISTS RATHER THAN A SHIPPED EXAMPLE. The documents in `examples/` are
arguments, and the figures on the drawing page are not about any argument: they
are about what a keyword does to a picture. For several of those keywords no
shipped document can show the difference at all. `speeding-camera`'s children are
LOGICAL, and a logical CPD has no per-edge weight, so `weight_scale`, `ramp` and
`annotations` would each be a pair of identical images. A panel where nothing
changes is worse than no panel, because a reader concludes the setting does
nothing.

So this graph is a fixture rather than a claim about the world, and it is built
to exercise marks rather than to be reasoned about:

    a hypothesis, drawn with a thicker border
    a DEFINITION with two constitutive parents, which also makes it conjunctive
      and so the one node carrying a family bubble
    weights in both directions, so the ramp shows a blue end and a red one
    a gated edge, whose switch travels between +0.4 and +4.8 bits
    an observed variable, which the amber border marks as told rather than inferred
    three instruments: one reporting FOR, one AGAINST, and one that has not
      reported, so all three badge states appear in a single drawing

It is roughly 6.4 by 8.6 inches with every box legible at figure size, which is
the other reason not to use a real document: the 51-variable one is 29 inches
across.
"""

from probability_flow import CausalGraph, Gate, IndependentEvidence, logical


def build() -> CausalGraph:
    g = CausalGraph("Was the package stolen?")

    def var(name, prior=None):
        v = g.add_variable(name)
        if prior is not None:
            v.set_prior(prior)
        return v

    forced = var("The lock showed tool marks", 0.30)
    nokey = var("No key was used that morning", 0.45)
    alarm = var("The alarm was in service", 0.80)
    courier = var("The courier obtained a signature", 0.50)

    # CONSTITUTED, not caused: unauthorised entry is another way of saying both
    # of these at once, which is why the arrows into it are the double line and
    # its rows are exactly 0 and 1.
    entry = g.add_definition("Entry was unauthorised")
    forced.constitutes(entry)
    nokey.constitutes(entry)
    entry.set_cpd(logical.And(over=[forced, nokey]))

    # one supporting and one undercutting weight, so both ends of the ramp appear
    stolen = var("The package was stolen")
    entry.causes(stolen)
    courier.causes(stolen)
    stolen.set_cpd(IndependentEvidence(
        baseline=0.25, weights={entry: 3.1, courier: -2.6}))
    g.hypothesis = stolen

    # a GATED edge: a dead alarm records much the same thing whatever happened,
    # so the alarm being in service sets how much the entry edge carries
    sounded = var("The alarm sounded at 06:14")
    entry.causes(sounded)
    alarm.causes(sounded)
    sounded.set_cpd(IndependentEvidence(
        baseline=0.05, weights={entry: 0.4, alarm: 0.0},
        gates=[Gate(alarm, modulates=entry, weight_when_gated=4.8)]))

    seen = var("A neighbour described a stranger")
    stolen.causes(seen)
    seen.set_cpd(IndependentEvidence(baseline=0.20, weights={stolen: 1.4}))

    empty = var("The box was found empty")
    stolen.causes(empty)
    empty.set_cpd(IndependentEvidence(baseline=0.10, weights={stolen: 2.9}))

    # all three badge states at once
    seen.add_evidence("the neighbour's statement", p_if=0.75, p_if_not=0.20)
    seen.evidence.observe(True)
    empty.add_evidence("the courier's photograph", p_if=0.70, p_if_not=0.12)
    empty.evidence.observe(False)
    courier.add_evidence("the depot's handheld log", p_if=0.80, p_if_not=0.25)

    alarm.observe(True)
    return g

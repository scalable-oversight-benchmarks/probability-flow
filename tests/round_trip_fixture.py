"""One graph that exercises every feature the serialiser has to carry.

WHY THIS IS A FIXTURE AND NOT A SHIPPED EXAMPLE. The round-trip tests used to run
against `examples/spare-key-example.json`, on the argument that "the document Alex
reads is the document that is verified". That coupled two unrelated jobs, and both
suffered for it. A teaching example wants to be short and legible; a serialisation
fixture wants every awkward case in one place. The example accumulated features it
did not need in order to keep the tests covered, and the tests silently depended on
whatever the example happened to contain -- so `(9, 13, 17)` was load-bearing and
nothing said so.

They are separate now. `examples/speeding-camera.json` is the worked document, and
tests about the DELIVERABLE still read it. This builds the awkward cases, and the
node names say which feature each one is for, so a failure names the feature
instead of a story.

It also fixes the defect that got the old example deleted (#30): that graph shipped
as TWO components, with six of its fourteen nodes in a second component joined by
no edge, so revealing all six moved the hypothesis by 1e-16. The comment in the
builder declined to add the missing edge because the file was an artifact other
people held. Nobody holds this one, so it is one connected graph.

Covered here, and nowhere else in one artifact: multi-state string states, numeric
states, a multi-parent table with declared parent order, a definitional node with
an `exactly` operator, additive CPDs with and without a gate, HARD gating at
exactly 0.0 bits, a directly observed ordinary variable, and a categorical
virtual-evidence channel with three outcomes.
"""

from math import log2

import probability_flow
from probability_flow import (
    CPT,
    CausalGraph,
    Gate,
    IndependentEvidence,
    logical,
)


def build() -> CausalGraph:
    g = CausalGraph("Every feature the serialiser has to carry")
    g.produced_by = {
        "library": f"probability-flow {probability_flow.__version__}",
        "generator": "tests/round_trip_fixture.py",
        "seed": 20261012,
    }

    def var(name, description, states=(False, True), prior=None):
        """Priors are authored as EXPLICIT DISTRIBUTIONS, never as one number.

        A single number makes the library compute the complement, and `1 - 0.7`
        genuinely is `0.30000000000000004` in float64, so the document would carry
        an artifact of the subtraction rather than a number anyone wrote.
        """
        v = g.add_variable(name, states)
        v.description = description
        if prior is not None:
            if isinstance(prior, (int, float)):
                raise TypeError(
                    f"{name!r}: author the full distribution, e.g. (0.3, 0.7), "
                    "not a single number. See the docstring."
                )
            v.set_prior(prior)
        return v

    # -- two plain binary causes, for the definitional node to be over ------
    first = var("A binary cause", "Two states, the default pair, and a prior "
                "authored as a full distribution.", prior=(0.3, 0.7))
    second = var("Another binary cause", "The second constituent, so `exactly` "
                 "has a `k` that is neither 0 nor n.", prior=(0.6, 0.4))

    # -- states that are NOT booleans --------------------------------------
    category = var("A cause with string states",
                   "Three states that are strings. They are referenced by value "
                   "and never by position, which is what this one checks.",
                   states=("clear", "rain", "storm"), prior=(0.55, 0.35, 0.10))
    numeric = var("A cause with numeric states",
                  "Three states that are integers. A document that round-trips "
                  "them as strings would still load, and would be wrong.",
                  states=(9, 13, 17), prior=(0.2, 0.5, 0.3))

    # -- a multi-parent CPT with DECLARED parent order ---------------------
    tabulated = var("A child with a multi-parent table",
                    "Its CPD names its causes, so the emitted parent order is a "
                    "fact about the document rather than about insertion order.")
    category.causes(tabulated)
    numeric.causes(tabulated)
    tabulated.set_cpd(CPT(causes=[category, numeric], table=[
        [0.20, 0.45, 0.60],      # clear
        [0.10, 0.25, 0.35],      # rain
        [0.05, 0.10, 0.15],      # storm
    ]))

    # -- a DEFINITIONAL node, with an operator rather than a table ---------
    defined = g.add_definition("Exactly one binary cause holds")
    defined.description = (
        "True when precisely one of the two binary causes holds. It is not "
        "caused by them, it is another way of saying what they are doing, which "
        "is why the arrows into it are constitutive."
    )
    first.constitutes(defined)
    second.constitutes(defined)
    # An operator, not eight rows: the document then carries
    # `"operator": "exactly", "k": 1`, so a consumer reads the node's KIND
    # instead of inferring it from rows in order to put it into English.
    defined.set_cpd(logical.Exactly(1, over=[first, second]))

    # -- a gate source, and HARD gating at exactly 0.0 bits ----------------
    gate_source = var("A gate source",
                      "Revealing this replaces the weight of the edge it "
                      "modulates. At 0.0 bits that edge stops counting at all, "
                      "which is the undercutting case.", prior=(0.7, 0.3))
    gated = var("A child whose edge is hard gated",
                "Carries the one case a non-zero gate weight cannot stand in "
                "for: `weight_when_gated` of exactly 0.0.")
    first.causes(gated)
    gate_source.causes(gated)
    gated.set_cpd(IndependentEvidence(
        baseline=0.10,
        weights={first: log2(8.0)},
        gates=[Gate(gate_source, modulates=first, weight_when_gated=0.0)],
    ))

    # -- an additive child with NO gate, and the hypothesis ----------------
    #
    # ONE COMPONENT. `gated` feeds this, which is the edge the old example
    # declined to add and the reason it shipped disconnected.
    additive = var("An additive child with no gate",
                   "Weights in BITS. Authored as odds ratios of 6.0 and 3.5 and "
                   "converted here, so the document carries numbers somebody "
                   "chose rather than round bit values.")
    defined.causes(additive)
    tabulated.causes(additive)
    gated.causes(additive)
    additive.set_cpd(IndependentEvidence(
        baseline=0.02,
        weights={defined: log2(6.0), tabulated: log2(3.5), gated: log2(2.0)},
    ))

    # -- a directly observed ordinary variable -----------------------------
    category.observe("rain")

    # -- a CATEGORICAL virtual-evidence channel, observed ------------------
    assay = additive.add_evidence(
        "assay",
        outcomes=("negative", "inconclusive", "positive"),
        table=[(0.80, 0.15, 0.05),      # the node is false
               (0.20, 0.25, 0.55)],     # the node is true
    )
    assay.description = (
        "Three outcomes rather than two, so a channel that can come back "
        "inconclusive is covered. Binary p_if/p_if_not cannot express it."
    )
    assay.observe("positive")

    g.hypothesis = additive
    return g

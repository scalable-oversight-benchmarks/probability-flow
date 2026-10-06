"""The worked interchange example: did Dara take the spare key?

A coherent story, because decorating these is the consumer's job. Exercises
every feature of the format in one document EXCEPT the `definition` CPD, which
postdates this example -- the definitional node here is an explicit table, which
stays legal. See "Specified but NOT EMITTED" in docs/causal-graph-format.md.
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
    g = CausalGraph("Did someone take the spare key?")
    g.produced_by = {
        "library": f"probability-flow {probability_flow.__version__}",
        "generator": "examples/build_example.py",
        "seed": 20260923,
    }

    def var(name, description, states=(False, True), prior=None):
        """Priors are authored as EXPLICIT DISTRIBUTIONS, never as one number.

        A single number makes the library compute the complement, and `1 - 0.7`
        genuinely is `0.30000000000000004` in float64 -- so the document would
        carry an artifact of the subtraction rather than a number anyone wrote.
        Rounding on emit would be worse: it would make the emitted value differ
        from the stored one and put a lie in a stored-as-written document.
        """
        v = g.add_variable(name, states)
        v.description = description
        if prior is not None:
            if isinstance(prior, (int, float)):
                raise TypeError(
                    f"{name!r}: author the full distribution, e.g. (0.3, 0.7), "
                    "not a single number -- see the docstring"
                )
            v.set_prior(prior)
        return v

    # -- who had the opportunity ------------------------------------------
    dara = var("Dara was in the house",
               "Dara is the lodger. She has a key to the front door but not to "
               "the drawer, and she was expected back that afternoon.", prior=(0.3, 0.7))
    ines = var("Ines was in the house",
               "Ines is the neighbour who waters the plants. She lets herself in "
               "when the family is away and has done so for years.", prior=(0.6, 0.4))

    # -- a CATEGORICAL variable and a NUMERIC-STATE variable ---------------
    weather = var("Weather that afternoon",
                  "Recorded by the station two streets away. Heavy rain keeps "
                  "people indoors and makes the side door swell shut.",
                  states=("clear", "rain", "storm"), prior=(0.55, 0.35, 0.10))
    hour = var("Hour the drawer was last seen shut",
               "The last time anyone remembers the drawer closed, to the nearest "
               "hour on a 24-hour clock.",
               states=(9, 13, 17), prior=(0.2, 0.5, 0.3))

    # -- a MULTI-PARENT CPT with declared parent order ---------------------
    unlocked = var("The side door was unlocked",
                   "Whether the side door was left unlocked, which is how anyone "
                   "without a drawer key would have got to the drawer at all.")
    weather.causes(unlocked)
    hour.causes(unlocked)
    unlocked.set_cpd(CPT(causes=[weather, hour], table=[
        [0.20, 0.45, 0.60],      # clear
        [0.10, 0.25, 0.35],      # rain
        [0.05, 0.10, 0.15],      # storm
    ]))

    # -- a DEFINITIONAL node, TYPE TAGGED -----------------------------------
    exactly_one = g.add_definition("Exactly one person was in the house")
    exactly_one.description = (
        "True when precisely one of Dara or Ines was present. This is not a "
        "cause of anything -- it is another way of saying what the two of them "
        "were doing, which is why the arrows into it are constitutive."
    )
    dara.constitutes(exactly_one)
    ines.constitutes(exactly_one)
    # A logical CPD, not a hand-written table. Same numbers, but the document
    # then carries `"operator": "exactly", "k": 1` -- so a consumer reads the
    # node's KIND instead of inferring it from eight rows in order to word it.
    exactly_one.set_cpd(logical.Exactly(1, over=[dara, ines]))

    # -- INDEPENDENT_EVIDENCE WITHOUT a gate -------------------------------
    taken = var("The key was taken from the drawer",
                "The spare key is gone from the drawer where it is always kept. "
                "Someone had to be inside, and the drawer had to be reachable.")
    exactly_one.causes(taken)
    unlocked.causes(taken)
    # Weights are in BITS. These were authored as odds ratios before the unit
    # changed -- 6.0 and 3.5 -- and are converted here rather than replaced with
    # round bit values, so the document still carries the numbers somebody chose.
    taken.set_cpd(IndependentEvidence(baseline=0.02,
        weights={exactly_one: log2(6.0), unlocked: log2(3.5)},
    ))

    # -- INDEPENDENT_EVIDENCE WITH a gate ----------------------------------
    dara_says = var("Dara says the drawer was already open",
                    "Dara's account, given the evening it was noticed. It "
                    "supports the drawer having been reachable by someone else.",
                    prior=(0.55, 0.45))
    dara_owes = var("Dara owes the family money",
                    "Dara is behind on rent. If so, her account of the drawer is "
                    "not worth much -- she has a reason to point elsewhere.",
                    prior=(0.80, 0.20))
    drawer_open = var("The drawer was open before anyone arrived",
                      "Whether the drawer was already open, independently of who "
                      "came in. This is what Dara's account is evidence about.")
    dara_says.causes(drawer_open)
    dara_owes.causes(drawer_open)

    # -- THE INTERPOSE-A-NODE IDIOM ----------------------------------------
    # Ines's account also bears on the drawer, and it has its OWN undercutter.
    # Two undercutters cannot sit on one node, so Ines's account gets its own
    # node carrying its own gate, and that node feeds the conclusion.
    ines_says = var("Ines says the drawer was open when she arrived",
                    "Ines's account. She is not accused of anything and has no "
                    "stake, unless her eyesight is the issue.", prior=(0.5, 0.5))
    ines_eyesight = var("Ines's eyesight is poor",
                        "Ines has been struggling to read labels for some months. "
                        "If so, she may not have seen the drawer's state clearly.",
                        prior=(0.7, 0.3))
    ines_account = var("Ines's account supports an open drawer",
                       "THE INTERPOSE-A-NODE IDIOM: this node exists so that "
                       "Ines's undercutter has somewhere to attach. Without it, "
                       "two undercutters would need to sit on one conclusion, "
                       "which one gate per node does not allow.")
    ines_says.causes(ines_account)
    ines_eyesight.causes(ines_account)
    ines_account.set_cpd(IndependentEvidence(baseline=0.10,
        weights={ines_says: log2(8.0)},
        # hard gating is 0.0 bits exactly, where it used to be a ratio of 1.0
        gates=[Gate(ines_eyesight, modulates=ines_says, weight_when_gated=0.0)],
    ))
    # drawer_open's structure is complete only now, so its CPD is written once
    # over all three parents. Structure before parameters.
    ines_account.causes(drawer_open)
    drawer_open.set_cpd(IndependentEvidence(baseline=0.15,
        weights={dara_says: log2(9.0), ines_account: log2(5.0)},
        gates=[Gate(dara_owes, modulates=dara_says, weight_when_gated=0.0)],
    ))

    # -- a directly OBSERVED ordinary variable -----------------------------
    weather.observe("rain")

    # -- a CATEGORICAL evidence node ---------------------------------------
    assay = taken.add_evidence(
        "locksmith",
        outcomes=("no marks", "inconclusive", "fresh scratches"),
        table=[(0.80, 0.15, 0.05),      # key not taken
               (0.20, 0.25, 0.55)],     # key taken
    )
    assay.description = (
        "A locksmith examined the drawer lock the following week. Fresh "
        "scratches suggest it was worked at; no marks suggest it was opened "
        "with a key or not at all."
    )
    assay.observe("fresh scratches")

    # The question the document's own name asks: "Did someone take the spare
    # key?". Declaring it makes a fact about this file checkable that was
    # previously only inferable from the title.
    #
    # It also settles which half of the graph the document is about, and that
    # answer is uncomfortable: `taken` sits in a component of 8, and the OTHER
    # six nodes -- both witnesses and both pieces of impeachment material -- are
    # in a second component with no edge between them. Revealing all six moves
    # this hypothesis by 1e-16. See #30; not fixed here, because adding the
    # missing edge is a modelling decision and this file is an artifact other
    # people hold.
    g.hypothesis = taken
    return g


if __name__ == "__main__":
    import pathlib

    from probability_flow import CausalGraph

    # Emit the CANONICAL form -- the fixed point of a round-trip -- so that
    # reading the shipped file and writing it back is a textual no-op. Without
    # this the first thing a consumer does produces a different file and looks
    # like a bug. Verified to stabilise in one pass.
    pathlib.Path(__file__).with_name("spare-key-example.json").write_text(
        CausalGraph.from_json(build().to_json()).to_json()
    )

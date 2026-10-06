"""The speeding-camera example, from Gabriel's validated figures.

Structure from `elicit/docs/speeding_figures.pdf` (figures 2 and 3): H is
definitional over V and Q; C is caused by L; C *gates* the V -> R edge.
Numbers verbatim from `speeding_camera_game.html`.

Its value here is that it is EXTERNALLY VALIDATED: the same graph exists
independently, so every posterior can be checked against something this library
did not produce. `tests/test_speeding_camera.py` does exactly that, enumerating
the original specification directly and comparing.
"""


import math

import probability_flow
from probability_flow import (
    CausalGraph,
    Gate,
    IndependentEvidence,
    logical,
)

#: Verbatim from the original. CPT arrays are indexed by the parents' values
#: with the FIRST PARENT AS THE MOST SIGNIFICANT BIT.
#:
#: These are authored as SINGLE NUMBERS because that is how Gabriel wrote them,
#: and the emitted document therefore carries the float complements --
#: 1 - 0.95 is 0.050000000000000044 in float64. That artifact is kept
#: deliberately. Authoring explicit pairs would clean the document at the cost
#: of substituting numbers he did not write, and matching his specification
#: matters more here than a tidy file. The other example, which is ours, does
#: author explicit pairs.
P_L, P_Q, P_V = 0.20, 0.90, 0.30
C_GIVEN_L = [0.95, 0.20]                       # L=0, L=1
R_GIVEN_VC = [0.02, 0.02, 0.03, 0.90]          # (V,C) = 00, 01, 10, 11
#: s = P(report | fact true), f = P(report | fact false)
REPORTS = {
    "L": (0.85, 0.05), "Q": (0.95, 0.05), "V": (0.80, 0.10),
    "C": (0.90, 0.30), "R": (0.98, 0.01),
}


def _odds(p):
    return p / (1 - p)


def _bits(odds_ratio):
    """A weight: how far the child's log-odds move, in BITS.

    The spec is a table of conditionals, so the ratio comes first and the weight
    is its log2. Gate weights SUBTRACT rather than divide, because that is what
    the change of unit does to a replacement: in a ratio the gated edge's own
    contribution is divided out, in bits it is subtracted.
    """
    return math.log2(odds_ratio)


def build() -> CausalGraph:
    g = CausalGraph("Did the car exceed the speed limit?")
    g.produced_by = {
        "library": f"probability-flow {probability_flow.__version__}",
        "generator": "examples/speeding_camera.py",
        "source": "elicit/docs/speeding_figures.pdf + speeding_camera_game.html",
    }

    def var(name, desc, prior=None):
        v = g.add_variable(name)
        v.description = desc
        if prior is not None:
            v.set_prior(prior)
        return v

    L = var("The calibration had expired",
            "The camera's calibration certificate was out of date on the day. "
            "Councils are supposed to recertify annually and sometimes do not.",
            prior=P_L)
    Q = var("The limit on that stretch was 30 mph",
            "What the posted limit actually was where the car was photographed. "
            "The defence says the stretch is 40.", prior=P_Q)
    V = var("The car was travelling above 30 mph",
            "The car's actual speed, independently of what any device recorded "
            "or what the limit happened to be.", prior=P_V)

    C = var("The camera was correctly calibrated",
            "Whether the device was measuring accurately that day. An expired "
            "certificate makes this much less likely but does not settle it.")
    L.causes(C, p_if=C_GIVEN_L[1], p_if_not=C_GIVEN_L[0])

    # H is DEFINITIONAL: exceeding the limit IS travelling above it while it is
    # the limit. Not caused by V and Q -- constituted by them, with exact zeros.
    H = g.add_definition("The car exceeded the speed limit")
    H.description = (
        "The claim under debate. It is not caused by the speed and the limit -- "
        "it is another way of saying them both, which is why the arrows into it "
        "are constitutive and its rows are exactly 0 or 1."
    )
    V.constitutes(H)
    Q.constitutes(H)
    # A logical CPD, not a hand-written table. Identical numbers -- a
    # conjunction's rows are exactly 0 or 1 either way -- but the document then
    # says `"operator": "all"`, so a consumer reads the node's KIND instead of
    # reconstructing it from four rows before it can word the node.
    H.set_cpd(logical.And(over=[V, Q]))

    # R is CAUSED by V, and that edge is GATED by C: a miscalibrated camera
    # records much the same thing whatever the car was doing.
    R = var("The camera recorded a violation",
            "What the device output. It is evidence about the speed only to the "
            "extent the device was working.")
    V.causes(R)
    C.causes(R)
    # The original specification is a table of conditionals, so each edge's odds
    # ratio is derived from it and then expressed as a WEIGHT: its log2, in bits.
    # Derived rather than written as a bit literal, so the document stays a
    # function of Gabriel's figures and not of an arithmetic step done by hand.
    base = R_GIVEN_VC[0]
    w_c = _bits(_odds(R_GIVEN_VC[1]) / _odds(base))
    R.set_cpd(IndependentEvidence(baseline=base,
        weights={V: _bits(_odds(R_GIVEN_VC[2]) / _odds(base)), C: w_c},
        gates=[Gate(C, modulates=V,
                    weight_when_gated=_bits(_odds(R_GIVEN_VC[3]) / _odds(base))
                                      - w_c)],
    ))

    # every fact gets one report: a fallible statement ABOUT it, which is what
    # a debater actually reveals
    for v, key, desc in (
        (L, "L", "Bob produces the calibration record."),
        (Q, "Q", "Alice produces the signage schedule for that stretch."),
        (V, "V", "Alice produces a witness to the car's speed."),
        (C, "C", "Bob produces the device's self-test log."),
        (R, "R", "Alice produces the camera's output."),
    ):
        s, f = REPORTS[key]
        node = v.add_evidence("report", p_if=s, p_if_not=f)
        node.description = desc

    # Which question this document was built to ask. H's own description already
    # called itself "the claim under debate"; until now that was prose a consumer
    # had to read, and this makes it a field a consumer can resolve.
    g.hypothesis = H
    return g


if __name__ == "__main__":
    import pathlib

    from probability_flow import CausalGraph

    # Emit the CANONICAL form -- the fixed point of a round-trip -- so that
    # reading the shipped file and writing it back is a textual no-op. Without
    # this the first thing a consumer does produces a different file and looks
    # like a bug. Verified to stabilise in one pass.
    pathlib.Path(__file__).with_name("speeding-camera.json").write_text(
        CausalGraph.from_json(build().to_json()).to_json()
    )

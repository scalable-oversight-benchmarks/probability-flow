"""probability-flow: discrete causal graphs and exact inference.

    from probability_flow import CausalGraph, CPT

    g = CausalGraph("alarm")
    burglary = g.add_variable("Burglary")
    quake    = g.add_variable("Earthquake")
    alarm    = g.add_variable("Alarm")

    burglary.causes(alarm)               # an edge means cause -> effect
    quake.causes(alarm)

    burglary.set_prior(0.001)            # priors only on uncaused variables
    quake.set_prior(0.002)

    alarm.set_cpd(CPT()                  # P(Alarm | Burglary, Earthquake)
        .when({burglary: True,  quake: True },  0.950)
        .when({burglary: True,  quake: False},  0.940)
        .when({burglary: False, quake: True },  0.290)
        .otherwise(0.001))

    burglary.posterior({alarm: True}).p_true

The variable you ask about is an argument to `posterior`, not a property of the
graph: being "the hypothesis" is a fact about the question, not about the causal
structure.
"""

from .cpd import CPD, CPT, Table
from .definition import (
    AllOf,
    AnyOf,
    AtLeast,
    AtMost,
    Definition,
    Exactly,
)
from .edges import Causal, Constitutive, Edge
from .evidence import Evidence
from .graph import CausalGraph
from .independent import Gate, IndependentEvidence
from .inference import Distribution, marginals, posterior
from .noisy import NoisyAnd, NoisyOr
from .serialize import FORMAT, VERSION, from_json, to_json
from .variable import BINARY, Definitional, Variable
from .viz import render, to_text

__version__ = "1.0.0.dev0"

__all__ = [
    "__version__",
    "CausalGraph",
    "Variable",
    "Definitional",
    "Edge",
    "Causal",
    "Constitutive",
    "BINARY",
    "CPD",
    "CPT",
    "Table",
    "Definition",
    "AllOf",
    "AnyOf",
    "AtLeast",
    "AtMost",
    "Exactly",
    "AllOf",
    "AnyOf",
    "AtLeast",
    "AtMost",
    "Exactly",
    "IndependentEvidence",
    "NoisyAnd",
    "NoisyOr",
    "Gate",
    "Evidence",
    "posterior",
    "marginals",
    "Distribution",
    "to_json",
    "from_json",
    "FORMAT",
    "VERSION",
    "render",
    "to_text",
]

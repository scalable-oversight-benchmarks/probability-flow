"""probability-flow -- discrete causal graphs and exact inference.

    from probability_flow import CausalGraph

    g = CausalGraph("alarm")
    burglary = g.add_variable("Burglary")
    quake    = g.add_variable("Earthquake")
    alarm    = g.add_variable("Alarm")

    g.add_edge(burglary, alarm)          # cause -> effect
    g.add_edge(quake, alarm)

    g.set_prior(burglary, 0.001)         # priors only on uncaused variables
    g.set_prior(quake, 0.002)
    g.set_cpd(alarm, {                   # P(Alarm | Burglary, Earthquake)
        ("false", "false"): 0.001,
        ("false", "true"):  0.290,
        ("true",  "false"): 0.940,
        ("true",  "true"):  0.950,
    })

    posterior(g, burglary, evidence={alarm: True}).p_true

The variable you ask about is an argument to `posterior`, not a property of the
graph: being "the hypothesis" is a fact about the question, not about the causal
structure.
"""

from .cpd import CPD, Table
from .graph import CausalGraph
from .inference import Distribution, marginals, posterior
from .variable import BINARY, Variable
from .viz import render, to_text

__version__ = "1.0.0.dev0"

__all__ = [
    "__version__",
    "CausalGraph",
    "Variable",
    "BINARY",
    "CPD",
    "Table",
    "posterior",
    "marginals",
    "Distribution",
    "render",
    "to_text",
]

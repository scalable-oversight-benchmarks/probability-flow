"""probability_flow: a from-scratch, modular discrete Bayesian-network library.

The design is in `docs/SPEC.md`; settled choices in `docs/DECISIONS.md` and
milestones in `docs/ROADMAP.md`. The public API currently lives in
`probability_flow.core` and is re-exported here for convenience:

    from probability_flow import Node, ExactSolver
"""
from importlib.metadata import PackageNotFoundError, version

from .core import (
    CPD,
    BayesianNetwork,
    CompiledCPD,
    CorrelatedEvidenceCPD,
    ExactSolver,
    IndependentEvidenceCPD,
    JunctionTreeSolver,
    LoopySolver,
    MaskedQuery,
    Node,
    NoisyAndCPD,
    NoisyOrCPD,
    PendingWeightError,
    TabularCPD,
    TreewidthError,
)

try:
    __version__ = version("probability-flow")
except PackageNotFoundError:  # running from a source checkout, not installed
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    "Node",
    "BayesianNetwork",
    "CompiledCPD",
    "ExactSolver",
    "LoopySolver",
    "JunctionTreeSolver",
    "TreewidthError",
    "MaskedQuery",
    "CPD",
    "TabularCPD",
    "IndependentEvidenceCPD",
    "CorrelatedEvidenceCPD",
    "NoisyOrCPD",
    "NoisyAndCPD",
    "PendingWeightError",
]

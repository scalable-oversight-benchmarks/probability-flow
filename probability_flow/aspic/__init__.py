"""probability_flow.aspic: the ASPIC argument-compilation layer.

The first of several planned domain wrappers (legal, medical, AI-safety) over the
pure-BN `core`. Build an argument out of premises, conclusions, and attacks, then
`compile()` the target to an ordinary `BayesianNetwork`. See `docs/aspic.md`.

    from probability_flow.aspic import Premise, Axiom, Conclusion
"""
from .argument import ArgumentWarning, Axiom, Conclusion, Premise
from .generate import (
    ArgumentGenerator,
    BatchParams,
    DifficultyTargets,
    StructuralParams,
    assign_strict_edges,
    generate,
    generate_batch,
    relabel_undermines,
)
from .handle import Argument

__all__ = [
    "Premise", "Axiom", "Conclusion", "ArgumentWarning", "Argument",
    "ArgumentGenerator", "StructuralParams", "DifficultyTargets", "generate",
    "BatchParams", "generate_batch", "relabel_undermines", "assign_strict_edges",
]

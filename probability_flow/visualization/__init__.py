"""Render a network as a graph image with matplotlib.

`render(bn)` draws a compiled `BayesianNetwork` with an in-house layered layout
(root at the bottom, growing upward). matplotlib is imported lazily, only when you
draw, so importing `probability_flow` never pulls it in. The ASPIC layer adds an
argument-level renderer in `probability_flow.aspic.visualization`; both share
`draw_layered` and `style` from here.
"""
from .image import draw_layered, marginals, render

__all__ = ["render", "marginals", "draw_layered"]

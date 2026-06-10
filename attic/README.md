# Attic — stashed for future reference

Not part of the package. Frozen, not maintained.

- `dot.py`, `mermaid.py` — dependency-free text emitters that turned a compiled
  `BayesianNetwork` into Graphviz DOT / Mermaid graph descriptions. Cut from
  `probability_flow.visualization` to keep the surface focused on matplotlib
  rendering. They predate the node-style refactor, so reviving them needs an
  update to `visualization/style.py`'s `node_style` (which dropped the
  `graphviz`/`kind` keys these relied on).

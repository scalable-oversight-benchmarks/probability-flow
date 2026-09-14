# probability-flow

Discrete **causal graphs** and exact inference.

This is the `v1` rewrite. It shares a repository with the 0.x line but no code:
the ASPIC argumentation layer, the argument generator, the belief-propagation
solvers and the metrics package are all gone from this branch. The 0.x tree is
still on `main` if you want to refer back to it.

## The milestone

Define a causal graph, observe some variables, and ask for a posterior.

```python
from probability_flow import CausalGraph, posterior, render, to_text

g = CausalGraph("alarm")

burglary = g.add_variable("Burglary")
quake    = g.add_variable("Earthquake")
alarm    = g.add_variable("Alarm")

g.add_edge(burglary, alarm)          # an edge means cause -> effect
g.add_edge(quake, alarm)

g.set_prior(burglary, 0.001)         # priors: uncaused variables only
g.set_prior(quake, 0.002)

g.set_cpd(alarm, {                   # P(Alarm | Burglary, Earthquake)
    ("false", "false"): 0.001,
    ("false", "true"):  0.290,
    ("true",  "false"): 0.940,
    ("true",  "true"):  0.950,
})

posterior(g, burglary, {alarm: True}).p_true    # 0.3736
```

`to_text(g)` prints the structure, every CPD row and the current beliefs, with no
dependencies. `render(g, evidence)` draws it with matplotlib, causes above
effects and observed variables highlighted.

## Three decisions worth knowing

**The hypothesis is a question, not a node.** Nothing in a graph marks a variable
as the hypothesis, the target or the root. Which variable you are asking about is
an argument to `posterior()`. There is no node-type field, so there is nothing to
drift out of step with the structure, and `roots()` can mean exactly "parentless"
without competing for the word.

**A prior is the zero-parent CPD.** There is no separate prior concept. Every
variable has exactly one CPD whose conditioning set is exactly its parents, so a
caused variable cannot also carry a prior — the illegal state is unrepresentable
rather than validated against. `set_prior` is a convenience for the zero-parent
case and refuses a variable that has causes.

**Structure before parameters.** Adding a parent to a variable that already has a
CPD raises, because that CPD was written for a different set of parents. You find
out at the line that caused it rather than at query time.

## Inference

`posterior()` enumerates the full joint. That is exponential, and deliberately so:
it is short enough to check by eye, which makes it the reference that every later
engine is tested against. It refuses graphs beyond 2²² joint states rather than
quietly taking a very long time.

Because it enumerates the joint, nothing is special-cased. Evidence on a
*descendant* of the variable you are asking about works exactly like evidence on
an ancestor — the arithmetic never asks which way an edge points.

Every result carries `is_exact`. An approximate answer must never be mistaken for
ground truth downstream, so exactness travels with the number rather than being a
property of the library.

## Not here yet

Compact CPD forms (noisy-OR and friends), a scalable exact engine, serialization,
and the edge-type distinctions (constitutive, gating). Compact forms will
materialise to the same explicit rows, so each one can be tested against the
table it claims to abbreviate.

## Development

```bash
uv run pytest
uv run ruff check probability_flow tests
```

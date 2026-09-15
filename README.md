# probability-flow

Discrete **causal graphs** and exact inference.

This is the `v1` rewrite. It shares a repository with the 0.x line but no code:
the ASPIC argumentation layer, the argument generator, the belief-propagation
solvers and the metrics package are all gone from this branch. The 0.x tree is
still on `main` if you want to refer back to it.

## The milestone

Define a causal graph, observe some variables, and ask for a posterior.

```python
from probability_flow import CausalGraph, CPT, render, to_text

g = CausalGraph("alarm")

burglary = g.add_variable("Burglary")
quake    = g.add_variable("Earthquake")
alarm    = g.add_variable("Alarm")

burglary.causes(alarm)               # an edge means cause -> effect
quake.causes(alarm)

burglary.set_prior(0.001)            # priors: uncaused variables only
quake.set_prior(0.002)

alarm.set_cpd(CPT()                  # P(Alarm | Burglary, Earthquake)
    .when({burglary: True,  quake: True },  0.950)
    .when({burglary: True,  quake: False},  0.940)
    .when({burglary: False, quake: True },  0.290)
    .otherwise(0.001))

burglary.posterior({alarm: True}).p_true    # 0.3736
```

A binary variable's states are Python's own `True` and `False` — there is no
reason to spell them `"true"`/`"false"` when the booleans exist.

Several ways to write a CPD, all ending in the same table:

```python
# named rows: order-independent, and each one says what it means
alarm.set_cpd(CPT().when({burglary: True, quake: False}, 0.94).otherwise(0.001))

# dense table: name the causes, then index in that order
alarm.set_cpd(CPT(causes=[burglary, quake], table=[[0.001, 0.290],
                                                   [0.940, 0.950]]))

# positional: keys follow the order the causes were added
alarm.set_cpd({(True, True): 0.95, (True, False): 0.94,
               (False, True): 0.29, (False, False): 0.001})

# a single cause is fully specified by two numbers
rain.causes(wet, p_if=0.95, p_if_not=0.01)
```

The table form reads as `table[burglary][quake]`. Naming the causes is what makes
it safe: the order is yours, stated explicitly, and the table is permuted into
the graph\'s own parent order on the way in — so which order the edges happened to
be added in cannot change the answer. Nesting depth is fixed by the number of
causes, so a leaf may itself be a distribution (for a multi-state child) without
being mistaken for another level.

The last is only well defined while `rain` is `wet`\'s only cause — with two
causes there is no combination rule until you give one, so it raises rather than
inventing one. `.otherwise()` fills every row you did not name, which is the
common shape: a few interesting rows and a default.

Everything has a graph-level spelling too (`g.add_edge`, `g.set_cpd`,
`posterior(g, v, evidence)`); the variable-level ones are the same calls with the
graph filled in.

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

**Structure before parameters.** Adding a cause to a variable that already has a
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

## Virtual evidence: possibility, then observation

Declaring that an observation is *possible* and recording *what it said* are two
separate steps, and the observation has three states.

```python
witness = guilty.add_evidence("witness", p_if=0.9, p_if_not=0.2)
witness.observe(True)           # looked, positive
witness.observe(False)          # looked, negative
witness.unobserve()             # nobody looked
```

`add_evidence` hangs a childless node off the variable, parameterised by
`P(observation positive | X)` and `P(observation positive | not X)`. Declaring it
asserts nothing and changes nothing.

**UNOBSERVED is not a synonym for observed-False.** "We have no witness" and "the
witness says no" are different states of the world and they move the posterior in
different directions — the second is evidence, the first is not. Making the third
state first-class settles that by construction rather than by convention.
`bool(UNOBSERVED)` raises on purpose, because `if node.observed:` is exactly the
confusion it exists to prevent; test with `is UNOBSERVED` or `node.is_observed`.

**Unobserved is off-path structurally, not incidentally.** An unobserved
observation is childless, so it marginalises to 1 and inference drops it from the
joint entirely. Declaring a hundred possibilities costs nothing and perturbs
nothing — a graph with 14 real variables and 70 declared observations enumerates
2¹⁴, not 2⁸⁴. Their marginals are still available, recovered from their parent.

**It extends to categorical instruments.** `observed` returns a member of the
node\'s own states, so nothing about the scheme is binary-specific — an assay that
can come back inconclusive works the same way:

```python
assay = ill.add_evidence("assay",
    outcomes=("negative", "inconclusive", "positive"),
    table=[(0.90, 0.08, 0.02),      # given Ill is False
           (0.05, 0.15, 0.80)])     # given Ill is True
assay.observe("inconclusive")
```

`observed_index` is the integer view — a state index, or **-1** for unobserved —
for serialization and arithmetic. That is deliberately not what `observed`
returns: Python already gives `-1` a meaning on sequences, so `states[-1]`
silently yields the *last* state instead of raising, which would turn "nobody
looked" into the most extreme outcome. `observe(-1)` is refused for the same
reason.

**Addressing.** `add_evidence` returns the node; the variable keeps them in
`x.evidence`; and each is named `"X:label"`, so `graph["Guilty:witness"]` finds it
after any round-trip that keys on names. A variable may carry several —
independent witnesses are real, and their likelihood ratios compose
multiplicatively.

The ratio here really is a likelihood ratio, not an odds ratio, because a
dangling node has exactly one parent — its two numbers are the two conditional
probabilities outright. The ambiguity that makes "LR" a loaded word elsewhere
needs a second parent to appear.

An explicit `evidence=` argument overrides a recorded observation for that one
query without disturbing it, so what-ifs are cheap.

## Not here yet

Compact CPD forms (noisy-OR and friends), a scalable exact engine, serialization,
and the edge-type distinctions (constitutive, gating). Compact forms will
materialise to the same explicit rows, so each one can be tested against the
table it claims to abbreviate.

One constraint on whatever fast engine lands next: **evidence has to be an axis
of it from the start.** A batched engine whose only per-row lever is "is this
variable present" can express "absent" and "present but unobserved" — but not
"observed in this state", which is the one virtual evidence needs. Retrofitting
that onto a presence mask is the expensive version.

## Development

```bash
uv run pytest
uv run ruff check probability_flow tests
```

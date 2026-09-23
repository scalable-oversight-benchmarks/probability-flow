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

## Observation

A variable can be observed directly, or through an instrument you declare on it.

```python
ill.observe(True)                    # direct: the variable itself is known
ill.observe(None)                    # forget it again

ill.add_evidence("assay",            # declare an instrument...
    outcomes=("negative", "inconclusive", "positive"),
    table=[(0.90, 0.08, 0.02),       #   given Ill is False
           (0.05, 0.15, 0.80)])      #   given Ill is True

ill.evidence.observe("negative")     # ...and report what it said
ill.evidence.observe(None)           # or that nobody looked
```

**`observe` always observes its receiver.** `ill.observe(...)` is about `ill`;
`ill.evidence.observe(...)` is about the instrument. So the object you call it on
is what says *what* was observed, and nothing has to be inferred from context —
which matters, because observing `ill` and observing an instrument that reports on
`ill` give very different posteriors (1.0 against 0.269 for an LR-7 instrument).

**`x.evidence` is a reserved handle**, and a variable carries at most one, so it
means the same thing in every model. You never have to keep what `add_evidence`
returned. Declaring a second one raises; `has_evidence` checks without raising,
and reaching for one that was never declared says so.

The reservation is a convenience, not a claim of exclusivity: **any effect of a
variable is evidence about it** when observed. Two independent witnesses are two
ordinary children, observed directly —

```python
second = g.add_variable("Bystander")
ill.causes(second, p_if=0.9, p_if_not=0.3)
second.observe(True)
```

— and their likelihood ratios compose exactly as you would expect. `.evidence` is
just the one with the short name.

**Three states, and `None` is reserved.** An observation is an outcome or `None`
for "nobody looked". Outcomes can be anything — booleans, strings, numbers — with
exactly one exception: **no state may be `None`**, and `Variable` refuses it. That
is what makes "nobody looked" impossible to confuse with an outcome somebody
named, rather than merely unlikely to be. One sharp edge remains and
`is_observed` exists for it: `None` and `False` are both falsy, so
`if v.observed:` cannot tell "nobody looked" from "observed to be False".

**Declaring an instrument changes nothing until it is observed**, and that is
structural rather than incidental. An instrument is childless, so an unobserved
one marginalises to 1 and inference drops it from the joint entirely. Declaring a
hundred possibilities costs nothing and perturbs nothing — 14 real variables with
70 declared instruments enumerate 2¹⁴, not 2⁸⁴ — and their marginals are still
available, recovered from the parent.

An instrument is Pearl\'s virtual evidence, and its two numbers give a genuine
likelihood ratio rather than an odds ratio: it has exactly one parent, so they
*are* the two conditionals. The ambiguity that makes "LR" a loaded word elsewhere
needs a second parent to appear. Accordingly `likelihood_ratio` raises on a
multi-outcome instrument, which has no single one.

An explicit `observations=` argument to `posterior` overrides what is recorded on
the graph for that one query without disturbing it, so what-ifs stay cheap —
including `{v: None}`, meaning "and nobody looked at this one".

The keyword is `observations` rather than the conventional `evidence` because
that is what the library calls the concept everywhere else: `observe(state)`,
`observed`, `is_observed`. **Observe is the verb; evidence is the noun for the
Pearl channel.** So `x.observe(True)` records one, `posterior(observations={x:
True})` supplies them for a query, and `x.evidence.observe(True)` observes the
virtual-evidence child. There is deliberately no `evidence=` alias.

## Interchange

`graph.to_json()` and `CausalGraph.from_json(text)`. The format is documented in
[docs/causal-graph-format.md](docs/causal-graph-format.md), with a worked document at
[examples/spare-key-example.json](examples/spare-key-example.json) and its
reservations written down.

Two properties worth knowing here. The CPD field is a **tagged union** —
`table` and `independent_evidence` today — and an unknown tag is rejected rather
than guessed at. And **`"type": "table"` means authored as a table, never
compiled to one**: the writer never calls `as_table()`, and a CPD class with no
tag is refused outright rather than flattened, because flattening preserves every
probability exactly while destroying the structure.

## Independent evidence, and gating

```python
g.set_cpd(alarm, IndependentEvidence(
    alarm, [burglary, quake, grudge], baseline=0.001,
    weights={burglary: 940.0, quake: 290.0},
    gate=Gate(grudge, modulates=burglary, weight=1.0),
))
```

Additive in log-odds, with one edge's weight selected by a gate:

```
logit P(child) = logit(baseline) + SUM_i s_i log LR_i
                                 + s_A log( gate ? LR'_A : LR_A )
```

**Hard gating is `weight=1.0`, not `0`.** The gated edge contributes nothing,
which is what removing a reason means — an undercutter does not make a conclusion
impossible. `0` is refused: it would mean `log 0`, and a `-inf` meeting a `+inf`
from another edge is `nan`. The form never needs a zero, so that path does not
exist here.

**At most one gate per node**, which is a limitation of this CPD rather than a
claim about the ontology. For two undercutters on one conclusion, interpose a
node: `A → A' → H` with the gate on `A → A'`, leaving `H` free to carry the
other. That is the idiom, not a workaround.

## Not here yet

Conjunctive CPD forms (noisy-AND and friends) and a scalable exact engine. Compact forms will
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

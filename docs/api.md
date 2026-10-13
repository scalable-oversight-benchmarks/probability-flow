# API reference

Everything a consumer calls, grouped by what you are doing rather than by which
module it lives in. Weights are in **bits** throughout. States are referenced by
value, never by position.

```python
import probability_flow as pf
from probability_flow import logical, noisy, reveal
```

## Build a graph

| Call | What it does |
| --- | --- |
| `pf.CausalGraph(name=None)` | A new graph. The name is display only. |
| `graph.add_variable(name, states=(False, True))` | Add a variable and return it. |
| `graph.add_definition(name, states=(False, True))` | Add a variable its parents **constitute** rather than cause. |
| `cause.causes(effect, p_if=None, p_if_not=None)` | Draw a causal edge. With both numbers, writes the CPD too, which only works for a single cause. |
| `part.constitutes(node)` | Draw a constitutive edge into a definitional node. |
| `graph.add_edge(cause, effect, kind=Causal)` | The graph-level spelling of the same thing. |
| `variable.add_evidence(label="evidence", *, p_if=None, p_if_not=None, outcomes=None, table=None, id=None)` | Hang a virtual-evidence node off this variable and return it. |
| `graph.by_id(id)` / `graph.by_name(name)` | Look a variable back up. The id is the key that survives a rename. |
| `graph.check()` | Raise if the graph is not ready to answer questions. |

Structure before parameters, with one exception: declaring a gate draws the edge
it implies, because naming the source in a `Gate` is already a statement that it
bears on the node.

## Give it numbers

A prior is the zero-parent CPD, so there is no separate prior concept and a caused
variable cannot carry one.

| Call | What it does |
| --- | --- |
| `variable.set_prior(value)` | For a parentless variable. One number for a binary, a full distribution otherwise. |
| `variable.set_cpd(spec)` | Any of the forms below, a dict keyed by state tuples, or a list of `(conditions, value)` pairs. |
| `pf.CPT(causes=None, table=None)` | An explicit table. `.when({...}, p)` names one row, `.otherwise(p)` fills the rest. |
| `pf.IndependentEvidence(baseline, weights, gates=())` | Additive in log-odds. `baseline` is a probability, `weights` are in bits and signed, so a negative weight argues **against** the child. |
| `pf.Gate(source, modulates, weight_when_gated=0.0)` | Replaces another edge's weight rather than scaling it, so it can weaken, strengthen or reverse. Undercutting is the `0.0` case. |
| `logical.And(over=(), leak=0.0)` | Every constituent. |
| `logical.Or(over=(), leak=0.0)` | Any constituent. |
| `logical.AtLeast(k, over, leak=0.0)`, `Exactly`, `AtMost` | A predicate on the count. Each `k` counts against a particular number of inputs. |
| `noisy.Or(activations, leak=0.0)` | Each input has a chance of doing its job when satisfied. |
| `noisy.And(activations)` | No leak, because the only leak a conjunction can carry without losing necessity is a downward one. |

`And` and `Or` extend when a constituent is added later. A counted predicate is
cleared instead, with a warning, because `k` would otherwise be re-read against a
new denominator.

## Ask it questions

| Call | What it does |
| --- | --- |
| `variable.posterior(observations=None, engine=None)` | P(this \| observations). Returns a `Distribution`. |
| `graph.marginals(observations=None, engine=None)` | Every variable at once, for about the cost of one `posterior()`. |
| `variable.observe(state)` | Record an observation on the graph. `None` means nobody looked, which is a third state and not a synonym for false. |
| `pf.eliminate.cost(graph, query=None, observations=None)` | What a query would cost, as the size of the largest factor, answered before paying it. |

An `observations` dict overrides what is recorded, for one query, without
disturbing the graph. `{variable: None}` un-observes one thing and leaves the
rest, which is the cheap way to ask what one witness was worth.

```python
import probability_flow as pf

g = pf.CausalGraph("Why is the sidewalk wet?")
rain = g.add_variable("It rained last night")
sprinkler = g.add_variable("The sprinkler ran")
wet = g.add_variable("The sidewalk is wet")
rain.set_prior(0.2)
sprinkler.set_prior(0.4)
rain.causes(wet)
sprinkler.causes(wet)
wet.set_cpd(pf.CPT(causes=[rain, sprinkler], table=[[0.01, 0.90],
                                                    [0.90, 0.99]]))

float(sprinkler.posterior({wet: True}))              # 0.765
float(sprinkler.posterior({wet: True, rain: True}))  # 0.4231
```

Three engines, all exact, chosen for you: elimination for one posterior, a
junction tree for all of them. Enumeration is the reference the other two are
tested against and is never selected automatically, being both the slowest and the
least accurate.

## Look at it

| Call | What it does |
| --- | --- |
| `pf.to_text(graph, observations=None)` | Structure, every CPD row and the current beliefs, as text. No dependencies. |
| `pf.render(graph, observations=None, *, styles=None, style=None, ax=None, title=None, dpi=None, **kwargs)` | A matplotlib figure. Needs the `viz` extra. Every style keyword goes through `**kwargs`. |

`to_text` is usually the fastest way to see what state a graph is in. The style
keywords are on [Drawing a graph](drawing.md).

## Save and load

| Call | What it does |
| --- | --- |
| `pf.to_json(graph, *, indent=2)` | The interchange format. |
| `pf.from_json(text)` | Read one back. |
| `pf.FORMAT`, `pf.VERSION` | The format tag and the schema version. |

Reading a document and writing it back is a textual no-op. Compatibility is the
first two version numbers, so a reader refuses a document outside its own series
rather than guessing.

## The reveal game

| Call | What it does |
| --- | --- |
| `reveal.induce(graph, revealed)` | The graph somebody has been shown, as an ordinary `CausalGraph`. `revealed` is a set of variables or ids. |
| `reveal.composite_baseline(variable)` | What a node is worth before anything is revealed, in **bits**. |
| `reveal.project(variable, revealed)` | Its log-odds in bits given what is revealed so far. |
| `reveal.implicit_distribution(variable)` | What an unrevealed parent contributes, as a distribution over its states. |
| `reveal.implicit_prior(variable)` | The same thing as one number, which is the mass not on the first state. |
| `reveal.sigmoid2(bits)` | Bits of log-odds back to a probability. Here because reaching for `1/(1+exp(-x))` on a number in bits gives a wrong answer that looks plausible. |

What `induce` returns is an ordinary graph, so observations, virtual evidence and
every engine work on it with no second API.

## Generate graphs

`pf.generation` builds graphs at random with stated properties. It has its own
page: [Generating graphs](generating-graphs.md).

## The modules

`import probability_flow as pf` gives you these, and the convention is that you
reach through them rather than importing their contents:

| Module | What is in it |
| --- | --- |
| `pf.logical` | `And`, `Or`, `AtLeast`, `Exactly`, `AtMost` |
| `pf.noisy` | `Or`, `And` |
| `pf.reveal` | the reveal game, above |
| `pf.generation` | the graph generator, on its own page |
| `pf.eliminate` | variable elimination, and `cost` |
| `pf.junction` | the junction tree behind `marginals` |
| `pf.engines` | engine names and the per-graph ceilings |
| `pf.__version__` | the installed version, which is also the schema version |

Two constants say what an unrevealed parent is worth when nothing states it:
`reveal.DEFAULT_IMPLICIT_PRIOR` is `0.5`, and `reveal.GATE_SOURCE_IMPLICIT_PRIOR`
is `0.0`, because a gate is not a reason and half a reason is not a coherent
starting point for one.

## Things you receive rather than construct

These are in the public surface because you get them back, not because you call
them. No consumer in this project constructs any of them directly.

| Name | Where it comes from |
| --- | --- |
| `pf.Distribution` | What `posterior()` returns. `float()` works on a binary one, `.p_true`, `.p(state)`, and `.is_exact` travels with it so an approximate answer cannot be mistaken for ground truth. |
| `pf.Variable`, `pf.Definition` | What `add_variable` and `add_definition` return. |
| `pf.Evidence` | What `add_evidence` returns, also reachable as `variable.evidence`. |
| `pf.Edge`, `pf.Causal`, `pf.Constitutive` | What `add_edge` returns, and the `kind` argument it takes. |
| `pf.CPD`, `pf.Logical`, `pf.Table` | Base classes, for an `isinstance` check on `variable.cpd`. |
| `pf.BINARY` | The default states, `(False, True)`. |

A CPD you are handed answers `.rows()`, `.distribution(assignment)` and
`.as_table()`, and an additive one also answers `.weight(parent)`. Every
parameterised form can write itself out in full, which is what keeps the compact
forms inspectable.

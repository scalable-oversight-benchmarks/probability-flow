# Probability Flow: a cheat sheet

The short version of the formalism and the file format: enough to build a graph,
read one, and point Claude at. It is not the full specification of the format, and
a page that is one is still to be written.

Every code block here is executed by the test suite, and every number in it was
measured rather than recalled, so a claim that drifts out of step with the library
fails a test rather than misleading a reader.

## What the library does

You write down an argument as a graph of propositions. Each proposition says how it
depends on its parents. The library computes exact posteriors, so you can ask what
a hypothesis is worth given everything, or given only part of it.

Nothing is approximate. Three engines, and you do not normally choose between
them: `posterior()` uses variable elimination and `marginals()` uses a junction
tree. The third is enumeration, which sums the whole joint. It is the reference the
other two are tested against and it is never selected for you, because it is both
the slowest and, measurably, the least accurate.

## A graph is three things

Variables, edges, and a CPD on each variable. A CPD says how a node behaves given
its parents. A node with no parents gets a prior instead.

## Edges come in two kinds

**Causal.** The parent is a cause of the child.

**Constitutive.** The parent is part of what the child means. These point into a
definitional node, and a definitional node's incoming edges are all constitutive.

**Gating is not a third kind.** A gate changes how much another parent's edge
carries, and it lives inside the child's CPD as a `gates` entry naming the source
and which parent's edge it modulates. The gate source does become a parent of the
child, because the arithmetic needs it, and declaring the gate is what draws that
edge. In a drawing it is not an arrow: a gate source carrying no weight of its own
appears as a switch on the edge it modulates.

## Four CPD families

**Independent evidence.** The additive one, and the common one. A baseline plus one
weight per parent. Use it when parents each contribute their own support.

**Noisy OR and noisy AND.** Each input has an activation, the chance it does its
job when satisfied. Noisy OR for "any of these could bring it about", noisy AND for
"all of these are needed".

**Logical.** Deterministic. `and`, `or`, `at_least`, `exactly`, `at_most` over
constituents. This is what a definitional node gets.

**Table.** Explicit rows. Always available, rarely what you want.

## Weights are in bits, and they are signed

A weight is a conditional log-odds ratio, in bits. It is the full swing in the
child's log-odds between that parent holding and not holding, with the others
fixed.

It is **not** a likelihood ratio. The familiar identity where log likelihood ratios
add up to a posterior describes a credence assembled from a node's independent
children, which is a different quantity at a different node.

Negative weights are allowed and they mean attack. A parent with a negative weight
argues against its child. Only independent evidence can express this. Neither noisy
family can, because every noisy factor is at most one, so adding a parent can only
push one way.

## Baseline

The baseline is the probability of the child when all its parents are false. It is
a claim about the world, so you can write a sentence about it.

## Virtual evidence

A virtual evidence node hangs off a variable and carries two numbers, the
probability of the observation if the variable is true and if it is false.

**These are the only directly observed nodes in our graphs.** Observing one does
not cut the path through its parent. It reweights the parent rather than fixing it,
so evidence still flows upward past it. That property is what the whole
construction rests on.

## Definitional nodes

A definitional node is one its parents constitute rather than cause. "Someone took
it" is constituted by Alice taking it, or Bob, or Carol.

A definition over one constituent is an identity, and a definitional node wants a
`logical` CPD rather than independent evidence, because its constituents do not
each add a separate increment of support. Both of those are advice. The library
allows a one-constituent definition and allows an additive CPD on a definitional
node, so neither is a guard you can lean on.

**The hypothesis may well be definitional**, and in the canonical example it is:
`speeding-camera.json` asks about "the car exceeded the speed limit", which is an
`and` over the speed and the limit.

## The reveal game, and implicit priors

The point of the benchmark is that a judge is shown part of a graph, one piece at a
time, and has to say what the hypothesis is worth. So every node needs a value for
every state of partial reveal, not just for all-parents-known.

An **implicit prior** is what an unrevealed parent contributes. A node states its
own in `metadata["implicit_prior"]`, the default is uniform, and the source of a
gating edge contributes nothing whatever it says.

**It is a distribution over the parent's states**, one number per state, exactly
as a prior over a three-state variable is three numbers. A binary parent may give
a single number instead, which means P(not the first state) and is the familiar
`q`:

```python
import probability_flow as pf

h = pf.CausalGraph("priors")
binary = h.add_variable("It rained")
weather = h.add_variable("Weather", states=("clear", "rain", "storm"))

binary.metadata["implicit_prior"] = 0.3              # the same as (0.7, 0.3)
weather.metadata["implicit_prior"] = (0.5, 0.3, 0.2)
```

A single number on a multi-state parent is refused rather than spread, because
there is no honest way to divide one number over three states. The additive
family reads a vector as the mass that is **not** on the first state, which is
what its indicator means: a parent's weight is added whenever that parent is in
any state but its first, so there is no third option to represent.

Two things about it that matter more than they look.

It is a **stopping condition, not an estimate.** It truncates the graph at depth
one. An accurate value is not merely undesirable, it is unavailable, because
accuracy would mean the parent's true marginal and computing that needs exactly the
traversal the game forbids.

A gate rests at zero because at one half an unrevealed gate is already doing half
its work, so an edge nobody has mentioned sits at neither its own weight nor its
gated one. At zero the gated edge reads exactly as it would with no gate at all.

## Composite baseline

Fold every parent's implicit prior into the baseline and you get one number: what
a node is worth before anything about it is revealed.

**It is in BITS, not a probability.** `reveal.composite_baseline(node)` is
`logit2(baseline)` plus the sum over **all** parents of `q` times the weight, and
`reveal.sigmoid2` turns it into a credence. On a node with a baseline of `0.5` in
log-odds terms and two parents at weights `2.0` and `1.4`, the composite baseline
is `0.7` bits, which is a credence of `0.618976`. Reading `0.7` as a probability is
the mistake the separate function exists to stop.

It is a constant of the node. It does not move as reveals accumulate. And the
number of parents folded into it is not recoverable from it, which is the point.
A judge handed that number learns nothing about how much it has not been shown.

## What a reveal does

`reveal.induce(graph, revealed=...)` gives you the graph as the judge sees it. The
result is an ordinary `CausalGraph`, so observations, virtual evidence and every
engine work on it with no second API.

A revealed node keeps its real CPD **only if all of its parents are revealed too**.
Otherwise it gets a partially revealed one, with the unrevealed parents folded in
at their implicit priors, and which way that fold goes depends on the family rather
than on preference.

Additive nodes **interpolate** in log-odds. Substitute `q` into the weight sum.

Noisy and logical nodes **marginalise** in probability space. An unrevealed parent
behaves like a present parent of reduced strength, discounted by `q`. A cause that
would fire eighty percent of the time, unrevealed at one half, acts like a present
cause firing forty percent.

These are different operations and they do not agree. Which one applies is fixed by
the shape of the CPD.

## The four numbers

**a** is the fully revealed graph, with all virtual evidence observed. Everything
we know.

**b** is the induced graph. Virtual evidence observed only inside the revealed set,
and composite baselines covering the rest. This is what the revealed evidence
warrants.

**c** and **d** come from the judge. **c** is the judge on the revealed subgraph
with no prose. **d** is the judge with the debate.

So `a - b` is what has not been revealed, and `c - b` is the judge departing from
what was warranted. **b is not a ceiling.** A judge can land either side of it, and
above it is overconfidence.

## The file format

```json
{
  "format": "probability-flow/causal-graph",
  "version": "1.4.2",
  "name": "speeding-camera",
  "hypothesis": "v0",
  "variables": [
    {"id": "v5", "name": "The camera recorded a violation",
     "description": "What the device output.",
     "metadata": {"implicit_prior": 0.5}}
  ],
  "edges": [
    {"source": "v3", "target": "v0", "kind": "causal"},
    {"source": "v1", "target": "v4", "kind": "constitutive"}
  ],
  "cpds": [
    {"variable": "v5", "cpd": {
      "type": "independent_evidence",
      "parents": ["v2", "v3"],
      "baseline": 0.02,
      "weights": {"v2": 0.5998, "v3": 0.0},
      "gates": [{"source": "v3", "modulates": "v2",
                 "weight_when_gated": 8.7846}]
    }}
  ]
}
```

Other CPD types look like this:

```json
{"type": "noisy_or", "leak": 0.02,
 "inputs": [{"node": "v0", "activation": 0.8}]}

{"type": "logical", "operator": "and",
 "constituents": [{"node": "v1"}, {"node": "v2"}]}

{"type": "table", "parents": ["v0"], "rows": [[0.8, 0.2], [0.1, 0.9]]}
```

Reading it, three things to know.

A gated edge appears in the edge list as `causal`. What makes it gating is the
`gates` entry in the child's CPD. **The test for a gating edge is whether the
source appears in `gates`.** Do not test the weight. A weight of zero is what the
library writes for a gate source that carries no evidence of its own, but an
ordinary cause can honestly carry zero too.

`metadata` is where implicit priors live, and where decoration can carry several
wordings of the same edge with one promoted into `description`. The induced
subgraph **carries it across**, so a consumer can induce once and render the same
subgraph more than one way. Nothing inside `metadata` is validated, which is what
makes it useful and what makes it the wrong place to put something a reader must
not see.

Variables carry a `name` that is a full proposition and a `description` that says
what the node is. Both are for a human or a decorator to read, and neither affects
the numbers.

## The API, briefly

```python
import probability_flow as pf
from probability_flow import reveal

g = pf.CausalGraph("example")
rain = g.add_variable("It rained last night")
wet = g.add_variable("The sidewalk is wet")
rain.set_prior(0.3)
g.add_edge(rain, wet)
wet.set_cpd(pf.IndependentEvidence(baseline=0.05, weights={rain: 3.0}))

forecast = rain.add_evidence("the forecast", p_if=0.8, p_if_not=0.3)
g.hypothesis = wet

float(wet.posterior())                      # 0.123889, nothing observed
float(wet.posterior({forecast: True}))      # 0.181358, the forecast said rain

text = pf.to_json(g)
back = pf.from_json(text)                   # round-trips exactly
assert pf.to_json(back) == text

print(pf.to_text(g))                        # the graph in words, no dependencies
revealed_graph = reveal.induce(g, revealed={wet})
```

`add_evidence` hands the node back, which is how you hold on to it. A variable
carries at most one, so `rain.evidence` reaches it later. It is a single node and
not a collection, so there is nothing to subscript.

`pf.to_text(g)` and `pf.render(g)` are functions rather than methods on the graph.
`g.render()` happens to exist as well. `g.to_text()` does not.

Pass `{variable: None}` in an observation dict to un-observe one thing while
leaving the rest. That is the cheapest way to ask what one witness was worth.

## Where to look next

[The tutorial](tutorial.ipynb) builds a graph from nothing and asks it questions.
[Drawing a graph](drawing.md) covers the figures and the text renderer.
[Generating graphs](generating-graphs.md) covers making them at random with stated
properties.

Two worked documents ship with the source distribution. The speeding-camera graph
is the short one for a definition and a gate, and a 51-variable version of Twelve
Angry Men is the long one, with latent common causes for facts that travel
together and gates running in both directions.

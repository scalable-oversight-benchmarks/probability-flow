"""Build `tutorial.ipynb`.

Generated rather than hand-edited, so the source stays diffable and every cell
is compiled before it is rendered.

    uv run python notebook/build_tutorial.py
"""

import json
import pathlib

CELLS = []


def md(text):
    CELLS.append(("md", text.strip("\n")))


def py(code):
    code = code.strip("\n")
    compile(code, "<cell>", "exec")
    CELLS.append(("py", code))


# ===========================================================================
md("""
# probability-flow: a tutorial

Build a causal graph, ask it questions, draw it, save it, and load it again.

Run the cells in order. Each one depends on the ones above it.

The first cell installs the package if you are on Colab, and uses your checkout
if you are in one.
""")

py("""
import pathlib
import subprocess
import sys
from math import log2

# RUNS IN COLAB AND IN A CHECKOUT. In a checkout the local source wins, so the
# notebook always exercises the code sitting next to it. Anywhere else it
# installs the published package. `[viz]` is the drawing extra, which is the
# only thing here that needs matplotlib.
root = next((p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
             if (p / "probability_flow" / "__init__.py").exists()), None)
if root is not None:
    already = sys.modules.get("probability_flow")
    if already is not None and not already.__file__.startswith(str(root)):
        raise RuntimeError(
            "probability_flow is already imported from "
            f"{already.__file__}, which is not this checkout ({root}). "
            "Restart the kernel and run this cell first."
        )
    sys.path.insert(0, str(root))
else:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "probability-flow[viz]"], check=True)

import probability_flow as pf
print("probability-flow", pf.__version__, "from", pf.__file__)
""")

md("""
## 1. A graph, a node, a prior

A graph has a name, which is whatever the graph is about. It is display only.
Nothing reads it back.
""")

py("""
g = pf.CausalGraph("Why is the sidewalk wet?")
g
""")

md("""
Add a node. Every node has states, and the default pair is `False` and `True`,
so a plain proposition needs nothing else.
""")

py("""
rain = g.add_variable("It rained last night")
rain.states
""")

md("""
A node with no causes needs a prior.
""")

py("""
rain.set_prior(0.2)
rain.cpd
""")

md("""
Notice what that returned. A prior is not a separate kind of thing here, it is
the CPD of a node with no parents. That is why you never have to keep priors and
CPDs in step: there is only one slot, and the graph decides its shape.
""")

py("""
rain.posterior()
""")

py("""
float(rain.posterior())
""")

md("""
`float()` works on a binary node and gives P(True). On a node with three states
there is no single number to give, so it raises rather than guessing.
""")

md("""
## 2. A cause

An edge means cause to effect. When a node has exactly one cause you can give
the edge and its numbers together.
""")

py("""
sidewalk = g.add_variable("The sidewalk is wet")
rain.causes(sidewalk, p_if=0.9, p_if_not=0.1)
print(pf.to_text(g))
""")

md("""
Now ask the question backwards. Nothing in the library cares which way the edge
points; it enumerates the joint, so evidence on an effect works exactly like
evidence on a cause.
""")

py("""
print("P(rain)              ", round(float(rain.posterior()), 4))
print("P(rain | wet sidewalk)", round(float(rain.posterior({sidewalk: True})), 4))
""")

md("""
## 3. A second cause

The shorthand only works for one cause. `p_if` and `p_if_not` describe a single
parent, and with two there is no combination rule until you give one.
""")

py("""
import warnings

sprinkler = g.add_variable("The sprinkler ran")
sprinkler.set_prior(0.4)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    sprinkler.causes(sidewalk)
print(caught[0].message)
""")

md("""
The old CPD was written for one parent. It cannot describe two, and there is
nothing in it worth keeping, so it was cleared and the warning says so. Until
you set a new one, every query fails.
""")

py("""
try:
    sidewalk.posterior()
except ValueError as e:
    print(e)
""")

md("""
Write the new one by naming each condition. `.otherwise()` fills every row you
did not name, which is usually most of them.
""")

py("""
sidewalk.set_cpd(pf.CPT()
    .when({rain: True,  sprinkler: True },  0.99)
    .when({rain: True,  sprinkler: False},  0.90)
    .when({rain: False, sprinkler: True },  0.90)
    .otherwise(0.01))

print(pf.to_text(g))
""")

md("""
The chained calls are one object being built up. `pf.CPT()` makes an empty
builder, each `.when()` adds a row and hands the builder back, and `set_cpd`
resolves it against the node's parents. If you have every row and would rather
write a table, name the causes in the order you are about to index them:
""")

py("""
sidewalk.set_cpd(pf.CPT(causes=[rain, sprinkler],
                        table=[[0.01, 0.90],      # rain False: sprinkler False, True
                               [0.90, 0.99]]))    # rain True
dict(sidewalk.cpd.rows())
""")

md("""
Naming the causes is what makes that safe. The table is permuted into the
graph's own parent order on the way in, so you do not have to know which order
the edges happened to be added in.

## Drawing it

`pf.render(g)` draws the graph. Causes sit above effects, each node carries a
bar for what it is currently worth, and an observed node is outlined in amber so
that what you were told is distinguishable from what was inferred.

It needs matplotlib, which is the `viz` extra and the only optional dependency
the library has. `pf.to_text(g)` needs nothing at all and prints the same
information as words, which is what to reach for when you are showing a graph
to an agent rather than to a person.
""")

py("""
import matplotlib.pyplot as plt

pf.render(g)
plt.show()
""")

md("""
## 4. Explaining away

Two causes, one effect. Learning that one of them happened makes the other less
likely, even though nothing connects them directly.
""")

py("""
print("P(sprinkler)                  ", round(float(sprinkler.posterior()), 4))
print("P(sprinkler | wet)            ", round(float(sprinkler.posterior({sidewalk: True})), 4))
print("P(sprinkler | wet, it rained) ",
      round(float(sprinkler.posterior({sidewalk: True, rain: True})), 4))
""")

md("""
Rain accounts for the wet sidewalk, so the sprinkler is needed less. That is the
whole reason to keep a graph rather than a list of numbers.

You can record an observation on the graph instead of passing it each time.
""")

py("""
sidewalk.observe(True)
print("recorded:", round(float(sprinkler.posterior()), 4))
""")

md("""
Drawn, that observation is the amber node, and every bar above it has moved:
""")

py("""
pf.render(g)
plt.show()
""")

py("""
sidewalk.observe(None)
print("cleared: ", round(float(sprinkler.posterior()), 4))
""")

md("""
`None` means nobody looked. It is a third state, not a synonym for `False`, and
`Variable` refuses `None` as a state so the two can never collide.

`g.marginals()` answers for every node at once, for about the cost of one
`posterior()`.
""")

py("""
for node, belief in g.marginals({sidewalk: True}).items():
    print(f"{belief.p_true:6.4f}  {node.name}")
""")

md("""
## 5. Nodes with more than two states

States can be any literals: booleans, strings, numbers. They are referenced by
value, never by position.
""")

py("""
weather = g.add_variable("Weather yesterday", states=("clear", "overcast", "storm"))
weather.set_prior((0.5, 0.3, 0.2))
weather.posterior()
""")

md("""
Make it a cause of rain. Rain already has a prior, so the same thing happens as
before: the prior was its CPD, and a CPD written for no parents cannot describe
one.
""")

py("""
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    weather.causes(rain)
print(caught[0].message)
""")

py("""
rain.set_cpd(pf.CPT(causes=[weather], table=[0.02, 0.25, 0.70]))
print(pf.to_text(g))
""")

md("""
A three state cause of a binary effect needs one number per state of the cause.
The other direction, a binary cause of a three state effect, needs a full
distribution per row:
""")

py("""
puddles = g.add_variable("Puddles by the gate", states=("none", "some", "deep"))
rain.causes(puddles)
puddles.set_cpd(pf.CPT(causes=[rain], table=[(0.80, 0.18, 0.02),    # no rain
                                             (0.10, 0.45, 0.45)]))  # rain
puddles.posterior({weather: "storm"})
""")

md("""
Asking for a state that does not exist is an error, including asking by
position. `1` on `("clear", "overcast", "storm")` means the state `1`, which is
not there.
""")

py("""
try:
    weather.posterior({weather: 1})
except KeyError as e:
    print(e)
""")

md("""
## 6. Names and descriptions

A node carries two pieces of content: a `name`, which is the proposition, and an
optional `description`, which is everything around it. Both are free to rewrite.
Neither is identity.

Put the context in the description. The name shows up in every table, every
error and every diagram, so a name that is already a paragraph makes all three
hard to read, while a description costs nothing until someone asks for it.
""")

py("""
weather.description = (
    "From the airport station three miles away. Storm means a thunderstorm "
    "warning was in effect, not just heavy rain."
)
print(weather.name)
print(" ", weather.description)
""")

md("""
Renaming is safe and moves nothing. Every reference is by a stable id, which is
why a decorator can rewrite both fields without breaking the graph.
""")

py("""
before = weather.id
weather.name = "Weather on the night in question"
print(before, "->", weather.id, "|", g[before] is weather)
""")

md("""
## 7. Saving and loading

`to_json()` gives you the document. Write it wherever you like.
""")

py("""
import pathlib

path = pathlib.Path("sidewalk.json")
path.write_text(g.to_json())
print(path.read_text()[:400], "...")
""")

md("""
Load it back, look around, change something, ask a question.
""")

py("""
loaded = pf.CausalGraph.from_json(path.read_text())
print(loaded.name)
for v in loaded.variables:
    print(f"  {v.id:>4}  {v.name}")
""")

py("""
wet = loaded.by_name("The sidewalk is wet")
print("parents:", [p.name for p in wet.parents])
print("P(wet) :", round(float(wet.posterior()), 4))
""")

py("""
loaded.by_name("The sprinkler ran").set_prior(0.05)   # a drier neighbourhood
print("P(wet) after:", round(float(wet.posterior()), 4))
path.unlink()
""")

md("""
Reading a document you did not write is the same three steps: `by_name` or
`by_id` to find a node, `.parents` and `.cpd` to see what it depends on,
`.posterior()` to ask.

One property worth relying on: re-emitting a document you just read gives back
the same bytes. Emission is a function of the graph, not of the order it was
built in.
""")

py("""
again = pf.CausalGraph.from_json(g.to_json())
print("byte identical:", again.to_json() == g.to_json())
""")

md("""
## 8. Definitions

Not every node is caused by its parents. Some nodes *are* their parents said
another way.

New graph, and a real one: this is the speeding case, where the claim under
debate is a definition rather than an effect.
""")

py("""
s = pf.CausalGraph("Did the car exceed the speed limit?")

speed = s.add_variable("The car was travelling above 30 mph")
limit = s.add_variable("The limit on that stretch was 30 mph")
speed.set_prior(0.30)
limit.set_prior(0.85)

exceeded = s.add_definition("The car exceeded the speed limit")
exceeded.set_cpd(pf.logical.And())
speed.constitutes(exceeded)
limit.constitutes(exceeded)

print(pf.to_text(s))
""")

md("""
Three things changed. `add_definition` instead of `add_variable`, `constitutes`
instead of `causes`, and the CPD is an operator rather than a table.

The node did not happen *because of* speed and limit. Exceeding the limit is
what travelling above 30 on a 30 stretch means. So its rows are exactly 0 and 1,
and you did not write them: `logical.And()` says "an AND of whatever constitutes
this node", and each `constitutes` extends it.
""")

py("""
for assignment, dist in exceeded.cpd.as_table().rows():
    print(assignment, "->", dist)
""")

md("""
The operators are `And`, `Or`, `AtLeast(k)`, `Exactly(k)` and `AtMost(k)`. There
is no `Xor`: it is `Exactly(1)` at two inputs, and past two it is parity, which
would call "all three of them did it" true.

Only `And` and `Or` can be declared empty and extended, because both mean the
same thing over any set. Every `k` counts against a particular number of inputs,
so extending one would quietly re-read `k` against a new denominator. Those
clear instead, with a warning that says why.

### Why the zeros have to be exact

A cell the definition makes impossible carries `0.0`, not a small number. This
is the one place where being sloppy is expensive, and it is not about the size
of the number.
""")

py("""
def leaky(prior, leak):
    h = pf.CausalGraph("leak")
    a, b = h.add_variable("A"), h.add_variable("B")
    a.set_prior(prior)
    b.set_prior(prior)
    c = h.add_definition("C")
    c.set_cpd(pf.logical.And(leak=leak))
    a.constitutes(c)
    b.constitutes(c)
    c.observe(True)
    return float(a.posterior())

print(f"{'prior':>8} {'leak':>8} {'leak/prior^2':>13} {'P(A | C)':>10}")
for prior in (0.5, 0.01, 1e-6):
    print(f"{prior:8} {1e-12:8.0e} {1e-12/prior**2:13.0e} {leaky(prior, 1e-12):10.6f}")
""")

md("""
The same `1e-12` is invisible at a prior of 0.5 and destroys the deduction at
`1e-6`. What matters is the leak against the probability of the definition
firing at all, not the leak on its own.

That is why a *declared* leak is fine and a stray near zero is not. Whoever
writes `leak=1e-4` can check it against the priors. A `1e-12` inherited from a
conversion cannot be checked by anyone, and since you do not author cells here,
it cannot get in.

## 9. Evidence you do not trust

So far every observation has been of the thing itself. Usually you have a report
about it instead, and the report can be wrong. This is Pearl's virtual evidence.
""")

py("""
camera = speed.add_evidence("camera", p_if=0.90, p_if_not=0.03)
camera
""")

md("""
That hangs a childless node off `speed` and says an observation of this kind is
possible. It asserts nothing yet, and it changes nothing: an unobserved evidence
node is off to one side, so declaring the possibility is free.
""")

py("""
print("before declaring:", round(float(speed.posterior()), 6))
print("after declaring: ", round(float(speed.posterior()), 6))
""")

py("""
for reading in (True, False, None):
    camera.observe(reading)
    print(f"camera.observe({str(reading):5}) -> P(speeding) = "
          f"{float(speed.posterior()):.5f}")
camera.observe(None)
""")

md("""
`None` is the honest third option. "No camera reading" and "the camera says no"
push the answer in opposite directions, and conflating them is the mistake this
is built to prevent.

A node carries at most one of these. Two witnesses are two witness nodes, each
with its own channel, because what you know is not that someone *is* a witness
but that they said something.
""")

py("""
try:
    speed.add_evidence("second camera", p_if=0.8, p_if_not=0.2)
except ValueError as e:
    print(e)
""")

md("""
## 10. Undercutting

An argument can be attacked two ways: by arguing against the conclusion, or by
saying the argument does not apply. The second is an undercut, and it is a gate.

The camera reading is only worth something if the camera was calibrated.
""")

py("""
reading = s.add_variable("The camera recorded a violation")
calibrated = s.add_variable("The camera was calibrated")
calibrated.set_prior(0.80)
for cause in (speed, calibrated):
    cause.causes(reading)

reading.set_cpd(pf.IndependentEvidence(
    baseline=0.02,                       # P(reading) with neither
    weights={speed: log2(40.0)},
    gates=[pf.Gate(calibrated, modulates=speed, weight_when_gated=log2(1.0))],
))
for assignment, dist in reading.cpd.as_table().rows():
    print(assignment, "->", f"{dist[1]:.4f}")
""")

md("""
`baseline` is a probability: P(reading) when nothing is going on. The
likelihood ratios are ratios, not probabilities, and they say how much each
cause multiplies the odds.

`calibrated` never appears in `weights`. A gate source is a parent,
but the library adds it for you with a ratio of 1.0, which is what "contributes
no evidence of its own, only gating" means.

Hard gating is `weight_when_gated=log2(1.0)`, not 0. An undercut removes a reason; it does
not make the conclusion impossible. Watch what the gate does:
""")

py("""
for state in (True, False):
    p = float(speed.posterior({reading: True, calibrated: state}))
    print(f"camera fired, calibrated={str(state):5} -> P(speeding) = {p:.4f}")
""")

md("""
And the gate is what a drawing shows better than any amount of prose. It is not
an arrow into the node. It is a switch sitting on the edge it modulates:
""")

py("""
pf.render(s)
plt.show()
""")

md("""
With the camera uncalibrated, its reading tells you nothing and you fall back to
the prior. That is the undercut.

A gate can also strengthen an edge rather than remove it, since
`weight_when_gated` replaces the edge's weight rather than scaling it. And a node can
carry several gates as long as no two modulate the same edge.
""")

md("""
## 11. Where this stops

Inference is exact. `posterior()` uses variable elimination and `marginals()` uses
a junction tree, and you do not normally pick: the default is `auto` and it is the
right answer unless you have a reason.

What a question costs is the largest **clique** in the graph, not the number of
variables, and those two come apart fast.
""")

py("""
from probability_flow import eliminate

size = 1
for v in s.variables:
    size *= len(v.states)
print(f"this graph: {len(s.variables)} nodes, {size:,} joint states")
print(f"largest clique: {eliminate.cost(s, exceeded)} entries")
print()
print("elimination refuses only when a single clique gets too wide, so a long")
print("chain is cheap however long it is:")

chain = pf.CausalGraph("chain")
previous = None
for i in range(50):
    v = chain.add_variable(f"V{i}")
    if previous is None:
        v.set_prior(0.3)
    else:
        previous.causes(v)
        v.set_cpd({(False,): 0.2, (True,): 0.8})
    previous = v
print(f"  50 nodes, largest clique {eliminate.cost(chain, chain.variables[-1])},",
      f"P = {float(chain.variables[-1].posterior()):.4f}")
""")

md("""
When a clique IS too wide it refuses rather than taking a very long time. There is
no approximate engine to fall back to, which is a choice: everything here is
exact, and an answer you cannot check is not what this library is for.

Also missing, so you do not go looking:

- no form for correlated evidence. Two reports that share a source are not
  independent, and nothing checks that you modelled the shared source.
- no noisy-OR in the logistic sense. `IndependentEvidence` is additive in
  log-odds, which is a different claim.
- no asymmetric structured CPD. A multi-parent causal node that is neither
  additive nor a symmetric operator still writes a full table.
- no removal. You can add nodes, edges and CPDs. Taking one away means building
  the graph again, or editing the document.

## Worth knowing

Short things that come up. Each one stands alone.

### The hypothesis is a question, not a node

Nothing marks a node as the claim under debate. Which node you ask about is an
argument, so there is no field to drift out of step with the structure.
""")

py("""
state = (repr(s) + repr(s.variables) + repr(s.edges())).lower()
absent = not any(w in state for w in ("hypothesis", "root=", "target"))
print("no node type stored anywhere:", absent)
""")

md("""
### Ids are stable, names are not
""")

py("""
doc = s.to_json().replace('"v0"', '"speed"')
renamed = pf.CausalGraph.from_json(doc)
print([v.id for v in renamed.variables])
print("edges still resolve:", renamed["speed"].children[0].name)
""")

md("""
Ids are read-only once a node is in a graph. If you really want to change one,
edit the document and reload it, as above. There is no in-place route, because
the document is the graph.

### Structure before parameters

Declaring a node's parents and then writing one CPD over them is the order that
never surprises anyone. Adding a parent afterwards works, but it either extends
the CPD or clears it, depending on whether extending would mean inventing a
number.
""")

py("""
demo = pf.CausalGraph("extend")
a, b = demo.add_variable("a"), demo.add_variable("b")
a.set_prior(0.3)
b.set_prior(0.4)
c = demo.add_variable("c")
a.causes(c)
c.set_cpd(pf.IndependentEvidence(baseline=0.05, weights={a: log2(9.0)}))
before = float(c.posterior())

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    b.causes(c)
print(caught[0].message)
print(f"\\nP(c) before {before:.6f}, after {float(c.posterior()):.6f}")
""")

md("""
### A definition cannot have an ordinary cause
""")

py("""
weather2 = s.add_variable("It was raining")
weather2.set_prior(0.3)
try:
    weather2.causes(exceeded)
except ValueError as e:
    print(e)
""")

md("""
### Two undercutters on one conclusion

Gates are one per edge, not one per node, so this needs no workaround.
""")

py("""
two = pf.CausalGraph("two undercutters")
arg_a, arg_b = two.add_variable("A"), two.add_variable("B")
u1, u2 = two.add_variable("U1"), two.add_variable("U2")
for v in (arg_a, arg_b, u1, u2):
    v.set_prior(0.5)
h = two.add_variable("H")
for v in (arg_a, arg_b, u1, u2):
    v.causes(h)
h.set_cpd(pf.IndependentEvidence(
    baseline=0.05,
    weights={arg_a: log2(8.0), arg_b: log2(6.0)},
    gates=[pf.Gate(u1, modulates=arg_a), pf.Gate(u2, modulates=arg_b)],
))
for label, s1, s2 in (("neither fires", False, False), ("U1 fires    ", True, False),
                      ("U2 fires    ", False, True), ("both fire   ", True, True)):
    obs = {arg_a: True, arg_b: True, u1: s1, u2: s2}
    print(f"{label}: {float(h.posterior(obs)):.4f}")
""")

md("""
### Partial reveal of a definition

Showing a judge part of a definition gives the operator over what was shown, with
whatever was not shown averaged over at its implicit prior.
""")

py("""
full = pf.logical.And(over=[speed, limit]).for_child(exceeded)
print("full:", [p.name for p in full.parents])

shown = full.partially_revealed([speed], unrevealed_q={limit.id: 0.5})
print("shown one:", [p.name for p in shown.parents])
for assignment, dist in shown.rows():
    print(" ", assignment, "->", f"{dist[1]:.6f}")
""")

md("""
The result is a **table over what was shown**, not an `And` over it. With
`limit` hidden at `q = 0.5`, the row where `speed` is true comes out at `0.5`:
the conjunction holds exactly when the hidden half does, and half the time is
what `q = 0.5` means. Dropping the hidden term instead would have answered
`1.0`, quietly asserting the limit *was* 30 mph, which nobody said.
""")

md("""
### Observing a node, versus observing a report about it
""")

py("""
print("speed.observe(True)        ->", round(float(limit.posterior({speed: True})), 4))
print("camera.observe(True)       ->", round(float(limit.posterior({camera: True})), 4))
""")

md("""
### `if node.observed` is never safe

`None` and `False` are both falsy, and so is an outcome of `0` or `""`. Use
`is_observed`.
""")

py("""
numeric = pf.CausalGraph("falsy")
n = numeric.add_variable("Count", states=(0, 1, 2))
n.set_prior((0.5, 0.3, 0.2))
n.observe(0)
print("bool(n.observed):", bool(n.observed), " n.is_observed:", n.is_observed)
""")

# ===========================================================================

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}
        if kind == "md" else
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": src.splitlines(True)}
        for kind, src in CELLS
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = pathlib.Path(__file__).parent / "tutorial.ipynb"
out.write_text(json.dumps(nb, indent=1) + "\n")
code = sum(1 for k, _ in CELLS if k == "py")
print(f"wrote {out}: {len(CELLS)} cells ({code} code, {len(CELLS) - code} markdown)")

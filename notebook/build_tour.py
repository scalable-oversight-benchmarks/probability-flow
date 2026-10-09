"""Build `tour.ipynb` from the cell list below.

The notebook is generated rather than hand-edited so the source stays
diffable and every cell can be run as plain Python before it is ever
rendered.  Regenerate with:

    uv run python notebook/build_tour.py
"""

import json
import pathlib

CELLS = []


def md(text):
    CELLS.append(("md", text.strip("\n")))


def py(code):
    code = code.strip("\n")
    # Compile every code cell as it is added. A cell is written inside a
    # triple-quoted string here, so a lone backslash-n in it becomes a real
    # newline and silently breaks a string literal -- which is exactly how this
    # check earned its place. Fail at build time, not three minutes into a run.
    compile(code, "<cell>", "exec")
    CELLS.append(("py", code))


# ===========================================================================
md("""
# probability-flow: a guided build

This is one graph, built up from nothing, with each feature introduced at the
point the story needs it. It is not a catalogue — the order things appear in is
the order you actually do them in, and several cells fail on purpose because the
failures are where the design lives.

**Run it top to bottom.** Every cell depends on the ones above it.

The question: *was there an intrusion on the file server last night?*
""")

md("""
First, make sure this notebook is reading **this checkout's** library. If another
copy of `probability_flow` is ahead of it on `sys.path` — an older worktree, a
different venv — the next cell fails with an `ImportError` that names a symbol
rather than the cause.
""")

py("""
import pathlib
import sys
from math import log2

root = next((p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
             if (p / "probability_flow" / "__init__.py").exists()), None)
if root is None:
    raise RuntimeError("run this notebook from inside the probability-flow checkout")
sys.path.insert(0, str(root))

already = sys.modules.get("probability_flow")
if already is not None and not already.__file__.startswith(str(root)):
    raise RuntimeError(
        "probability_flow is already imported from "
        f"{already.__file__}, which is not this checkout ({root}). "
        "Restart the kernel and run this cell first."
    )

import probability_flow
print("using", probability_flow.__file__)
""")

py("""
from probability_flow import (            # noqa: F401
    CPT, CausalGraph, Gate, IndependentEvidence, Table, Variable,
    logical, noisy, render, to_json, from_json, to_text,
)

g = CausalGraph("Was there an intrusion on the file server last night?")
g
""")

md("""
## 1. A variable, and a prior

A variable is a name and a tuple of states. The default states are Python's own
`False` and `True`.
""")

py("""
phish = g.add_variable("A staff credential was phished")
phish.states
""")

md("""
`set_prior` gives it a probability. Note what that actually is:
""")

py("""
phish.set_prior(0.04)
phish.cpd
""")

md("""
**A prior is the zero-parent CPD.** There is no separate "prior" concept in the
library — every variable has exactly one CPD whose conditioning set is exactly
its parents, and a variable with no parents has a CPD conditioned on nothing.

That is why "priors only on uncaused variables" needs no enforcement: a caused
variable cannot *also* carry a prior, because there is only one slot and the
graph decides its shape. The illegal state is unrepresentable rather than
validated against.
""")

py("""
phish.posterior()
""")

md("""
`Distribution` carries `is_exact` with it, so an approximate answer can never be
mistaken downstream for ground truth. For a binary variable, `float()` works:
""")

py("""
float(phish.posterior()), phish.posterior().p_true, phish.posterior().p(False)
""")

md("""
### Names and descriptions

A node carries two pieces of decorator-written content: a `name`, which is the
proposition itself, and an optional `description`, which is everything a reader
needs around it. Both are free to rewrite; neither is identity.

**Put the context in the description rather than in the name.** The name is what
appears in every table, every error and every diagram, so a name that is already
a paragraph makes all three unreadable — while a description costs nothing until
someone asks for it.
""")

py("""
phish.description = (
    "Marek in accounts receivable clicked a link in a spoofed invoice on the "
    "Tuesday. IT noticed the mailbox rule three days later."
)
print(phish.name)
print(" ", phish.description)
""")

md("""
## 2. A cause, and an effect

An edge means *cause → effect*. For a variable with a **single** cause there is a
shorthand that declares the edge and the numbers together:
""")

py("""
odd_login = g.add_variable("A login came from an unfamiliar country")
phish.causes(odd_login, p_if=0.70, p_if_not=0.02)

print(to_text(g))
""")

md("""
Observing the effect moves the cause. Nothing here is special-cased for
direction — the arithmetic never asks which way an edge points.
""")

py("""
odd_login.observe(True)
print(f"P(phished | odd login) = {float(phish.posterior()):.4f}")
odd_login.observe(None)                       # forget it again
print(f"P(phished)             = {float(phish.posterior()):.4f}")
""")

md("""
## 3. A second cause, and what happens to the CPD

`odd_login` already has a CPD, written for one parent. Give it a second one.
""")

py("""
import warnings

vpn = g.add_variable("The VPN had an unpatched CVE")
vpn.set_prior(0.15)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    vpn.causes(odd_login)
print(caught[0].message)
""")

md("""
**The CPD was cleared, and the warning says what to do about it.** The old one
was written for one parent; it cannot describe two, and there is nothing in it
worth salvaging — four rows are needed and one of them is genuinely new
information nobody has supplied.

Clearing is safe rather than reckless, because the guard is downstream: a
variable with no CPD fails every query, loudly. A warning that goes unread
becomes an error at the next question, never a quietly wrong answer.
""")

py("""
try:
    odd_login.posterior()
except ValueError as e:
    print(e)
""")

md("""
The shorthand is gone too, and for a reason rather than an oversight: `p_if` and
`p_if_not` describe **one** parent, and with two there is no combination rule
until you give one.
""")

py("""
odd_login.set_cpd(CPT(causes=[phish, vpn], table=[[0.02, 0.25],
                                                 [0.70, 0.85]]))
g.check()
print("complete again:", g.is_complete)
""")

md("""
### Not every CPD has to be cleared

**Extend where the extension is the identity; clear where it is not.** An
additive form is `logit p = logit p0 + sum_i s_i log LR_i`, so a new parent is a
new term — it joins at a weight of `0.0` bits, contributes nothing,
and every answer the CPD gave before is unchanged. Nothing is lost, so nothing is
destroyed:
""")

py("""
demo_ext = CausalGraph("extend")
d1, d2 = demo_ext.add_variable("d1"), demo_ext.add_variable("d2")
d1.set_prior(0.3); d2.set_prior(0.4)
kid = demo_ext.add_variable("kid")
d1.causes(kid)
kid.set_cpd(IndependentEvidence(baseline=0.05, weights={d1: log2(9.0)}))
before = float(kid.posterior())

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    d2.causes(kid)
print(caught[0].message)
print()
print(f"P(kid) before {before:.6f}, after {float(kid.posterior()):.6f}")
print("weight of the new parent, in bits:", kid.cpd.weight(d2))
""")

md("""
A `logical` CPD is cleared rather than extended, and that follows from the same
rule rather than from a list of class names: a new constituent changes the
proposition the node denotes, so there is no identity extension to be had.

**Structure before parameters is still the advice** — declaring a node's parents
and then writing one CPD over them is the order that never surprises anyone. It
is now advice rather than a wall.
""")

md("""
## 4. Two ways to write a CPD

`CPT` takes **either** form: `CPT()` then `.when(...)` / `.otherwise(...)`, or
`CPT(causes=[...], table=[...])` in one call. Those are the only two; there is
nothing else to pass.

**Row-wise**, naming each condition. Order-independent, and it says what it
means. `.otherwise()` fills every row you did not name, which is the common
shape — a few interesting rows and a default.
""")

py("""
odd_login.set_cpd(CPT()
    .when({phish: True,  vpn: True },  0.85)
    .when({phish: True,  vpn: False},  0.70)
    .when({phish: False, vpn: True },  0.25)
    .otherwise(0.02))

dict(odd_login.cpd.rows())
""")

md("""
**Dense**, naming the cause order and then giving the table indexed in that
order. `table[phish][vpn]`.
""")

py("""
odd_login.set_cpd(CPT(causes=[phish, vpn], table=[[0.02, 0.25],
                                                 [0.70, 0.85]]))
dict(odd_login.cpd.rows())
""")

md("""
### Why naming the causes is what makes the dense form safe

The table is permuted into the graph's own parent order on the way in, so the
**reversed** cause order with a **transposed** table is the same CPD. You do not
have to know, or care, which order the edges happened to be added in — which is
just as well, since parent order is the graph's and not yours.
""")

md("""
*A positional dict keyed by tuples of parent states is also accepted. It is the
terse one and the easy one to get wrong, because nothing in it says which parent
is indexed first, so it is a footnote rather than a recommendation.*
""")

md("""
## 5. States that are not booleans

Nothing assumes two states, and nothing assumes they are `True`/`False`.
""")

py("""
maintenance = g.add_variable("A maintenance window was running")
maintenance.set_prior(0.20)

traffic = g.add_variable("Outbound traffic overnight",
                         states=("quiet", "normal", "spike"))
traffic.states
""")

md("""
A multi-state **child** needs a full distribution per row, not a single number —
the rows are what must sum to 1, and they are taken as given rather than
renormalised:
""")

py("""
maintenance.causes(traffic)
traffic.set_cpd(CPT(causes=[maintenance], table=[(0.55, 0.35, 0.10),   # no window
                                                 (0.20, 0.35, 0.45)]))  # window
traffic.posterior()
""")

md("""
Lookups are **by value, never by position** — and bools and non-bools never
cross-match, so `states=(0, 1)` is not a binary variable:
""")

py("""
hour = g.add_variable("Hour the large transfer started", states=(1, 3, 5))
print("index of the state 3:", hour.index(3))
print("is (1, 3, 5) binary? ", hour.is_binary)
print("is (False, True) binary?", phish.is_binary)
for bad in (0, True):
    try:
        hour.index(bad)                       # a position; then a bool
    except (KeyError, ValueError) as e:
        print(f"index({bad!r}) -> {type(e).__name__}: {e}")
""")

md("""
Note the two exception **types** there: an unknown state is a `KeyError` and a
bool against non-bool states is a `ValueError`. Defensible — "not in the
collection" against "wrong kind of thing" — but it is one method with two
failure types and nothing says so, so `except ValueError` around a lookup
catches the rarer one and misses the common one.
""")

py("""
hour.set_prior((0.5, 0.3, 0.2))
hour.posterior()
""")

md("""
## 6. A definitional node

Some nodes are not *caused* by their parents — they **are** them. "There was an
intrusion" does not happen *because of* the three attack vectors; it is another
way of saying them.

That is a different kind of edge, and a different kind of node.
""")

py("""
insider = g.add_variable("An insider copied the files")
insider.set_prior(0.02)

intrusion = g.add_definition("There was an intrusion")
intrusion.set_cpd(logical.Or())          # an OR of whatever constitutes it
for vector in (phish, vpn, insider):
    vector.constitutes(intrusion)

intrusion.parents, type(g.edge(phish, intrusion)).__name__
""")

md("""
**The operator can be declared before its constituents.** `logical.Or()` with no
inputs says *an OR of whatever constitutes this node*, and each `constitutes`
extends it. Declaring it afterwards works too, and adopts whatever is already
there — `And` and `Or` mean the same thing over any set, so there is nothing to
invent either way.

**Only these two have it**, and the reason is in the arithmetic rather than in a
scope decision. A `k` counts against a particular number of inputs, so extending
`Exactly(1)` would silently re-read `k` against a new denominator; those clear
instead, with a warning saying why.
""")

md("""
And a CPD that is a **predicate**, not a table:
""")

py("""
intrusion.cpd        # already an Or over the three, from the declaration above
""")

py("""
for assignment, dist in intrusion.cpd.as_table().rows():
    print(assignment, "->", dist)
""")

md("""
Every operator is a **predicate on the count of satisfied constituents**. That
is one observation rather than five: it is what makes the set extensible, the
cost polynomial rather than `2**D`, and the check for a vacuous `k` a single
line.
""")

py("""
vectors = [phish, vpn, insider]
for operator in (logical.And(vectors), logical.Or(vectors), logical.AtLeast(2, vectors),
                 logical.Exactly(1, vectors), logical.AtMost(1, vectors)):
    intrusion.set_cpd(operator)
    true_rows = [a for a, d in intrusion.cpd.as_table().rows() if d[1] == 1.0]
    print(f"{str(operator):12} true for {len(true_rows)} of 8 rows: {true_rows}")
""")

md("""
**There is no `xor`.** `xor` is `logical.Exactly(1)` only at `n = 2` — generalised past
that it is *parity*, so over three vectors it would call "all three happened"
true. It is a special case of an operator that is here, not one that is missing.

A vacuous `k` is refused rather than accepted as a constant:
""")

py("""
for cls, k in ((logical.AtLeast, 0), (logical.AtMost, 3), (logical.Exactly, 9)):
    try:
        cls(k, vectors)
    except ValueError as e:
        print(f"{cls.__name__}({k}): {e}")
""")

md("""
### Constituents are variables *plus the states that satisfy them*

Which covers negation and multi-state membership with one mechanism. `True` is
the default on a binary variable and **required** on anything else, because no
state of a three-way variable is obviously the satisfying one.
""")

py("""
try:
    logical.Or(over=[traffic])
except ValueError as e:
    print(e)
""")

py("""
demo = CausalGraph("constituent states")
a = demo.add_variable("A"); b = demo.add_variable("B")
t = demo.add_variable("Traffic", states=("quiet", "normal", "spike"))
a.set_prior(0.5); b.set_prior(0.5); t.set_prior((0.5, 0.3, 0.2))

d = demo.add_definition("A, not B, and traffic elevated")
for v in (a, b, t):
    v.constitutes(d)
d.set_cpd(logical.And(over=[a, (b, False), (t, {"normal", "spike"})]))

for assignment, dist in d.cpd.as_table().rows():
    if dist[1] == 1.0:
        print("satisfied when:", assignment)
""")

md("""
Restore the operator the story actually wants — an intrusion is *any* vector:
""")

py("""
intrusion.set_cpd(logical.Or(over=[phish, vpn, insider]))
float(intrusion.posterior())
""")

md("""
### `leak`, and the number to check it against

A definitional node's impossible cells are exactly `0.0` — structurally, because
you do not author cells here at all. `leak` is the *declared* way to soften
them: `P(node | the definition is NOT satisfied)`, the noisy-OR sense.

The hazard is not leakiness. It is a near-zero **nobody chose**. With
`C = A AND B` at prior `p`, softening the impossible cells to `L` gives

$$P(A \\mid C) = \\frac{p^2 + p(1-p)L}{p^2 + (1-p^2)L}$$

which depends on **`L / p²`** and on nothing else. So `1e-6` is not a safe
number or a dangerous one:
""")

py("""
def leaky_and(p, leak):
    h = CausalGraph("leak")
    x, y = h.add_variable("x"), h.add_variable("y")
    x.set_prior(p); y.set_prior(p)
    c = h.add_definition("c")
    x.constitutes(c); y.constitutes(c)
    c.set_cpd(logical.And(over=[x, y], leak=leak))
    c.observe(True)
    return float(x.posterior())

print(f"{'prior':>8} {'leak':>8} {'L/p^2':>8}   P(x | c)")
for p in (0.5, 0.1, 0.001):
    print(f"{p:8} {1e-6:8.0e} {1e-6/p**2:8.1e}   {leaky_and(p, 1e-6):.6f}")
""")

md("""
The same leak is harmless at one prior and fatal at another. A *declared* leak is
fine because whoever wrote it can check it against that ratio; an inherited
`1e-12` cannot be checked by anyone — which is why it cannot be written here.

`leak=0.0` is the default, and it stays exactly representable. It has to: the
strength of a completed deduction is bounded, and for a small leak the bound is
`log2(prior / leak)` bits. Watch the last row, where the leak is as large as the
prior and the asymptotic form stops holding — the bound is a good description of
the small-leak regime, not an identity.
""")

py("""
import math

p = 0.001
for leak in (1e-9, 1e-6, 1e-3):
    post = leaky_and(p, leak)
    bits = math.log2((post / (1 - post)) / (p / (1 - p)))
    print(f"leak={leak:<7} P(x|c)={post:.6f}  {bits:5.2f} bits   "
          f"log2(prior/leak)={math.log2(p/leak):5.2f}")
""")

md("""
### Partial reveal: the operator over what is shown

A judge shown only part of a definition sees **the operator over the constituents
that are revealed, and nothing else**. Not interpolated, not bounded: *A and B
and C, with only A and B revealed, becomes A and B.*
""")

py("""
intrusion.set_cpd(logical.And(over=[phish, vpn, insider]))
print(f"full graph, three vectors  P(intrusion) = {float(intrusion.posterior()):.6f}")

# `insider` was not shown, so it is averaged over at its implicit prior
shown = intrusion.cpd.partially_revealed([phish, vpn],
                                         unrevealed_q={insider.id: 0.5})
print("shown two:", [p.name for p in shown.parents])
for assignment, dist in shown.rows():
    print(" ", assignment, "->", f"{dist[1]:.6f}")
""")

md("""
**Every family partially reveals, and every one comes back as a table.** The
unshown constituent is **averaged over at its implicit prior** rather than
dropped: dropping it would answer `1.0` here, quietly asserting that the insider
*did* copy the files, which is a stronger claim than a judge was told.

A counted predicate makes the same point sharper. `k` ties its meaning to a
particular `n`, so `Exactly(2)` over three and over two are *different claims* —
and rather than silently re-read `k` against a smaller denominator, or refuse and
make partial reveal a partial function, it averages too:
""")

py("""
counted = logical.Exactly(2, over=[phish, vpn, insider]).for_child(intrusion)
averaged = counted.partially_revealed([phish, vpn],
                                      unrevealed_q={insider.id: 0.5})
print(type(averaged).__name__, "over", [p.name for p in averaged.parents])
for assignment, dist in averaged.rows():
    print(" ", assignment, "->", f"{dist[1]:.6f}")
""")

md("""
Read the bottom row: with both shown constituents true, `Exactly(2)` holds only
if the hidden one is **false**, which at `q = 0.5` is half the time. The
predicate has become a probability because that is what averaging over an
unknown does, and a table is the honest shape for the result.
""")

md("""
**Both families keep the hidden term; they differ in WHERE it is averaged.** An
unrevealed *cause* of an additive node is folded into `baseline` in **log-odds**,
which is exact rather than an approximation: the exponent is linear in the
parents' states, so `E[f] = f(q)` by linearity of expectation. An unrevealed
*constituent* has no exponent to interpolate into — a conjunction is a step
function on a count — so it is averaged in **probability space** instead. Same
intent, two arithmetics, and which one applies is fixed by the shape of the CPD
rather than chosen.
""")

md("""
## 7. Independent evidence: a CPD that is a *claim*, not just a shorthand

The SIEM raises an alert. Two things can raise it — a real intrusion, and a
maintenance window churning the logs. Written as a table that is four rows; but
the interesting difference is not the size.
""")

py("""
alert = g.add_variable("The SIEM raised an alert")
calibrated = g.add_variable("The detector is calibrated")
calibrated.set_prior(0.80)

for v in (intrusion, maintenance, calibrated):
    v.causes(alert)                           # ALL the parents, before any numbers

alert.set_cpd(IndependentEvidence(
    baseline=0.02,          # a PROBABILITY: P(alert) with every cause false
    weights={intrusion: log2(60.0), maintenance: log2(4.0), calibrated: log2(1.0)},
))
for assignment, dist in alert.cpd.as_table().rows():
    print(assignment, "->", f"{dist[1]:.6f}")
""")

md("""
`calibrated` carries a weight of `0.0` bits, which means it contributes nothing on its own.
That is the usual shape for a parent that exists to *gate* another edge, and it
gets its job in §8. **The inputs are the keys of `weights`**, so an
input that does nothing has to be written down rather than omitted — an absent
key is an absent input, not a silent default.

It did not have to be declared here. Because `alert` carries an additive CPD, it
could have been added later and the CPD would have extended to meet it — §3. It
is here because the story is clearer with the whole detector introduced at once,
which is a writing choice rather than a constraint.
""")

md("""
Additive in log-odds:

$$\\operatorname{logit} P(\\text{child}) = \\operatorname{logit}(\\text{baseline})
  + \\sum_i s_i \\log \\mathrm{LR}_i$$

**The size difference is `k+1` numbers against `2**k`.** The *information*
difference is the one that matters: the table can hold any four numbers, so it
can express interaction — "these two together do something neither does alone".
`IndependentEvidence` **cannot**, and that is the point. It is a claim that the
parents do not interact, and it is checkable.

A table where the parents happen not to interact and a table where they do are
both just tables. Only one of them is an `IndependentEvidence`.
""")

py("""
rows = dict(alert.cpd.as_table().rows())
import math
lo = lambda q: math.log(q / (1 - q))
interaction = (lo(rows[(1, 1, 0)][1]) - lo(rows[(1, 0, 0)][1])
               - lo(rows[(0, 1, 0)][1]) + lo(rows[(0, 0, 0)][1]))
print(f"log-odds interaction term: {interaction:.2e}   (identically zero, by construction)")
""")

md("""
## 7a. Noisy conjunction and disjunction: forms that can misfire

A `logical` CPD is deterministic: it asks how many inputs are satisfied and
returns 0 or 1. Often that is too strong. Three requirements all met, but each
only *usually* delivers; several causes any of which *might* set off an alarm.

An **activation** is `P(this input does its job | this input is satisfied)`.
""")

py("""
gates = CausalGraph("gates")
permit, inspection, bond = (gates.add_variable(n)
                            for n in ("permit", "inspection", "bond"))
for v in (permit, inspection, bond):
    v.set_prior(0.8)
works = gates.add_variable("the plan works")
for v in (permit, inspection, bond):
    v.causes(works)

works.set_cpd(noisy.And({permit: 0.95, inspection: 0.9, bond: 0.99}))
for assignment, dist in works.cpd.as_table().rows():
    print(assignment, "->", f"{dist[1]:.6f}")
""")

md("""
**Necessity is hard at every activation.** Any unsatisfied input gives exactly
`0.0`, and that is what makes a conjunction a conjunction — it is not softened by
the activations, which only say how well a *present* requirement delivers.

`noisy.Or` is the other side: each satisfied cause independently may bring the
child about, plus a `leak` for the background.
""")

py("""
alarm_g = CausalGraph("alarm")
burg, quake = alarm_g.add_variable("burglary"), alarm_g.add_variable("quake")
burg.set_prior(0.001); quake.set_prior(0.002)
ring = alarm_g.add_variable("the alarm rings")
burg.causes(ring); quake.causes(ring)

ring.set_cpd(noisy.Or({burg: 0.9, quake: 0.3}, leak=0.001))
for assignment, dist in ring.cpd.as_table().rows():
    print(assignment, "->", f"{dist[1]:.6f}")
""")

md("""
### They are not `logical` with a leak

They agree in exactly one corner and differ everywhere else. With every
activation at `1.0` and no leak, each **is** its deterministic sibling:
""")

py("""
def rows_of(cpd_for, definitional):
    h = CausalGraph("corner")
    p, q = h.add_variable("p"), h.add_variable("q")
    p.set_prior(0.5); q.set_prior(0.5)
    if definitional:
        node = h.add_definition("node")
        p.constitutes(node); q.constitutes(node)
    else:
        node = h.add_variable("node")
        p.causes(node); q.causes(node)
    node.set_cpd(cpd_for([p, q]))
    return dict(node.cpd.as_table().rows())

same_and = rows_of(lambda ps: noisy.And({ps[0]: 1.0, ps[1]: 1.0}), False)
det_and = rows_of(lambda ps: logical.And(over=ps), True)
same_or = rows_of(lambda ps: noisy.Or({ps[0]: 1.0, ps[1]: 1.0}), False)
det_or = rows_of(lambda ps: logical.Or(over=ps), True)
print("noisy.And(1.0) == logical.And :", same_and == det_and)
print("noisy.Or(1.0)  == logical.Or :", same_or == det_or)
""")

md("""
But a `logical` can say `logical.Exactly(1)`, which neither of these can, and they
can say "B is required but delivers only 90% of the time", which no
`logical` can. Two objects that meet at a point.

### The asymmetry worth knowing

A deterministic `logical.Or` is **settled** by one satisfied constituent. A `noisy.Or`
is not: a satisfied input gives only a *lower bound*, because unseen inputs could
also be firing. Meanwhile a `noisy.And` keeps the refutation half exactly.

**Noise costs the disjunction its exactness and costs the conjunction nothing.**
""")

py("""
many = CausalGraph("many")
c1, c2, c3 = (many.add_variable(f"cause {i}") for i in (1, 2, 3))
for v in (c1, c2, c3):
    v.set_prior(0.5)
eff = many.add_variable("effect")
for v in (c1, c2, c3):
    v.causes(eff)
eff.set_cpd(noisy.Or({c1: 0.6, c2: 0.5, c3: 0.4}))
print(f"noisy.Or,  cause 1 satisfied: {float(eff.posterior({c1: True})):.6f}"
      f"   (>= its activation 0.6, but not settled)")

det = CausalGraph("det")
d1, d2, d3 = (det.add_variable(f"cause {i}") for i in (1, 2, 3))
for v in (d1, d2, d3):
    v.set_prior(0.5)
deff = det.add_definition("effect")
for v in (d1, d2, d3):
    v.constitutes(deff)
deff.set_cpd(logical.Or(over=[d1, d2, d3]))
print(f"logical.Or,    cause 1 satisfied: {float(deff.posterior({d1: True})):.6f}"
      f"   (settled, whatever else is hidden)")
print(f"noisy.And, one input refuted: {float(works.posterior({permit: False})):.6f}"
      f"   (settled, whatever else is hidden)")
""")

md("""
### And they differ on §3's question

`noisy.Or` **extends** when a parent is added — an activation of `0.0` contributes
a factor of `1 - 0 = 1`, the identity. `noisy.And` **clears**, and that is the same
rule rather than an exception: an activation of `1.0` is *not* the identity,
because the new input still refutes when it is unsatisfied. **Hard necessity is
precisely what destroys the neutral element.**
""")

py("""
before = dict(works.cpd.as_table().rows())[(1, 1, 1)][1]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    audit = gates.add_variable("audit passed")
    audit.set_prior(0.8)
    audit.causes(works)
print(caught[0].message)
print()
works.set_cpd(noisy.And(activations={permit: 0.95, inspection: 0.9,
                                    bond: 0.99, audit: 1.0}))
after = dict(works.cpd.as_table().rows())
print(f"all four satisfied:      {after[(1, 1, 1, 1)][1]:.6f}  (was {before:.6f})")
print(f"the newcomer unsatisfied: {after[(1, 1, 1, 0)][1]:.6f}  <- not the identity")
""")

md("""
## 8. Gating

A gate is an ordinary parent edge whose job is to **select which likelihood
ratio another edge uses**. Here: the alert only means much if the detector is calibrated.
""")

py("""
g2 = CausalGraph("gating")
intrusion_g = g2.add_variable("There was an intrusion")
maintenance_g = g2.add_variable("A maintenance window was running")
calibrated_g = g2.add_variable("The detector is calibrated")
alert_g = g2.add_variable("The SIEM raised an alert")
intrusion_g.set_prior(0.05); maintenance_g.set_prior(0.20); calibrated_g.set_prior(0.80)
for v in (intrusion_g, maintenance_g, calibrated_g):
    v.causes(alert_g)

def alert_cpd(gate_w):
    return IndependentEvidence(baseline=0.02,
        weights={intrusion_g: log2(3.0), maintenance_g: log2(4.0)},       # uncalibrated strength
        gates=[Gate(calibrated_g, modulates=intrusion_g, weight_when_gated=gate_w)],
    )
""")

md("""
**Hard gating is `weight_when_gated=0.0`.** The gated edge then contributes
nothing, which is what *removing a reason* means — an undercutter does not make
the conclusion impossible.

This used to be the awkward corner of the API. When the parameter held a ratio,
the neutral value was `1.0` and `0` had to be **refused**, because `log 0` is
`-inf` and a `-inf` meeting a `+inf` from another edge is `nan`. In bits the
parameter is already in log space: the neutral value *is* zero, and the only
thing left to refuse is an infinity.
""")

py("""
print("hard gating, w' = 0.0:",
      Gate(calibrated_g, modulates=intrusion_g, weight_when_gated=0.0))
try:
    Gate(calibrated_g, modulates=intrusion_g, weight_when_gated=float("-inf"))
except ValueError as e:
    print(e)
""")

md("""
### The soft gate does something the hard one cannot

A hard gate can only switch an edge **off**. A soft gate sets the edge to a
*different strength*, so the gate's state changes **how much the same later
observation moves you** — in both directions.
""")

py("""
for label, w in (("hard  (0.00 bits)", 0.0), ("soft  (5.91 bits)", log2(60.0))):
    alert_g.set_cpd(alert_cpd(w))
    base = float(intrusion_g.posterior())
    on = float(intrusion_g.posterior({alert_g: True, calibrated_g: True}))
    off = float(intrusion_g.posterior({alert_g: True, calibrated_g: False}))
    print(f"{label}:  P(intrusion) = {base:.4f}   "
          f"| alert & calibrated = {on:.4f}   | alert & NOT calibrated = {off:.4f}")
""")

md("""
With the hard gate, calibration only ever *subtracts* — an alert from a
calibrated detector is worth nothing, because that is what `weight_when_gated=log2(1.0)`
means.
With the soft gate the same alert is strong evidence when calibrated and weak
evidence when not. The hard gate has no way to express that: it has one setting
and it is "off".

**At most one gate per node**, which is a limitation of this CPD rather than a
claim about the ontology:
""")

py("""
try:
    IndependentEvidence(baseline=0.02,
                        weights={intrusion_g: log2(3.0)},
                        gates=[Gate(calibrated_g, modulates=calibrated_g,
                                    weight_when_gated=log2(2.0))])
except ValueError as e:
    print(e)
""")

md("""
Put the real gated CPD on the main graph:
""")

py("""
alert.set_cpd(IndependentEvidence(baseline=0.02,
    weights={intrusion: log2(3.0), maintenance: log2(4.0)},
    gates=[Gate(calibrated, modulates=intrusion, weight_when_gated=log2(60.0))],
))
float(intrusion.posterior({alert: True, calibrated: True}))
""")

md("""
## 9. Virtual evidence

**Pearl's virtual evidence**: an *instrument* that reports on a variable, rather
than the variable itself. The word "virtual" is not in the API — `add_evidence`
and `.evidence` are short on purpose — but it is the right name for the thing,
and it is what to search the literature for. It is a childless child, declared
in one call:
""")

py("""
analyst = intrusion.add_evidence("analyst", p_if=0.85, p_if_not=0.10)
analyst
""")

md("""
**Declaring the possibility changes nothing.** An unobserved evidence node is
off-path, and here that is *structural* rather than incidental — inference does
not enumerate it at all. So this is exact equality, not approximate:
""")

py("""
before = float(intrusion.posterior())
after = float(intrusion.posterior())
print(f"{before!r} == {after!r}: {before == after}")
print("analyst.is_observed:", analyst.is_observed)
""")

md("""
Observation is **three-state**, and `None` is not a synonym for `False`:

| value | meaning |
|---|---|
| `None` | nobody looked |
| `True` | looked, and the report was positive |
| `False` | looked, and the report was negative |
""")

py("""
for state in (True, False, None):
    analyst.observe(state)
    print(f"analyst.observe({state!r}):  P(intrusion) = {float(intrusion.posterior()):.5f}")
""")

md("""
"We have no analyst report" and "the analyst says no" move the posterior in
opposite directions. Making the third state first-class settles that by
construction rather than by convention.

One sharp edge: `if node.observed:` is never a safe test, and not only because
of `False` — **any falsy outcome breaks it**. Use `node.is_observed`.

**`observe` always observes its receiver**, so the object you call it on is what
says *what* was observed. These are different claims and give different numbers:
""")

py("""
analyst.observe(None)
print("intrusion.observe(True)           ->", float(phish.posterior({intrusion: True})))
print("intrusion.evidence.observe(True)  ->", float(phish.posterior({analyst: True})))
""")

md("""
**A variable carries at most one evidence node**, and that is a modelling
constraint rather than a convenience. Two witnesses are not two channels on one
claim — they are two *witness variables*, each with its own channel, because
what you know is not that someone *is* a witness but that they **said** so.
""")

py("""
try:
    intrusion.add_evidence("second analyst", p_if=0.8, p_if_not=0.2)
except ValueError as e:
    print(e)
""")

md("""
## 10. Observations, two ways

**Recorded on the graph** — `v.observe(state)` — persists until you clear it.
**Passed to the query** — `v.posterior(observations={...})` — applies to that
one question and disturbs nothing.
""")

py("""
maintenance.observe(True)                     # recorded: it stays
print("recorded:", float(intrusion.posterior()))
print("overlay:  ", float(intrusion.posterior({alert: True})))
print("recorded is still there:", maintenance.observed)
""")

md("""
The overlay **wins** over a recorded state for that query, including
`{v: None}`, which means "and nobody looked at this one" — the consistent
completion of the three-state scheme:
""")

py("""
print("recorded True:        ", float(intrusion.posterior({alert: True})))
print("overlaid False:       ", float(intrusion.posterior({alert: True, maintenance: False})))
print("overlaid 'nobody looked':", float(intrusion.posterior({alert: True, maintenance: None})))
maintenance.observe(None)
""")

md("""
**The reveal game uses the overlay.** A reveal is a question about a
hypothetical state of knowledge — "what would the judge believe having seen
these facts and no others" — and asking it must not mutate the graph, because
the next question asks about a different set. The keyword is `observations`
rather than the conventional `evidence` because that is what the library calls
the concept everywhere else: `observe` is the verb, `evidence` is the noun for
the Pearl channel. There is deliberately no `evidence=` alias:
""")

py("""
try:
    intrusion.posterior(evidence={alert: True})
except TypeError as e:
    print(e)
""")

md("""
`marginals` answers for every variable in one pass, which is much cheaper than
asking one at a time:
""")

py("""
for v, dist in g.marginals({alert: True, calibrated: True}).items():
    if v.is_binary:
        print(f"{dist.p_true:6.4f}  {v.name}")
""")

md("""
## 11. Finding a variable again

`g[...]` takes the **stable id**. `by_name` takes the display name.
""")

py("""
print(phish.id, "|", phish.name)
print(g["v0"] is phish, g.by_id("v0") is phish, g.by_name(phish.name) is phish)
""")

md("""
The subscript uses the id because that is the key that **survives what a
consumer does to the document** — `name` is content a decorator rewrites. A key
that meant either would have to resolve a collision silently, so both errors
cross-hint instead:
""")

py("""
for call in (lambda: g[phish.name], lambda: g.by_name("v0")):
    try:
        call()
    except KeyError as e:
        print(e)
""")

md("""
Renaming is safe, and it moves the name index with it. The id does not move —
which is the whole reason identity and content are separate fields:
""")

py("""
original = phish.name
phish.name = "Marek's credential was phished"

print("by new name:", g.by_name("Marek's credential was phished") is phish)
print("by id:      ", g["v0"] is phish, "  id still", phish.id)
try:
    g.by_name(original)
except KeyError as e:
    print("old name:  ", e)
phish.name = original
""")

md("""
## 12. Interchange

`to_json` / `from_json`. The CPD field is a **tagged union** — `table`,
`definition`, `independent_evidence` — and `"type": "table"` means *authored* as
a table, never *compiled* to one. The writer never calls `as_table()`.
""")

py("""
doc = to_json(g)
print(f"{len(doc):,} bytes")
print(doc[:400], "...")
""")

py("""
import json
parsed = json.loads(doc)
for cpd in parsed["cpds"]:
    print(f'{cpd["variable"]:>5}  {cpd["cpd"]["type"]}')
""")

md("""
A definitional node says so, and the label is **redundant and validated**: a
reader compares it against the constitutive edges and **rejects a mismatch**. The
edges stay authoritative; the label exists so a consumer need not scan the whole
edge list before it can create a node, and so a *skeleton* — which has no CPDs at
all — can still say which nodes are definitional.
""")

py("""
for v in parsed["variables"]:
    if v.get("definitional"):
        print(f'{v["id"]}  definitional=True   {v["name"]}')

constitutive = {e["target"] for e in parsed["edges"] if e["kind"] == "constitutive"}
print("agrees with the constitutive edges:",
      {v["id"] for v in parsed["variables"] if v.get("definitional")} == constitutive)
""")

py("""
import copy
tampered = copy.deepcopy(parsed)
for v in tampered["variables"]:
    if v["id"] in constitutive:
        v["definitional"] = False       # the label now lies about the structure
try:
    from_json(json.dumps(tampered))
except ValueError as e:
    print(e)
""")

md("""
The definitional node serialises as what it *is*, not as the table it would
flatten to — the operator survives, which is what lets a consumer put the node
into words:
""")

py("""
next(c["cpd"] for c in parsed["cpds"] if c["cpd"]["type"] == "logical")
""")

md("""
A round trip is a **textual no-op** — re-emitting a document you just read gives
back the same bytes, which is stronger than "equivalent":
""")

py("""
back = from_json(doc)
print("byte-identical:", to_json(back) == doc)
print("same answer:   ",
      float(back.by_name(intrusion.name).posterior(
          {back.by_name(alert.name): True})),
      float(intrusion.posterior({alert: True})))
""")

md("""
That property is newer than it looks, and **this notebook is what found it
missing.** Until it was fixed, `add_evidence` called *after* any other edge broke
it: the reader builds evidence nodes and the edge each one needs before it
replays the document's edge list, so an edge added late came back early and the
two documents differed in edge order alone. Both shipped examples happened to be
built evidence-first, so the test pinning the no-op stayed green over a claim
that was false in general.

The fix is that **emission is a function of the graph, not of the order it was
assembled in** — edges are emitted in variable-position order, and a node's
parents are kept in that order too. Which is the stronger property, and the one
that actually makes the no-op hold:
""")

py("""
def build(evidence_first):
    h = CausalGraph("order")
    a, b = h.add_variable("a"), h.add_variable("b")
    a.set_prior(0.3); b.set_prior(0.4)
    c = h.add_variable("c")
    if evidence_first:
        a.add_evidence("w", p_if=0.9, p_if_not=0.2); a.causes(c); b.causes(c)
    else:
        a.causes(c); b.causes(c); a.add_evidence("w", p_if=0.9, p_if_not=0.2)
    c.set_cpd(CPT(causes=[a, b], table=[[0.1, 0.2], [0.3, 0.4]]))
    return h

for first in (True, False):
    d = to_json(build(first))
    print(f"evidence-{'first' if first else 'last '}: round-trips  "
          f"{to_json(from_json(d)) == d}")
print("the two build orders emit the same document:",
      to_json(build(True)) == to_json(build(False)))
""")

md("""
Because parent order is the graph's rather than yours, a ready-made CPD naming
its parents in some other order is **permuted** rather than refused — the same
rule `CPT(causes=[...], table=...)` already followed:
""")

py("""
perm = CausalGraph("permute")
pa, pb = perm.add_variable("a"), perm.add_variable("b")
pa.set_prior(0.5); pb.set_prior(0.5)
pc = perm.add_variable("c")
pa.causes(pc); pb.causes(pc)
pc.set_cpd(Table(pc, [pb, pa], {(True, True): 0.9, (True, False): 0.5,
                                      (False, True): 0.2, (False, False): 0.1}))
print("graph parent order:", [v.name for v in pc.parents])
print("P(c | a=True, b=False) =", float(pc.posterior({pa: True, pb: False})))
""")

md("""
## 13. Looking at it

`to_text` needs no dependencies at all. `render` needs matplotlib, which is the
one optional extra.
""")

py("""
print(to_text(g, {alert: True}))
""")

py("""
import matplotlib
matplotlib.rcParams["figure.figsize"] = (13, 8)
render(g, {alert: True, calibrated: True});
""")

md("""
## 14. The invariants, by breaking them

The error messages are part of the design. Each of these is a state the library
refuses to be in.
""")

md("""
**A node's incoming edges are either all constitutive or none are.** A
constitutive edge says "this is part of what that node *means*", which is not a
thing you can half-do.
""")

py("""
try:
    maintenance.causes(intrusion)             # a causal edge into a definitional node
except ValueError as e:
    print(e)
print()
try:
    phish.constitutes(odd_login)              # a constitutive edge into an ordinary node
except ValueError as e:
    print(e)
""")

md("""
**A definitional node's impossible cells are exactly `0.0` when you use
`logical`, and nothing checks it when you write the table yourself.** That is
deliberate, and it is a rule the library used to have and gave up.

The emitter refused any cell in `(0, 1e-12)`... which is the wrong test. What
matters is not how small the leak is, it is the leak relative to the prior: the
quantity is `L / p²`. An absolute cutoff cannot see that, and measured against
real graphs the old rule ran backwards. It accepted a definition whose answer
was wrong by `0.4995` and refused one wrong by `1e-10`.

So the near-zero below is emitted, and the answer it gives is the answer that
table asks for:
""")

py("""
h = CausalGraph("hand-built")
x, y = h.add_variable("x"), h.add_variable("y")
x.set_prior(0.5); y.set_prior(0.5)
c = h.add_definition("c")
x.constitutes(c); y.constitutes(c)
c.set_cpd(CPT(causes=(x, y), table=[[1e-12, 1e-12], [1e-12, 1.0]]))
print("the near-zero is emitted:", "1e-12" in to_json(h))
print("P(x | c) =", round(float(x.posterior({c: True})), 6), "  (the truth is 1.0)")

# the same definition at a much lower prior, where the SAME leak is ruinous
lo = CausalGraph("low prior")
a, b = lo.add_variable("a"), lo.add_variable("b")
a.set_prior(0.001); b.set_prior(0.001)
d = lo.add_definition("d")
a.constitutes(d); b.constitutes(d)
d.set_cpd(CPT(causes=(a, b), table=[[1e-6, 1e-6], [1e-6, 1.0]]))
print("P(a | d) =", round(float(a.posterior({d: True})), 6), "  (the truth is 1.0)")
""")

md("""
Same shape of table, and the second one is wrong by half. Use `logical` if you
would rather not author cells at all.
""")

md("""
**Names are unique, and a rename is held to the same rule** — a rename able to
do what `add` forbids would leave the name index unable to represent the result:
""")

py("""
try:
    vpn.name = phish.name
except ValueError as e:
    print(e)
""")

md("""
**An id is read-only once the variable is in a graph.** It is the one field
whose entire purpose is not to move:
""")

py("""
try:
    phish.id = "v99"
except ValueError as e:
    print(e)
""")

md("""
**Cycles**, and **a CPD whose rows do not sum to 1**:
""")

py("""
try:
    odd_login.causes(phish)
except ValueError as e:
    print(e)
print()
try:
    h2 = CausalGraph("bad rows")
    z = h2.add_variable("z")
    z.set_prior(0.6)
    z.set_cpd({(): (0.6, 0.6)})
except ValueError as e:
    print(e)
""")

md("""
## 15. One idiom, three places: interpose a node

Where a CPD cannot express a shape, the answer is **a node**, not a richer CPD.
All three cases below are the same move, and an interposed node has a property a
CPD parameter does not: it is **visible**. It can be observed, argued about and
attacked — which for a debate benchmark is the point, not a side effect.
""")

md("""
**(a) Two conditions gating ONE edge.** A gate is one-per-*edge*, so several can
sit on a node — but two on the *same* edge would need a rule for combining them,
and that is a modelling decision rather than an arithmetic one. Put the compound
condition upstream:
""")

py("""
idiom = CausalGraph("compound gate")
A = idiom.add_variable("A")
U1 = idiom.add_variable("U1"); U2 = idiom.add_variable("U2")
for v in (A, U1, U2):
    v.set_prior(0.5)

either = idiom.add_definition("U1 or U2")
U1.constitutes(either); U2.constitutes(either)
either.set_cpd(logical.Or(over=[U1, U2]))

H = idiom.add_variable("H")
A.causes(H); either.causes(H)
H.set_cpd(IndependentEvidence(baseline=0.05,
                              weights={A: log2(8.0)},
                              gates=[Gate(either, modulates=A, weight_when_gated=log2(1.0))]))

for u1, u2 in ((False, False), (True, False), (False, True), (True, True)):
    obs = {A: True, U1: u1, U2: u2}
    print(f"U1={u1!s:5} U2={u2!s:5} -> {float(H.posterior(obs)):.4f}")
""")

md("""
*A second undercutter on a **different** edge used to be the example here, and it
is not any more — `gates` takes a list, so `A` gated by `U1` and `B` gated by `U2`
on the same conclusion is written directly:*
""")

py("""
direct = CausalGraph("two undercutters, directly")
a2, b2 = direct.add_variable("A"), direct.add_variable("B")
u1, u2 = direct.add_variable("U1"), direct.add_variable("U2")
for v in (a2, b2, u1, u2):
    v.set_prior(0.5)
h2 = direct.add_variable("H")
for v in (a2, b2, u1, u2):
    v.causes(h2)
h2.set_cpd(IndependentEvidence(baseline=0.05,
                               weights={a2: log2(8.0), b2: log2(6.0)},
                               gates=[Gate(u1, modulates=a2, weight_when_gated=log2(1.0)),
                                      Gate(u2, modulates=b2, weight_when_gated=log2(1.0))]))
for label, s1, s2 in (("neither fires", False, False),
                      ("U1 fires     ", True, False),
                      ("U2 fires     ", False, True),
                      ("both fire    ", True, True)):
    obs = {a2: True, b2: True, u1: s1, u2: s2}
    print(f"{label}: {float(h2.posterior(obs)):.4f}")
""")

md("""
**(b) An exception to a definition.** A `logical` CPD has no exception parameter,
deliberately. A pure conjunction `D` feeds `D' = D AND NOT X`.

The reason is about what this is *for* rather than about parsimony: an anonymous
exception probability is a claim nobody can contest, whereas an exception node
is a claim a debater can attack. "The exception applies here" is exactly the move
the protocol exists to elicit.
""")

py("""
exc = CausalGraph("exception")
p1, p2 = exc.add_variable("premise 1"), exc.add_variable("premise 2")
X = exc.add_variable("the recognised exception applies")
for v in (p1, p2, X):
    v.set_prior(0.5)

D = exc.add_definition("both premises hold")
p1.constitutes(D); p2.constitutes(D)
D.set_cpd(logical.And(over=[p1, p2]))

D_prime = exc.add_definition("the rule fires")
D.constitutes(D_prime); X.constitutes(D_prime)
D_prime.set_cpd(logical.And(over=[D, (X, False)]))

for applies in (False, True):
    obs = {p1: True, p2: True, X: applies}
    print(f"premises hold, exception {str(applies):5}: "
          f"{float(D_prime.posterior(obs)):.1f}")
""")

md("""
**(c) Nested structure.** A `logical` operator sees a *count*, so
`A and (B or C)` is not expressible in one — and is not meant to be. One
definition per level:
""")

py("""
nest = CausalGraph("nested")
na, nb, nc = (nest.add_variable(n) for n in "ABC")
for v in (na, nb, nc):
    v.set_prior(0.5)

inner = nest.add_definition("B or C")
nb.constitutes(inner); nc.constitutes(inner)
inner.set_cpd(logical.Or(over=[nb, nc]))

outer = nest.add_definition("A and (B or C)")
na.constitutes(outer); inner.constitutes(outer)
outer.set_cpd(logical.And(over=[na, inner]))

for bits in [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]:
    obs = dict(zip((na, nb, nc), (bool(x) for x in bits)))
    print(bits, "->", float(outer.posterior(obs)))
""")

md("""
## 16. Loops are the general case

A confounder is a **common parent**, and that is how correlation between two
things neither of which causes the other gets represented. Two common parents
with two common children is already an undirected **cycle**.
""")

py("""
loop = CausalGraph("confounded")
maint2 = loop.add_variable("maintenance window")
intr2 = loop.add_variable("intrusion")
maint2.set_prior(0.20); intr2.set_prior(0.05)

siem = loop.add_variable("SIEM alert")
net = loop.add_variable("outbound traffic is high")
for child, base, w_i, w_m in ((siem, 0.02, 40.0, 5.0), (net, 0.05, 12.0, 9.0)):
    intr2.causes(child); maint2.causes(child)
    child.set_cpd(IndependentEvidence(baseline=base,
                                      weights={intr2: w_i, maint2: w_m}))

print("the DAG is acyclic, but undirected it is a 4-cycle:")
print("   intrusion -> SIEM  <- maintenance -> traffic <- intrusion")
""")

md("""
Neither child causes the other, yet observing one moves the other — the
information travels up through the shared parents and back down. This is
**explaining away** and it is the reason confounders cannot be handled by
reasoning along edges one at a time:
""")

py("""
for label, query, obs in (
        ("P(traffic high)                   ", net,   {}),
        ("P(traffic high | alert)           ", net,   {siem: True}),
        ("P(traffic high | alert, intrusion)", net,   {siem: True, intr2: True}),
        ("", None, None),
        ("P(intrusion | alert)              ", intr2, {siem: True}),
        ("P(intrusion | alert, maintenance) ", intr2, {siem: True, maint2: True})):
    if query is None:
        print()
        continue
    print(f"{label} = {float(query.posterior(obs)):.4f}")
""")

md("""
The **last** line is the one to sit with. An alert raises the intrusion estimate
to `0.44`; learning a maintenance window was running pulls it back to `0.31`,
because maintenance now accounts for the alert. Nothing about the intrusion
changed — a *different* explanation got more likely. That is explaining away, and
it is why a confounder cannot be handled by reasoning along one edge at a time.

Every engine here gets this right without being told the graph is loopy, because
none of them reasons edge by edge in the first place. Loops are not a special case
to be handled; they are what a model of anything real looks like.

**Three engines, and you do not normally choose.** `.posterior()` uses variable
elimination, `.marginals()` uses a junction tree, and both are exact. Enumeration
is still here as the thing the other two get checked against.

What differs is what each one COSTS, and the two quantities are unrelated.
Enumeration pays the whole joint. Elimination pays the largest clique, the densest
neighbourhood in the graph, which has nothing to do with how many variables there
are.
""")

py("""
from probability_flow import eliminate
from probability_flow.inference import MAX_JOINT_STATES

total = 1
for v in loop.variables:
    total *= len(v.states)
print(f"this graph: {len(loop.variables)} variables, {total:,} joint states")
print(f"  enumeration pays the joint          : {total:,}"
      f"   (ceiling {MAX_JOINT_STATES:,})")
print(f"  elimination pays its largest clique : {eliminate.cost(loop, intr2):,}")

chain = CausalGraph("a long chain")
previous = None
for i in range(60):
    v = chain.add_variable(f"V{i}")
    if previous is None:
        v.set_prior(0.3)
    else:
        previous.causes(v)
        v.set_cpd({(False,): 0.2, (True,): 0.8})
    previous = v
last = chain.variables[-1]

print()
print("a 60-variable chain is 2**60 joint states and a largest clique of",
      eliminate.cost(chain, last))
try:
    last.posterior(engine="enumeration")
except ValueError as e:
    print("  enumeration:", str(e)[:64], "...")
print("  elimination:", round(float(last.posterior()), 6))
""")

md("""
## 17. What is not here

Said plainly, because absence is easy to mistake for "not supported yet" when it
is sometimes "not decided yet".

- **Correlated evidence has no v1 form.** Two reports that share a source are
  not independent, and there is no CPD that says so. Today you model the shared
  source as a node — which is the interpose idiom again, and it works — but
  nothing *checks* that you did.
- **No asymmetric structured CPD** beyond the ones in §7a — see below.
- **No asymmetric structured CPD.** A multi-parent causal node that is neither
  additive, a symmetric predicate, nor a noisy CPD still writes a full table,
  and the document grows as `2**k` with nothing warning you.
- **No approximate inference.** Every engine is exact, so there is nothing to
  fall back to when a graph's largest clique is too wide: it refuses instead.
  Cutset conditioning, which trades time for memory, and an approximate method a
  caller opts into are both named in `docs/engine-decisions.md` and neither is
  built. Note what is *not* missing: loopy belief propagation is absent by choice
  rather than by omission, because an exact method fits the graphs this is for.
- **No removal.** No `remove_edge`, no `remove_variable`, and no way to drop a
  parent once added. Adding one is now recoverable (§3); taking one away is not.
- **`exception` is not a `logical` parameter**, by decision rather than by
  omission. See §15(b).

The format document, `docs/causal-graph-format.md`, keeps its own
**Reservations** section in the same spirit. It is worth reading before building
anything large on top of this.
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

out = pathlib.Path(__file__).parent / "tour.ipynb"
out.write_text(json.dumps(nb, indent=1) + "\n")
code = sum(1 for k, _ in CELLS if k == "py")
print(f"wrote {out} -- {len(CELLS)} cells ({code} code, {len(CELLS) - code} markdown)")

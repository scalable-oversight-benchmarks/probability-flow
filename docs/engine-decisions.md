# The engine: decisions to take before writing one

Issue #12 replaces enumeration with something that does not cost `2^n`. Every
candidate forces choices the current engine never had to make, and a choice made
quietly inside an optimisation is still a choice about what the library means.
This file lists them, with a recommendation each, so they get settled in the open
rather than in a commit message.

Nothing here has been implemented. The harness described at the end has been.

## What is already settled

**Enumeration stays, as the oracle.** `inference.py` says so in its first
paragraph, and nothing below changes it. A new engine is an addition.

**Exact only.** "Message passing" usually connotes loopy belief propagation,
which is approximate and can fail to converge. A junction tree is exact on any
DAG, loops included; it pays for loops in clique size, not in accuracy. The
recommendation is that no approximate engine ships in v1, so `is_exact` stays
`True` everywhere and no caller ever has to check it. If that changes, it is its
own decision with its own discussion.

## D1. One marginal per run, or all of them

The current engine answers every variable in one pass, which is why the code
says `marginals` costs the same as a single `posterior`. That is a real promise
and people will have built on it.

- **Variable elimination** answers one query per run. `marginals` over `n`
  variables becomes `n` runs.
- **A junction tree** builds one structure and gets every marginal from two
  message passes, keeping the promise.

They pull in opposite directions given what this is for. The reveal game asks for
one hypothesis variable after each reveal, which suits VE. The library's own API
hands back every marginal at once, which suits a junction tree.

Recommendation: variable elimination first, because it is perhaps a quarter of
the code and every part of it can be checked against the oracle in isolation, and
`marginals` loops it. Then measure, and add the junction tree only if the loop is
actually the cost. The consequence to accept up front: `marginals` gets slower
relative to `posterior` on small graphs before it gets faster on large ones.

## D2. Elimination order

Mathematically irrelevant, which is exactly why it needs deciding: it changes
cost by orders of magnitude and changes the last bits of every answer.

Two things follow that are worth saying out loud.

**It must be deterministic.** Same graph, same order, same bits. That means
tie-breaks resolve on a stable key, the variable's position in the graph, never
on set or dict iteration order.

**Bit-identical agreement with the current engine is not achievable.** A
different summation order gives a different rounding, always. The measured
disagreement between the shipped engine and an independent brute-force reference
is `4e-15` at worst over 3571 random graphs, and a new engine will sit in the
same band. The bar is `1e-12`, and anything above it is a defect to report rather
than a tolerance to widen.

Recommendation: min-fill, tie-broken on graph position.

## D3. How much of the graph gets dropped

Today only unobserved `Evidence` nodes are dropped, by an `isinstance` check, and
recovered afterwards by `_dropped_marginal`, which asserts exactly one parent
because that is all `add_evidence` can build.

Any elimination-based engine drops every barren node as a matter of course: an
unobserved variable with no observed descendant sums to 1 and contributes
nothing. That is strictly more general and equally exact.

The question is not whether to do it, it is what `marginals` then returns.
It has to keep returning a distribution for every variable, so whatever gets
dropped has to be recovered, and the current recovery only handles a
single-parent childless node.

Recommendation: drop generally, recover generally, by running the dropped nodes
forward from their parents' joint rather than from one parent's marginal. Note
that this makes `_dropped_marginal`'s one-parent assertion obsolete rather than
violated.

## D4. What the refusal means now

`MAX_JOINT_STATES` refuses past `2^22` because enumeration costs the joint. An
elimination engine costs the largest intermediate factor, which has nothing to do
with the joint: a 200-variable polytree is easy, and a 25-variable dense graph can
be worse than the current ceiling.

So the ceiling cannot simply be raised or deleted, it has to be re-expressed.

There is a second, independent defect underneath that, found after this file was
written and filed as #28: the ceiling does not guard the quantity it claims to
**today**, for the engine that exists. `_joint_size` multiplies over every
non-dropped variable, but the enumeration pins every observed one, so it counts
variables the loop never iterates. A 23-node chain with 18 observed and 5 free is
refused quoting 8,388,608 states when the real cost is 32 rows.

The two are worth keeping apart. #28 is a one-line fix to a guard that is always
an over-estimate, so it cannot make any working graph fail. This decision is about
what the guard should measure once cost stops being the joint at all. And #28 is
not a reason to deprioritise the engine: in a reveal game most nodes are unrevealed
early, so free, so the ceiling still bites exactly where the graphs are largest.

Recommendation: refuse on the largest factor the chosen elimination order will
build, keeping `2^22`, with a message naming the variables in that factor, since
that is the thing a modeller can act on. Compute it before doing any work, so the
refusal stays immediate.

## D5. Exact zeros, and whether #13 is a prerequisite

The current engine treats a zero as structural: the assignment is skipped, and
if everything is skipped it raises "the evidence has probability zero".

This is where **#13 is not the free prerequisite it looks like.** The argument
for handing the engine log-probabilities is good and the saturation bug is a fair
example of it. But `log 0` is `-inf`, and this library has deliberately
engineered `-inf` out of the one place it could arise: `Gate` refuses
`lr_when_gated=0` precisely because a `-inf` meeting a `+inf` is `nan`, and
`independent.py` has a paragraph warning against generalising that away. A
log-domain factor layer puts `-inf` back, in a component that multiplies factors
from every CPD in the graph.

That is not an argument against #13. It is an argument that #13 needs an explicit
representation for exact zero that is not `float('-inf')`, and that the choice
belongs to whoever writes the engine, since the engine is the only thing that
knows what it needs.

Recommendation: **#13 is decided by #12, not before it.** Do not change the CPD
interface first.

## D6. Dense factors, or structured ones

Every CPD already offers `distribution(assignment)` and `as_table()`, so the
simplest engine materialises each CPD into a dense factor and never thinks about
CPD classes again. Correct, and easy to check.

But `as_table()` on a node with 30 parents is `2^30` rows, and the structured
forms exist precisely so that node is writable. `noisy.Or` over 30 causes is one
line to declare and unrepresentable as a table. Debate graphs are noisy-OR
shaped, so this is the case, not a corner.

The standard answer is to decompose a noisy-OR into per-cause auxiliary nodes and
a deterministic OR, which turns one huge factor into many small ones. It is exact.
It also means the engine silently reasons over a graph that is not the user's
graph, which is a real change in what "the model" refers to and shows up the
moment anyone asks for an intermediate quantity.

Recommendation: dense factors first, with the refusal in D4 catching the cases
that do not fit, and decomposition as a separate decision once there is a graph
that actually needs it. Flagging it now because it is the one item here that
could change the shape of the engine's interface later, and it is the highest
leverage thing on this list for the workloads this library was built for.

## The harness

Built first, before any of the above, and it stands on its own.

`tests/random_graphs.py` generates valid complete graphs from a seed, covering
every CPD kind the library has, multi-state variables, definitional nodes with
constitutive edges, gates, and virtual evidence.

`tests/test_engine_agreement.py` carries a second inference implementation,
`brute_force`, written to share nothing with `inference.py`: plain products
instead of the log domain and its running rescale, every variable kept in the
joint instead of dropping barren ones, any variable order instead of a
topological one. Those are the four places a bug would live, so a disagreement
localises to one of them.

`tests/sweep.py` is the search rather than the regression net: it varies the
generator's shape parameters as well as its seed, is not collected by pytest, and
prints the seed and shape of anything it finds so the counterexample can be
rebuilt.

    uv run python tests/sweep.py 4000

The shipped engine currently agrees with brute force to `4.11e-15` at worst, over
3571 random graphs of varying size, density and CPD mix, with no disagreements.
A new engine plugs into `compare_marginals` as a third implementation and inherits
the same graphs.

**What the harness does not see.** Two gaps, both worth knowing before anyone
reads a green suite as coverage.

The generator only builds graphs that PASS `check()`, deliberately, because the
target was the arithmetic. It is not a fuzzer for the validation layer, and that
is where most of the defects found by the adversarial pass live: #21, #24, #25 and
#27 are all reachable only from inputs it cannot produce. #24 is worse than that,
being a build-ORDER defect, where the same final graph is accepted one way and
refused the other; a generator that permuted construction order would have caught
it and this one never will.

And **nothing anywhere checks connectivity**, including this harness. A
disconnected component is a perfectly valid object to the library, invisible to
`check()`, invisible to the round trip, and invisible to every comparison here,
because both implementations agree on it for the same reason. The generator
produces disconnected graphs routinely and nothing notices. That is how
`spare-key-example.json` came to ship as two components with six inert nodes: see
#30.

A separate adversarial pass reached the same conclusion from the other side, with
its own reader and full-joint enumerator written from this document's prose and
importing nothing from the package: about 3,500 graphs, no disagreement past
`1e-9`, and each of its 60 zero-probability refusals confirmed genuinely
impossible. So the enumerator is an oracle on two independent lines of evidence,
one comparing implementations in memory and one going through the JSON document
and the spec. That is the thing that had to be true before any of the decisions
above are worth taking.

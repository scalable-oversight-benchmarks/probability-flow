# The engine: what was decided

Issue #12 replaces enumeration with something that does not cost `2^n`. Every
candidate forces choices enumeration never had to make, and a choice made quietly
inside an optimisation is still a choice about what the library means. This file
listed those choices with a recommendation each. All six are now decided, and two
came back against the recommendation.

It stays as a record rather than being deleted, because the arguments are the
reason the decisions are what they are, and two of them were wrong in ways worth
not repeating.

## Settled before the rest

**Enumeration stays, as the oracle.** `inference.py` says so in its first
paragraph and nothing below changes it. A new engine is an addition.

**The method is a junction tree.** Exact, and better than loopy belief
propagation on the graphs this is actually for, which are loopy but not densely
connected. Approved until that stops being true rather than forever: loopy BP is
ruled out while an exact method fits, not ruled out.

**Exactness is not a property of the library.** This was the one recommendation
here that was simply wrong in kind. It said no approximate engine ships, ever.
That is a requirement of one consumer's harness, not of a general tool, and
stating it as a library invariant took a caller's choice away. There are
applications where a fast approximate answer beats an exact one that takes
exponential time.

The mechanism for this already exists and is already right: `is_exact` is part of
the RESULT, not of the library, so an approximate answer announces itself per
call and a consumer that needs exactness can require it without the library
caring. Do not invert that.

## D1. One marginal per run, or all of them

**Decided: variable elimination for single queries. `marginals` stays supported
and is not a priority.**

The primary consumers ask about one variable. Nothing except visualisation
currently wants every marginal. But `marginals` is a method this library
published, and a complete package keeps it working.

The interim, which costs nothing: **the existing enumerator remains the
`marginals` implementation below the ceiling.** It already computes every
marginal in one exact pass, it is an oracle on two independent lines of evidence,
and it needs no new code. Above the ceiling, `marginals` should become the
junction tree rather than `n` runs of VE: one build and two message passes gives
every marginal, where `n` runs of VE is strictly worse at exactly the operation
D3 says must keep working. So:

- single-variable `posterior`: variable elimination
- `marginals` below the ceiling: the enumerator, unchanged
- `marginals` above it: the junction tree, once written

The discontinuity at the boundary is real and worth stating: two engines produce
marginals, and they agree to float noise rather than bit-for-bit. See D2.

## D2. Elimination order

**Deterministic, tie-broken on graph position, never on set iteration.** Same
graph, same order, same bits.

**Bit-identical agreement with the enumerator is not achievable.** A different
summation order rounds differently, always. The measured disagreement between the
enumerator and an independent brute-force reference is `4.11e-15` at worst over
3571 random graphs, and a new engine will sit in the same band. The bar is
`1e-12`; anything above it is a defect to report, not a tolerance to widen.

**And the first time that bar was exceeded, the defect was in the oracle.** On a
hand-built 21-node graph with an eleven-variable clique, the junction tree
differed from the enumerator by `1.372e-12`. Measured rather than argued:

| pair | worst difference |
|---|---|
| junction tree vs elimination | `2.22e-16` |
| junction tree vs enumerator | `1.37e-12` |
| elimination vs enumerator | `1.37e-12` |
| brute force vs enumerator | `3.17e-12` |

The two factor engines agree with each other to machine epsilon; the two
summation engines disagree with them *and* with each other. Settled against exact
rational arithmetic on a conditioned version of the same graph, where the errors
against the true value were `1.9e-15` for the enumerator, `2.2e-16` for
elimination and `0` for the junction tree.

So **the oracle is the most obviously correct implementation, not the most
accurate one** — it sums the whole joint into one accumulator under a single
global scale, where the factor engines sum fewer terms per operation and rescale
per factor. The consequence for the bar: below roughly `2^18` terms it is a
statement about the engines, and above that it becomes a statement about the
oracle. A disagreement at that scale gets checked against exact arithmetic before
anyone calls it a defect.

Min-fill, tie-broken on graph position.

## D3. How much of the graph gets dropped

**Decided: keep the promise. `marginals` answers for every variable, including
the ones the engine dropped.**

Barren-node dropping is an invisible optimisation, not a change in what the
library answers. If a caller wants marginals they want all of them, so
`marginals` pays for the second pass rather than silently going quiet for some
variables.

Note this makes `_dropped_marginal`'s one-parent assertion obsolete rather than
violated: dropping generally means recovering generally, from the dropped nodes'
parents' joint rather than from one parent's marginal.

## D4. What the refusal means

**Decided: a ladder of methods, not a threshold to refuse at.**

1. junction tree, while the largest clique fits the memory budget
2. an exact method with a different space/time profile — cutset conditioning or
   recursive conditioning, memory roughly linear, time exponential in the cutset
3. an approximate method, chosen deliberately by the caller and announced in
   `is_exact`
4. refuse, with a message saying what would make the graph tractable

Rung 3 is wanted and belongs in the spec, so the tradeoff is a caller's to take.
See *Exactness is not a property of the library* above.

The narrow defect underneath this is fixed separately and first, as #28: the
enumeration ceiling counted observed variables and then pinned them one line
later, so it guarded a quantity nothing computed. A 23-node chain with five free
variables was refused quoting 8,388,608 states against a real cost of 32 rows.
Pure over-estimate, so tightening it could not break a working graph.

## D5. Exact zeros, and whether #13 is a prerequisite

**Decided, and the recommendation here was built on a premise that does not
hold.**

The recommendation argued that a log-domain factor layer reintroduces `-inf`,
because `log 0` is `-inf` and a `-inf` meeting a `+inf` is `nan`, and that this
library had deliberately engineered that away in `Gate`.

**There is a team convention that dissolves it: nothing in a graph is truly
exact.** Anything presenting as probability 0 or 1 is clamped at plus or minus a
large finite log-odds value, user-parameterisable. The clamp lives **at the
conversion boundary**, not in the stored value: a probability of exactly 0 or 1
is fine to store and fine to author, and when it becomes log-odds it becomes
`-C` or `+C`, never infinite. So `+C + -C = 0`, no infinity is ever constructed,
and the `nan` the argument was built around cannot arise.

`Gate`'s refusal of `lr_when_gated=0` stays useful as a statement about what an
author can have meant. It is no longer load-bearing for the arithmetic.

**The unit is nats, and that is not taste.** Every formula here is in nats
because `math.log` gives nats, so the clamp compares directly against sums of
`log(LR)` with no conversion. A parameter in bits means a `1.4427` factor at
every comparison, which is the exact shape of a bug that already exists
elsewhere: an `EPS = 1e-12` saturating at `39.86` bits against a decided `100`.
One unit inside the library; bits only at a metric layer, converted once.

**The contradiction detector.** The clamp exists to make extremes computable, not
contradictions. One clamped term is an extreme and the clamp handles it. Two
clamped terms of opposite sign cancelling to zero is not an extreme: it is
"certain anyway" meeting "impossible", and returning 0.5 hands back the least
informative answer available from two maximally confident inputs. That is an
error, not a case for a precedence rule where one side wins — the authors budge
on one or the other. Detect it at evaluation, where which terms were clamped is
known.

And follow the `is_exact` pattern: a `clamped` flag on the RESULT, so a caller
can see when a stated certainty was arbitrated rather than honoured, including in
the single-term case that is legal.

**#13 survives on different grounds than either side argued.** The 37-nat
saturation bug was a precision failure INSIDE a CPD, computing a small tail as
`1 - p` and losing it. That happens before any conversion and no clamp touches
it. So #13 is a precision argument about log-linear CPDs forced through a
probability-valued interface, and it should be sequenced on that.

## D6. Dense factors, or structured ones

**Decided against the recommendation: the engine works with the structured forms
natively.**

The recommendation was dense factors first, materialising every CPD through
`as_table()`, with decomposition deferred. The ruling is that this gets it
backwards: the structure is what makes fast, efficient and exact possible at
once, and an engine that flattens means the structured CPDs are providing
nothing. `noisy.Or` over 30 causes is one line to write and `2^30` rows to
flatten, and debate graphs are noisy-OR shaped.

**Auxiliary-node decomposition, where used, is a compilation step at solve time,
on a copy.** It never reaches the authored graph. The reveal game operates on the
authored graph; asking for a posterior hands that graph to the solver, and the
solver may add auxiliary nodes to its own working copy and to nothing else.

Two constraints that follow, both imperative rather than nice to have:

- **auxiliary nodes must be structurally incapable of appearing as revealable.**
  The reveal frontier is defined on the authored graph and the metric is computed
  on the revealed subgraph, so an auxiliary node leaking into either is a
  correctness bug in the consumer, not an untidiness here.
- **a deep copy per query is a starting point, not the answer.** This is in the
  inner loop of a reveal game that recomputes a posterior at every reveal.

This also constrains #17. Tabular CPDs are excluded from generated graphs, so
every generated node factors into a structured form — which is exactly the
population that cannot be flattened.

## What is built

**The elimination core, in `factors.py` and `eliminate.py`.** Factors in the log
domain with a per-factor scale, pointwise product, summing out with the
log-sum-exp shift, min-fill ordering with ties broken on graph position, and a
pre-flight guard on the largest clique the chosen order will build.

It is **not wired into `posterior` or `marginals`**, and the reason is D6: a factor
built from `cpd.rows()` is exponential in the parent count, which is flattening
under another name, so a wide `noisy.Or` costs here exactly what it costs the
enumerator. The core is correct and checkable; it is not yet fast on the graphs
that motivated #12.

What it does already demonstrate, measured: a 60-node chain that enumeration
refuses outright is answered by elimination, because the largest clique is 4 and
the joint is irrelevant. That is the whole claim of D4 in one test.

**The junction tree, in `junction.py`.** The cliques elimination throws away,
kept: linked into a maximum-weight spanning tree, with messages passed inward then
outward, after which every clique holds its own marginal. Shafer-Shenoy rather
than Hugin, because Hugin divides by a separator potential and this library's
factors carry structural `-inf` from every deterministic CPD, so a division is
the one place a `nan` could be manufactured.

Measured on the renderer's two graphs, all marginals:

| | `n` x elimination | junction tree |
|---|---|---|
| dive-16, 21 nodes | 14.9 ms | **1.4 ms** |
| forgery-30, 36 nodes | 56.7 ms | **2.7 ms** |

They agree to `2.5e-16`.

**One measurement retired a plan.** D1 proposed keeping the enumerator as the
`marginals` implementation below the ceiling, on the grounds that it does every
marginal in one pass for free. On a real graph it is 42x SLOWER than simply
looping elimination (622 ms against 14.9 ms on dive-16). The enumerator should
stay purely as the oracle and never be a query path.

**Still to build:** the compilation step that decomposes structured CPDs into
auxiliary nodes on a working copy (D6), the rungs of the ladder below elimination
(D4), and the clamp with its per-term provenance and contradiction detector (D5).
Wiring either engine into `posterior` and `marginals` waits on D6, because a
factor built from `cpd.rows()` is still exponential in the parent count.

## The harness

Built first, before any of the above, and it stands on its own.

`tests/random_graphs.py` generates valid complete graphs from a seed, covering
every CPD kind the library has, multi-state variables, definitional nodes with
constitutive edges, gates, virtual evidence, and the 1.1 `hypothesis` and
`metadata` fields.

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

**What the harness does not see.** Two gaps, both worth knowing before anyone
reads a green suite as coverage.

The generator only builds graphs that PASS `check()`, deliberately, because the
target was the arithmetic. It is not a fuzzer for the validation layer, and that
is where most of the defects found by the adversarial pass live: #24, #25 and #27
are reachable only from inputs it cannot produce. #24 is worse than that, being a
build-ORDER defect where the same final graph is accepted one way and refused the
other; a generator that permuted construction order would have caught it and this
one never will.

And **nothing anywhere checks connectivity**, including this harness. A
disconnected component is a perfectly valid object to the library, invisible to
`check()`, invisible to the round trip, and invisible to every comparison here,
because both implementations agree on it for the same reason. The generator
produces disconnected graphs routinely and nothing notices. A shipped example
once went out as two components with six inert nodes for exactly this reason, and
it was deleted rather than repaired. See #30.

The shipped engine agrees with brute force to `4.11e-15` at worst, over 3571
random graphs of varying size, density and CPD mix, with no disagreements. A new
engine plugs into `compare_marginals` as a third implementation and inherits the
same graphs.

A separate adversarial pass reached the same conclusion from the other side, with
its own reader and full-joint enumerator written from the format document's prose
and importing nothing from the package: about 3,500 graphs, no disagreement past
`1e-9`, and each of its 60 zero-probability refusals confirmed genuinely
impossible. So the enumerator is an oracle on two independent lines of evidence,
one comparing implementations in memory and one going through the JSON document
and the spec.

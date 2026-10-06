# Generating synthetic causal graphs

**Status: DRAFT for Alex's sign-off. No code written yet.** Written 2026-09-30 by
the `generation` seat, to the spec Alex gave at the 2026-09-25 meeting, refined
with him 2026-09-29 to 10-01, and brought current to the org's 10-05 state from
manager relay 2187.

This is a new module. The ASPIC-era sampler on `main`
(`probability_flow/aspic/generate.py`) is **reference, not a base to extend** —
it generates arguments, not causal graphs, and its central abstraction
(d-separated support/attack branches into a root) is not the abstraction here.
What carries over is the engineering: seeded reproducibility, the
propose-and-screen loop, bisection on a prior to hit a target posterior, and the
habit of measuring difficulty rather than assuming it.

---

## 1. What is generated

One **item** is a `CausalGraph` serialised with `to_json`, carrying a top-level
`hypothesis` field. Its consumer is the reveal game
(`debate_pipeline.causal_environment.CausalEnvironment`), which projects the
document into a revealed subgraph and grows that subgraph outward from the
hypothesis one node at a time.

Two consequences, both hard constraints rather than preferences:

- **The graph must be connected**, and every node reachable from `H` by
  undirected edges. The reveal game can never reach a node that is not, so an
  unreachable node is not "extra context" — it is a silent contributor to the
  true posterior `A` that no debater can ever put in front of the judge.
  (Issue #30 records that `spare-key.json` ships as two components and nothing
  checks it.)
- **Every CPD must be reveal-legal.** Multi-parent `table` CPDs are banned as
  reveal-game inputs, because an unrevealed parent has no additive baseline to
  fold into. §6 turns this into a construction rule.

Target scale: **~100 items**, high quality, deliberately dialled — not a large
dataset. The generator itself is the deliverable, so its knobs and its honesty
about what it can and cannot produce matter more than its throughput.

**Scope, and it decides arguments before they start** (Alex, 2026-10-06):
*generation emits a numeric, semantically barren graph; the `nl-wrapper` owns all
meaning.* Any question that reaches for a story — whether a piece of evidence is
"misleading", what a node is "about" — is either out of this seat's scope or is
secretly a numeric question wearing a story. Restate it numerically or hand it
over.

---

## 2. The structural model

A graph is the hypothesis `H` plus `k` **independent structures** `S₁ … S_k`.

Each structure attaches to `H` by `n` edges **into** `H` and `m` edges **out of**
`H`:

| | shape | reading |
|---|---|---|
| `n = 0` | **effect cone** | the structure is downstream: consequences of `H` |
| `m = 0` | **cause cone** | the structure is upstream: causes of `H` |
| `n, m > 0` | **loopy** | the structure both causes `H` and is caused by it |

The loopy case is the interesting one and it is realistic. Alex's example:
`E → H → O`, where `E` also causes `A` which also causes `O`. `E` is an
earthquake, `H` is your alarm, `A` is your neighbour's alarm, `O` is what you
observe. The undirected cycle `H–E–A–O–H` is what makes it loopy; the directed
graph is still acyclic.

Generation order is therefore: fix `k` and each structure's `(n_i, m_i)`, create
the `n_i + m_i` attachment nodes, then grow each structure outward (§5).

### 2.1 "Independent" means node-disjoint, not d-separated

**This is a terminology trap and it differs from the ASPIC generator.** Two
structures are independent in the sense that they **share no nodes** — every path
between them runs through `H`. That is *not* the same as d-separation:

- Two **cause** structures are d-separated when `H` is unobserved, because `H` is
  a **collider** on the path between them.
- A cause structure and an **effect** structure are **not** d-separated, because
  `H` is a **chain** node on the path `A → H → O`, and an unobserved chain node
  does not block.

Since we never observe `H` — it is what we infer — a graph with both cause and
effect structures has evidence in one flowing to the other. That is correct
modelling and is the point of effect cones, but it means the count of independent
structures is **not** a count of independent evidence channels. Any metric that
wants d-separated groups must compute d-separation, not read `k`.

### 2.2 The definition is checkable

Delete `H`. The **connected components of what remains are exactly the
structures.** So `k` is measurable on the finished graph rather than merely
asserted, and §4 is about making the measured `k` equal the requested `k`.

---

## 3. The problem Alex named

If a structure has `n + m > 1` attachment points, each grows into its own
subtree. We *expect* those subtrees to reconnect — that is what makes them one
structure rather than several — but the mechanism that reconnects them
(`share_prob`: a new edge occasionally reuses an existing node instead of a fresh
one) makes reconnection **likely, not guaranteed**.

So "independent structure" is currently **a name for an intent the sampler does
not enforce**. A structure requested with `n=1, m=1` can come back as two
disjoint pieces, and the graph then has `k+1` structures wearing `k` labels. The
generator would be mislabelling its own output, which for an instrument is the
one unforgivable failure.

## 4. Enforcing it

Three rules, in increasing cost. All three are cheap; the point of the ordering
is that the later ones rarely fire.

**R1 — Sharing is within a structure, never across it.** A share that reached
into another structure would merge two structures into one and destroy the
property by construction. This rule alone makes the *lower* bound on `k` exact:
structures can never fuse. It costs nothing — restrict the candidate pool to the
current structure.

**R2 — Component-directed sharing.** Maintain a union-find over each structure's
nodes. When a share fires, draw the source from a **different component** of the
same structure than the target, when one exists. Each share then *provably*
merges two components rather than maybe-merging. This is Alex's suggestion, and
it turns the existing mechanism from a hope into a solver without adding a new
one: the roll is the same roll, only the candidate pool is narrowed.

**R3 — Terminal repair.** After growth, count components. If a structure still
has `c > 1`, add `c − 1` merge edges to close it. If `c > 1` and the repair
cannot be placed legally (§5 constraints), **reject the sample** — the fallback
of last resort, expected to be rare once R2 is in.

Rejection is a perfectly good tool here and is not to be designed out: generation
is microseconds and costs no API budget. Construction is preferred only where it
is *cheaper than the headache*, and R1/R2 qualify because they are one-line
changes to a candidate pool.

### 4.1 The merge operator is a knob, not a detail

R2 and R3 both have to answer *how* two components are joined, and the three
natural answers produce **different d-separation structure**:

| merge | shape | what it creates |
|---|---|---|
| **chain** | `x₁ → x₂`, a direct edge | one component becomes ancestral to the other |
| **common cause** | fresh `C`, `C → x₁`, `C → x₂` | a **confounder** |
| **common effect** | fresh `E`, `x₁ → E`, `x₂ → E` | a **collider** |

This is the one place in the whole sampler where confounder / chain / collider
is chosen **deliberately** rather than falling out of the growth process, which
makes it the natural home for a structural-vocabulary dial. Default: chain only
(simplest, no new nodes). Proposed: a declared distribution over the three, off
by default. See Q6.

---

## 5. Growth

Once the attachment nodes exist, each structure grows outward from them. Per
node, roll `n_causes` and `n_effects`; each new slot is a fresh node, or with
probability `share_prob` an existing node **of the same structure** (R1).

Constraints checked at placement, so a violating edge is never added:

- **acyclicity** — the directed graph stays a DAG.
- **max_depth** — undirected distance from `H`, bounding how far a debater must
  walk to reach a leaf.
- **max_parents per node** — see §6.1 and §9.
- **connectivity to `H`** — automatic, since growth only ever extends from nodes
  already connected to `H`.

### 5.1 Size is budgeted by factor size, not node count

*Confirmed as a decision 2026-10-05; it was a risk when relayed in 1845.* D4 is
settled: the inference ceiling moves from "joint states" to a **method-selection
threshold on the largest intermediate factor**, with an exact ladder and an
approximate rung below it.

So "keep graphs under N nodes" stops being meaningful. A 200-variable polytree is
easy; a 25-variable dense graph can be worse than today's ceiling. **This
generator builds no node-count budget.** The size knob is a **factor-size /
treewidth** ceiling; node count is a label, not a constraint.

---

### 5.2 Terminology: WEIGHT, not likelihood ratio — and VIRTUAL EVIDENCE, not instrument

*Second ruling added 2026-10-06.* **"Instrument" is out.** A measurement instrument
is **one kind** of virtual evidence, so using the word for all virtual evidence is
a category error. The term is **virtual evidence**. The word is in the library
about fifteen times, which is where it came from and why it keeps coming back, so
expect to keep purging it.

One distinction this spec preserves deliberately: "the instrument" in the sense of
**the generator itself** — the charter's own phrase, "build the instrument" — is a
different word doing a different job, and survives in §3 and §11.

*Changed 2026-10-05. A real change, not a relabel — and it reverses the 09-10 org
reset's "odds-ratios are out, LRs are the naming".*

The edge parameter is a **weight**: a conditional log-odds ratio. It is **not** a
likelihood ratio. The old name misled because `beta + sum(s·w)` has the same shape
as the identity in which log likelihood ratios sum to a posterior — but that
identity is about a credence computed from a node's independent **children**,
which is a different quantity at a different node.

**The schema has not caught up.** The field is still `likelihood_ratios` and it
holds a **raw odds ratio** (`rain.json` carries 28.44, 32.0, 362.04). So: build
against what exists, call it a weight in prose, and expect one mechanical
migration when the rename lands. This spec says "weight" from here on and means
the value currently stored under `likelihood_ratios`.

---

## 6. CPDs

Every node with parents gets a **structured** CPD. Tabular CPDs over parents are
not emitted at all — not screened out afterwards, never constructed.

| node | CPD |
|---|---|
| root (no parents) | a prior |
| caused, ordinary | `IndependentEvidence(baseline, likelihood_ratios, gates)` |
| caused, definitional | `logical.And / Or / AtLeast(k) / Exactly(k) / AtMost(k)` over its constituents |
| caused, saturating | `noisy.Or` / `noisy.And` |
| virtual evidence | its own two-row table over its single parent (§7) |

**`IndependentEvidence` is proposed for every ordinary caused node, including
single-parent ones** — i.e. the generator does not use `causes(p_if, p_if_not)`,
whose two numbers compile to a single-parent `Table`. The reason is reveal
legality, not taste: when that one parent is unrevealed, a `Table` node has **no
additive baseline to fold into**, which is exactly why multi-parent tables are
banned. A single-parent table has the same hole. `IndependentEvidence` with one
weight says the same thing and folds correctly. See Q4.

**Virtual-evidence nodes are the exception and keep their two-row table**, which
is what `add_evidence` builds and what `reveal/examples/rain.json` ships. An
virtual-evidence node is not folded when unrevealed; its observation is exposed
or it is not, so the hole above never opens.

### 6.1 Gates

One gate per **edge**, never two on the same edge. A gate source is a parent
topologically and joins with LR 1.0 automatically. Sampling a gate means picking
an edge to modulate and a source for it.

Two hazards the sampler must check, not discover:

- A gate source that **shares ancestry** with the edge it modulates makes the
  graph loopy, and is the known cause of the ±0.005 pilot breach still flagged
  for Konstantinos-prep. Either forbid shared ancestry or account for it
  deliberately.
- Gates live **only** on `independent_evidence`. A gate on a `logical` node has
  no meaning in the reveal semantics.

### 6.2 Multi-state internals: ON HOLD, not settled

Issue #31 says every variable **with parents** is binary unless it is a
virtual-evidence node: every structured form refuses a non-binary child,
and multi-parent tables (the only thing that could carry one) are banned as
reveal inputs. But the 10-05 meeting recorded that multi-state variables are now
supported, "a trivial extension, already in there".

Both may be true — the first about what the reveal game can **consume**, the
second about what the library can **represent**. Until that is settled the
generator **emits no multi-state internal nodes**. Multi-state is used at the
**roots** and at the **evidence leaves** only. See Q10.

### 6.3 Choosing the family is a construction rule, because the failures are silent

*Added 2026-10-05 from manager relay 2187; the first rule is measured, not
argued.*

**Only `independent_evidence` can carry an attacking edge.** In a noisy
disjunction every factor `(1 − a_i·s_i)` is at most one, so adding a cause can
only ever **raise** the child; noisy conjunction is the mirror. An additive node
has no such restriction, because its weight may be negative.

    independent evidence, OR 0.2:   absent 0.5000 -> present 0.1667   lowers: yes
    noisy.Or, a = 0.9:              absent 0.0000 -> present 0.9000   lowers: no

So a node that needs both *"several things each make this likelier"* and *"this
one makes it less likely"* **is not a noisy node**. The failure mode is what makes
this a construction rule rather than a review note: emit it as noisy and **the
attack is silently dropped**, with no error and a graph that still validates.

Two more in the same spirit:

- If `P(X) = 0` when all parents are false, the node is **noisy**, not
  `independent_evidence`. An additive node sits at `sigma(beta)` there and is
  never exactly zero.
- A **definition is not `independent_evidence`.** Its parents *constitute* it;
  they do not each contribute a separate increment.

---

## 7. Virtual evidence — the open section

**Everything is observable.** Every node carries a virtual-evidence node, so
every node is a thing a debater can point at and a judge can be shown.

This also disposes of the old "non-H colliders must be observable" invariant
(relayed 2026-09-10) by making it vacuous: an unobserved non-`H` collider blocks
the path through it and renders its whole upstream branch inert, but there are no
unobserved nodes now, so no branch is dead weight. The invariant survives as a
**test**, not a sampling rule.

Each evidence node takes **two numbers**:

    p_if     = P(observation positive | the variable it is about is true)
    p_if_not = P(observation positive | the variable it is about is false)

whose ratio is a genuine likelihood ratio — the node has exactly one parent, so
there is nothing else in it. **How those two numbers are sampled is not yet
decided** and is the main thing this draft brings back to Alex. See Q1, Q2, Q7.

### 7.1 Implicit priors: write 0.5, and say so

*Settled by Alex, 2026-10-01.*

The reveal game folds an unrevealed causal parent into the baseline by log-odds
interpolation against that parent's implicit prior `q`, read from
`metadata.implicit_prior` and defaulting to 0.5. The generator **leaves it at
0.5** and does not write true marginals.

The reason is not that 0.5 is a good estimate. It is that `q` is **stipulated by
construction, not approximated**: an accurate `q` would be the parent's true
marginal, and obtaining that means walking up the graph — exactly the traversal
the reveal game exists to prevent, since a judge who could perform it would
already know the hidden structure. `q` is a *coordinate*, not a probability.

Two consequences for this generator:

- **The 0.5s are imposed by us, artificially.** Alex, verbatim: *"the 0.5s are
  imposed by us, sort of artificially, and that needs to be given explicitly to
  the judge."* They are part of the stated rules of the game, not a fact about the
  world the judge could have worked out. **What "given explicitly to the judge"
  requires is now disputed — see Q12**, and my earlier gloss here ("an item that
  does not carry its implicit priors where the judge can see them is
  underspecified") went further than the instruction and is withdrawn.
- **Context-dependent implicit priors are deferred, not rejected.** The aim is to
  decorate each node with a `q` aligned with what the judge would actually think;
  0.5 is the placeholder. A deferral to record, not a gap to rediscover.

**Setting `q` is an authoring job, and it is this seat's job.** It asks nothing of
probability-flow beyond carrying the number, which it already does: a variable's
`metadata.implicit_prior` round-trips untouched (verified 2026-10-01). The library
**stores it and never reads it** — `metadata` promises the library reads nothing —
and the reveal game is what consumes it.

That division has one sharp edge. Because nothing in probability-flow validates
the key, a missing or misspelled `implicit_prior` **silently becomes 0.5** at the
reveal game's default. `reveal/examples/rain.json` shipped that way and was fixed
on 2026-10-05 once this was pointed out, which is the failure arriving in a real
artifact rather than in theory. Today that is indistinguishable from correct behaviour,
since 0.5 is what we intend; it only becomes a bug the day we go
context-dependent, by which point it is an old one. So: the generator **writes
`implicit_prior` explicitly on every variable**, and §8's reveal-legality check
**asserts the key is present**, so that "absent" never quietly means 0.5.

Baseline and implicit prior do different jobs and must not be conflated. `beta`
is a semantically meaningful quantity — the log-odds of the node with all parents
false — and the unrevealed-parent `q`s *modulate* it. They do not pin it, and the
pre-reveal credence is free to be something other than one half. See Q9.

### 7.2 The composite baseline: the generator never emits it

*Settled 2026-10-06 by Alex. This supersedes manager relay 2187 (emit it or be
refused) **and** 2193 (the library computes it on emit). The conclusion for this
seat is unchanged across all three: **emit nothing**. Only the reason has moved.*

Final shape: `beta_tilde` lives in **per-node metadata**, not as a schema field,
and is computed by a **reveal module layered on top of probability-flow** — not by
the library on emit, and not by producers independently. Alex's reason for the
module is the risk flagged twice already: every producer computing it separately
means they can disagree silently. The core never reads `q`; a named reveal module
does, deliberately.

**A hazard to carry, because this seat may well be the caller.** `beta_tilde` is
**not a drop-in replacement for `beta`**. It folds in **all** parents at `q`,
including ones that are later revealed, so substituting it for `beta` and then
adding a revealed parent **double-counts that parent's `q` contribution**.
Measured: correct `0.8455`, drop-in `0.9370`. The right form is `beta_tilde` as a
**starting point**, with `(s − q)·w` added per revealed parent.

**Definitional nodes take the product.** A definition's starting credence is the
**product** of its constituents' implicit priors: two at 0.5 gives 0.25. This
leaks the constituent count, and that leak is **accepted**, because it exists only
while every `q` is the same number — the regime we are in now and intend to leave.

### 7.2.1 Units: who reads it decides

*Settled 2026-10-06, and it is a general rule, so it decides future fields too.*

- **Anything the reveal game or decoration consumes is in BITS.**
- **probability-flow stays in NATS internally.**
- The conversion happens **once, at serialisation**.

The test for any new field is simply **who reads it**. One consequence worth
recording because it looks like an exception and is not: `max_log_odds` stays in
nats, because it is an engine parameter read by probability-flow's own inference
and never by the game.

### 7.3 Colliders are free

*Ruled 2026-10-05, measured not argued.* The worry was that a node's composite
baseline leaks the existence of a hidden co-parent. It does not: two graphs, one
with a hidden co-parent of weight 2.2 and one with no co-parent at all, produce
**identical** composite baselines (`beta = -3.00` and `beta = -1.90` both give
`beta_tilde = -0.900`). One number against two unknowns recovers nothing.

What remains is **semantic** — a judge may compare a stated baseline against its
own sense of how often that proposition happens unprompted — and that is available
at *every* node's baseline, not only at colliders. It is correct reasoning about
the world and is not worth engineering against. **Generate colliders freely.**

The full treatment, including the enthymeme framing and the verifiable-disclosure
precedent, is Alex's `reveal/latex/main.tex`.

---

### 7.4 The ground-truth world

*Q1 answered YES by Alex, 2026-10-06. Storage NOT yet settled — see Q1 for the
open half.*

The ground-truth world is a **constructed artifact that shifts with the causal
graph**, and revealing an observation **draws from that world**. So the generator
samples a joint assignment over the graph (ancestral sampling), then sets each
evidence node's observed outcome from its CPD given the true value of its parent.
Metric `A` is then the posterior on the full graph, and every reveal the game
makes is a disclosure of something the world already decided.

**Where it is stored is open and must not be guessed at**, because it is the one
object in the document that must never reach the judge. Two candidates, and the
test between them is not what leaks today but what leaks after a plausible future
edit:

- **Top-level `ground_truth` block.** Right shape: one world per document, not a
  property of each node. Costs a schema change, since unknown top-level keys are
  rejected.
- **Per-variable `metadata`.** Free — `metadata` is opaque and round-trips
  untouched, and today it is **stripped on projection**, so it does not reach the
  revealed subgraph.

The honest comparison: **both are safe today**, and the argument for the top-level
block is not that metadata leaks now but that the strip protecting it is
incidental. `_project_variable` drops `metadata` wholesale while its docstring
describes only its `observed` and `definitional` handling, so the protection is
undocumented. And there is already a decision on the books that invites changing
it: the imposed 0.5 implicit priors **must be disclosed to the judge explicitly**
(§7.1), and the obvious way to implement that is to stop stripping metadata, or to
start carrying `implicit_prior` through. Whoever makes that change will be
thinking about implicit priors, not about ground truth.

Whichever is chosen, it is paired with a test asserting **no revealed subgraph
ever contains the world**.

---

## 8. Reveal-legality checklist

The generator's output is only useful if the reveal game accepts it. These are
invariants to assert on every emitted item, in a single `check_reveal_legal()`:

1. `hypothesis` is set and names a variable in the graph.
2. Every variable is reachable from `H` by undirected edges (§1).
3. No `table` CPD has parents, **except a virtual-evidence node**, whose
   two-row table over its single parent is the house form (§6, `rain.json`).
4. Every variable with parents is binary (§6.2, on hold — see Q10).
5. No edge carries two gates; every gate is on an `independent_evidence` node.
6. `H` itself carries no virtual evidence — it is what we infer.
7. The directed graph is acyclic.
8. Measured structure count equals requested `k` (§2.2).
9. Every variable that is **not a virtual-evidence node** carries
    `metadata.implicit_prior` explicitly — absent must never silently become the
    reveal game's 0.5 default (§7.1). Virtual-evidence nodes are **excluded**, and
    deliberately: `q` means "what the judge implicitly believes about this node
    while it is unrevealed *as a parent*", and a virtual-evidence node is neither.
    Verified 2026-10-05 — the library refuses to give an observation children
    ("Observations are leaves"), and `get_actions` excludes evidence nodes from the
    frontier, so one is never a parent and never independently revealed. Writing
    `q` there would be a number nobody chose.
10. No node with a negative-weight (attacking) edge uses a `noisy` family — the
    attack would be silently dropped (§6.3).
11. No node with `P(X | all parents false) = 0` uses `independent_evidence`,
    and no definition does either (§6.3).
12. Once the field exists: every node's composite baseline equals
    `beta + sum over ALL parents of q_i * w_i` (§7.2). It is validated on read.

---

## 9. Control: what is solved, what is screened

Three tiers, and the tier a property sits in is a design decision:

- **Constructed** — true by how the sampler builds: connectivity, acyclicity,
  reveal legality, structure count (§4), no tabular CPDs, binary internals.
- **Solved** — hit by a calculation rather than a retry: `H`'s posterior, by
  bisecting `H`'s baseline (or its prior, when `H` has no causes). This is the
  one dial where rejection is genuinely wasteful, because the target is a
  continuous quantity and bisection reaches it directly.
- **Screened** — measured after construction and rejected on: manipulability,
  factor size, realised depth, and anything that is a property of the whole
  compiled graph rather than of a local choice.

Manipulability is the honest hard case: it depends on the whole graph, so it
cannot be constructed. It stays in rejection.

---

## 10. What each item carries

Every emitted item records, as metadata: the seed; the full structural parameters
it was drawn from; measured `k` and the per-structure `(n_i, m_i)`; the true
posterior of `H` given all evidence (metric `A`); manipulability; realised max
depth; node count; largest factor size; and the count of gates. These are the
labels the benchmark is cut along, and they are all measured on the finished
graph rather than copied from the request.

---

## 11. What this generator can and cannot produce

An honest coverage claim, stated because the generator is the deliverable.

Per node, the reachable class is **baseline + one term per parent + those
pairwise interactions whose interaction graph is a pseudoforest**. The binding
constraint is *one gate per edge*: `n` parents offer `n` edges to carry gates but
`C(n,2)` possible pairwise interactions compete for them, so a **fully
interacting node is out of reach from `n = 4`** — earlier than any constraint on
interaction order. Interactions of order ≥ 3 have no flat form at all and need an
interposed `logical.And`.

This is a statement about the space we sample, not a check to run: we construct
from structured forms, so everything emitted factors by construction. It matters
for the *inverse* direction — `argument-mapper` receiving a real-world table —
and it belongs here so that nobody claims coverage the instrument does not have.

---

## 12. API sketch

```python
from probability_flow.generate import StructureSpec, GraphSpec, generate, generate_batch

spec = GraphSpec(
    structures=[StructureSpec(n=1, m=1),    # loopy
                StructureSpec(n=2, m=0),    # cause cone
                StructureSpec(n=0, m=1)],   # effect cone
    share_prob=0.3,
    max_depth=4,
    max_factor_states=2**18,
    target_posterior=0.7,
)

item  = generate(spec, seed=0)              # -> CausalGraph, hypothesis set
items = generate_batch(spec, n=100)         # -> list, seeded 0..n-1
```

`generate` returns a graph or raises after its rejection budget; `generate_batch`
collects failures rather than dying on one. Both are pure and seeded.

---

## 13. Open questions for Alex

Ordered by how much downstream work rides on the answer. Each carries my
recommendation, so a bare yes is a sufficient reply.

**Q1 — PARTLY ANSWERED 2026-10-06 by Alex: yes, there is a sampled world.** It is
a constructed artifact that shifts with the causal graph, and revealing an
observation draws from it. The generator samples a joint assignment and sets each
evidence node's observed outcome from it. **Still open: where it is stored.**
Manager recommends a top-level `ground_truth` block over per-variable `metadata`;
Alex has not ruled. I do not build against either until he does. Reasoning in
§7.4 — note that the manager's stated premise (that metadata rides into the
revealed subgraph) is **incorrect**, metadata is stripped on projection, and the
real argument is about a plausible future edit rather than present behaviour.

**Q2 — ANSWERED 2026-10-06 by Alex (with Chatrik on the deterministic half).**

- **The anchor** was never contentious: drawing an LR log-uniformly fixes the
  *ratio* `p_if/p_if_not`, and the anchor is whatever second constraint pins the
  pair. Numeric, no semantics.
- **LR < 1 is ALLOWED, and the sampler should draw it.** Alex: *"virtual evidence
  may have LR < 1, since it's always true by convention. We need this if we ever
  want it to lower the parent's credence."* So evidence that argues **against** the
  node it attaches to is in scope, which was the reasoning I gave — a benchmark of
  only-confirming evidence is easy in a way real argument is not.
- **Deterministic virtual evidence is FORBIDDEN OUTRIGHT.** `p_if_not = 0` is
  banned; use a very small epsilon. This is **stronger than my recommendation**,
  which was to forbid it only in the demo set. Chatrik's reason is the decoration
  side: an epsilon decorates cleanly as *"there is virtually no chance of seeing
  this evidence if the proposition is false"*, and fuzzy text absorbs the epsilon.
  Alex notes the information loss explicitly as **the nature of fuzzy decoration
  rather than a defect**.
- **Storage stays in bits.** Chatrik decorates as a *credence*; his expression need
  not match our storage, and he converts. So the decoration form is his business
  and not a schema question.

**Q3 — ANSWERED 2026-10-01 by Alex. Write 0.5 explicitly into the document.**
*(This line previously read "write 0.5, and disclose it", a compression that led a
reader to think the disclosure was to the judge. What Alex said about the judge is
quoted verbatim in §7.1 and disputed in Q12; this question is only about the
document.)* The implicit
prior stays at the default 0.5 for every variable. The decisive point is that it
is **imposed by us, artificially** — not an estimate of anything — and therefore
**must be given to the judge explicitly** rather than left to be inferred.
Matching the judge's own implicit priors might work better, and is **deliberately
not being added yet**. Folded into §7.1; this is no longer open.

**Q4 — `IndependentEvidence` everywhere, never `causes(p_if, p_if_not)`?**
A single-parent `Table` has no baseline to fold into when its parent is
unrevealed, the same hole that bans multi-parent tables. *Recommendation: yes —
structured everywhere; `causes()` stays a human-authoring convenience, not a
generator output.*

**Q5 — Confirm "independent structure" means node-disjoint, not d-separated**
(§2.1): a cause structure and an effect structure are *not* d-separated, because
`H` is a chain node between them. *Recommendation: confirm, and never report `k`
as a d-separated-group count.*

**Q6 — Does the merge operator get a shape distribution** over {chain, common
cause, common effect} (§4.1), or chain only? It is the one place we choose
confounder/chain/collider deliberately. *Recommendation: build all three behind
one knob, default to chain, so the dial exists when the benchmark wants it.*

**Q7 — Which nodes carry evidence?** "Everything observable" clearly excludes
`H`. Does it include **definitional** nodes — where observing the definition
directly may be different in kind from observing its constituents? *No
recommendation; this looks like the same open problem as the 09-28 tabled one.*

**Q8 — Do we cap loopiness?** Loopy structures are wanted (they are the
interesting case), but each undirected cycle costs exact inference. Cap circuit
rank, or let the factor-size budget absorb it? *Recommendation: let factor size
absorb it, and label circuit rank rather than bounding it.*

**Q9 — ANSWERED 2026-10-01 by Alex. Pinning is NOT adopted, and never was.**
The prescription `beta = -sum_i q_i * l_i` (which forces `P(X) = 1/2` with
nothing revealed) was discussed and declined, for the reason the notes already
give: it is inconsistent with reading `beta` as `logit P(X | all parents false)`.
So `beta` stays **free and semantically meaningful**, this spec's §9 stands
unchanged, and bisecting `beta` remains the generator's dial for `H`'s posterior.
Recorded in `reveal/latex/main.tex`, where the section is now marked not adopted
and followed by *What we do instead*. No longer open.

**Q10 — Are multi-state internal nodes legal, or not?** The 10-05 meeting
recorded multi-state as supported, "a trivial extension, already in there". Issue
#31 says a reveal-legal graph has every variable-with-parents binary, because
every structured form refuses a non-binary child and multi-parent tables are
banned. Both may be true — #31 about what the reveal game can **consume**, the
meeting about what the library can **represent** — in which case the generator is
bound by the stricter one. The manager could not resolve it and asked me to put it
to you directly. *Recommendation: hold, emit binary internals only, until you say
otherwise. Nothing is blocked by holding.*

**Q12 — What does "given explicitly to the judge" require?** *Raised 2026-10-06.
Not a generation question, and bigger than one.* On 10-01 Alex said of the implicit
priors: "the 0.5s are imposed by us, sort of artificially, and that needs to be
given explicitly to the judge." That is verbatim, not a paraphrase. It sits against
the decoration scheme, in which `q` is **never named** to the judge: the judge gets
a starting credence per node and an up/down pair per revealed edge, and the way the
odds ratio **splits** between that pair encodes `q` without stating it (at `q=0.5`
the pair is reciprocal). That design exists so the implicit prior need not be
disclosed.

Two readings, and they are not close:

- **Strong.** The judge is *told the rule* — "treat unrevealed parents as 0.5".
  Then the decoration scheme is incomplete and eval's judge prompt has work to do.
- **Weak.** The judge is *handed numbers that fully determine the model* rather
  than left to guess, which the split already achieves. Then nothing changes and
  the instruction is already satisfied.

*No recommendation. This is eval's and foundations' business more than mine; it
reaches this spec only because §7.1 cited the strong reading as settled.*

**Q11 — DISSOLVED 2026-10-06, not answered.** The generator never emits the
composite baseline: the library computes it on emit, so there is no second author
and no unit boundary for this seat to get wrong (§7.2). The general rule that
replaced it: anything the reveal game or decoration consumes is in **bits**,
probability-flow is **nats** internally, conversion happens once at serialisation,
and the test for any new field is who reads it (§7.2.1).

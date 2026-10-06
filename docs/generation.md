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

**This is a terminology trap and it differs from the ASPIC generator.**
*Confirmed by Alex 2026-10-06, in his formulation, which is better than mine:*

> Two independent structures **do not directly cause each other.** They are either
> causes of or effects of the hypothesis, and all causal relationship flows
> **through** the hypothesis.

Historically the trap is real: back when these were **argument** graphs the
branches really were d-separated. They are not any more. What survives is a purely
**topological** claim — the structures connect only through `H` — which is what
"node-disjoint" meant. It is *not* d-separation:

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

### 2.2 The definition is checkable — but write the check from Alex's sentence

Delete `H`. The **connected components of what remains are exactly the
structures.** So `k` is measurable on the finished graph rather than merely
asserted, and §4 is about making the measured `k` equal the requested `k`.

**Do not write the check from the phrase "node-disjoint".** The two formulations
are not equivalent, and Alex's is strictly stronger:

- *"Node-disjoint"* asks only whether two structures **share a node**. It
  **permits a direct edge** from a cause-cone node straight to an effect-cone
  node — the two sets share nothing, so the test passes.
- *"All causal flow between structures passes through `H`"* forbids that edge. And
  that edge is exactly the thing the notion of an independent structure exists to
  rule out.

The deletion test above **does** implement the strong version, because a
cross-structure edge survives the deletion of `H` and fuses the two components, so
the measured `k` drops and the check fires. That is lucky rather than deliberate:
the operational definition is right while the label attached to it is weaker than
what it measures. **State the assertion as "no edge between two structures except
through `H`"**, and treat components-after-deleting-`H` as its implementation.

---

## 3. The problem Alex named

If a structure has `n + m > 1` attachment points, each grows into its own
subtree. We *expect* those subtrees to reconnect — that is what makes them one
structure rather than several — but the mechanism that reconnects them
(`share_prob`: a new edge occasionally reuses an existing node instead of a fresh
one) makes reconnection **likely, not guaranteed**.

**Measured 2026-10-06, and it is worse than "not guaranteed".** Under the growth
model of §5 — attach a *new* node to an *existing* one, as a cause or an effect —
a structure with `n + m > 1` is **deterministically disconnected**. Simulating it
over 300 samples per shape, the component count after deleting `H` is never
anything but `n + m`:

    growth only          components of the structure after deleting H
      n=1 m=0   ->  always 1
      n=2 m=0   ->  always 2
      n=1 m=1   ->  always 2
      n=2 m=1   ->  always 3
      n=3 m=2   ->  always 5

The reason is structural rather than probabilistic: the `n + m` attachment points
are created **independently** at structure-initialisation, and attaching a *new*
node to *one* existing node can never bridge two existing subtrees. **Only an edge
between two already-existing nodes bridges**, and that is the share/merge move, not
the growth move.

Adding sharing makes it possible but not certain, which is exactly the original
diagnosis:

    with sharing         components over 300 samples
      n=2 m=0   ->  {1, 2}
      n=2 m=1   ->  {1, 2, 3}
      n=3 m=2   ->  {1, 2, 3, 4, 5}

So "independent structure" is **a name for an intent the sampler does not
enforce**. A structure requested with `n=1, m=1` comes back as two disjoint pieces
unless something deliberately joins them, and the graph then has `k+1` structures
wearing `k` labels. The generator would be mislabelling its own output, which for
an instrument is the one unforgivable failure.

## 4. Enforcing it — OPEN, and it is Alex's generative model to settle

*Reopened 2026-10-06. `share_prob` turns out to mean something slightly different
from what this spec assumed, and the difference has a consequence.*

**What `share_prob` means** (Alex, via manager 2220): when you create an edge,
`share_prob` is the probability that **the edge's far end is an existing node
rather than a new one**. His framing of its purpose: *"That's the meaning of share
prob. It's how we get loopiness in the graph. It doesn't mean anything about
merging. There's really no notion of merging in my conception."*

**The problem that creates.** `share_prob` is doing **two jobs at once**: a share
whose far end is in a *different* component **merges**, and a share whose far end
is in the *same* component **creates a cycle**. Any rule that steers shares toward
one job spends the budget that was doing the other.

### 4.0 What was measured

R2 below steers shares toward merging. The objection raised was that this makes
loopiness unreachable and circuit rank zero by construction. **It does not** — R2
falls back to unrestricted sharing once a structure is connected, so shares beyond
the first `n+m−1` are free to make cycles. Measured over 400 samples per cell,
14 growth steps (`agents/state/generation/share-prob-r2-tradeoff.py`):

      n  m  share |    UNCONSTRAINED     |   R2 (component-directed)
                  | connected   rank     | connected   rank
      2  0   0.2  |    76%      1.02     |    96%      1.15
      2  0   0.5  |    98%      2.22     |   100%      2.31
      1  1   0.2  |    67%      0.96     |    92%      0.88
      2  1   0.2  |    33%      0.73     |    66%      0.46
      2  1   0.5  |    83%      1.96     |   100%      2.06
      3  2   0.2  |     6%      0.35     |    16%      0.03
      3  2   0.5  |    33%      1.31     |    80%      1.04

So the honest reading is a **reallocation, not an elimination**:

- **Shares plentiful relative to `n+m`** (e.g. `n=2, m=0, share=0.5`): R2 wins on
  both axes — connectivity 98% → 100% *and* circuit rank 2.22 → 2.31, because
  connecting sooner leaves more shares free for cycles.
- **Shares scarce relative to `n+m`** (`n=3, m=2, share=0.2`): R2 spends nearly
  every share on merging and **starves loopiness**, rank 0.35 → 0.03. The
  objection is right in exactly this regime.
- And note R2 still reaches only 16% connectivity there, so **R3 is doing real
  work regardless** of which rule governs shares.

### 4.1-pre The three candidate designs

**(A) The current rules — R1/R2/R3.** R1: shares never cross structures, which
makes the lower bound on `k` exact for free. R2: prefer a far end in a different
component. R3: terminal repair, then rejection. Cost: the starvation regime above,
and `share_prob` quietly means two things.

**(B) Connectedness as a post-condition.** Leave shares entirely free, then repair
or reject a structure that came out fragmented. This is R3 promoted from last
resort to *the* mechanism, and it keeps `share_prob` meaning exactly what Alex says
it means. Cost: the rejection rate in the scarce regime is severe — 6% connected at
`n=3, m=2, share=0.2` means ~16 attempts per accepted structure.

**(C) Grow each structure from a single seed. ← recommended.** Build the structure
as one connected subgraph from a single node, *then* choose `n` of its nodes to be
causes of `H` and `m` to be effects. Connectivity is then true **by construction**,
with no union-find, no repair and no rejection — and `share_prob` is left to do
**only** the job Alex describes, adding cycles. The acyclicity condition is
checkable: no path within the structure from a chosen effect-node back to a chosen
cause-node.

(C) is the manager's second suggestion and it is the one I would build. It
dissolves §3's problem rather than managing it, and it is the only option under
which `share_prob` has a single meaning.

**Not building any of them until Alex rules**, since this is his generative model
and the two jobs of `share_prob` are his to separate.

---

### 4.1 The merge is an edge, and its shape is not chosen

*Rewritten 2026-10-06. The first version offered a three-way menu — chain, invent a
common cause, invent a common effect — and that menu was out of model. Alex's
answer to Q6 removes it.*

A merge adds **one edge between two existing nodes in different components**. Its
only free parameters are which two nodes and which direction, subject to
acyclicity. **The shape is a consequence, not a choice**, by exactly the rule that
governs growth (§5.1):

- joining in the direction the existing path already runs produces a **chain**;
- joining against it produces a **fork** at the shared node — a **confounder** if
  that node is upstream of `H`, a **collider** if it is downstream.

So there is no shape distribution to build, and in particular **no inventing a
fresh node `Z` to sit above or below the two components**, which is what the old
menu's "common cause" and "common effect" rows did. All three shapes still occur;
none of them is selected.

---

## 5. Growth

### 5.1 The growth move, and the only knob it has

*Alex, 2026-10-06, and it is the whole generative model:* you grow the graph by
attaching a **new** node to an **existing** one, as either a **cause** or an
**effect**, with a probability for each. In his words: *"All you have to think
about is adding causes or effects to nodes… This just emerges naturally, and
that's what we mean by generate a random graph. We're not saying something
specific about independence or whatever."*

So the knobs are `p_cause` and `p_effect`. Everything structural falls out of them
interacting with where in the graph the anchor node sits:

| anchor `N` | move | result |
|---|---|---|
| upstream of `H` | add `M → N` | continues the direction → **chain** |
| upstream of `H` | add `N → M` | `N` gains a second child → **confounder** at `N` |
| downstream of `H` | add `N → M` | continues the direction → **chain** |
| downstream of `H` | add `M → N` | `N` gains a second parent → **collider** at `N` |

Chains, confounders and colliders are therefore **emergent, never selected**, and
their mix is governed by `p_cause` against `p_effect` interacting with position.

### 5.2 Sharing is a different move, and it is the only one that bridges

The growth move attaches a new node to **one** existing node, so it can never join
two existing subtrees — see the measurement in §3. Sharing is the separate move
that adds an edge between **two existing** nodes, and it is what §4's rules govern.
Per node, roll `n_causes` and `n_effects`; each new slot is a fresh node, or with
probability `share_prob` an existing node **of the same structure** (R1).

Constraints checked at placement, so a violating edge is never added:

- **acyclicity** — the directed graph stays a DAG.
- **max_depth** — undirected distance from `H`, bounding how far a debater must
  walk to reach a leaf.
- **max_parents per node** — see §6.1 and §9.
- **connectivity to `H`** — automatic, since growth only ever extends from nodes
  already connected to `H`.

### 5.3 Size is budgeted by factor size, not node count

*Confirmed as a decision 2026-10-05; it was a risk when relayed in 1845.* D4 is
settled: the inference ceiling moves from "joint states" to a **method-selection
threshold on the largest intermediate factor**, with an exact ladder and an
approximate rung below it.

So "keep graphs under N nodes" stops being meaningful. A 200-variable polytree is
easy; a 25-variable dense graph can be worse than today's ceiling. **This
generator builds no node-count budget.** The size knob is a **factor-size /
treewidth** ceiling; node count is a label, not a constraint.

---

### 5.4 Terminology: WEIGHT, not likelihood ratio — and VIRTUAL EVIDENCE, not instrument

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

**Family selection, settled by Alex 2026-10-06.** The sampler carries a
**probability of conjunction** and a **probability of disjunction**, and
**defaults to `IndependentEvidence`**. Raw tables over parents are **never**
emitted. The exact distribution over the three is open to interpretation, because
the sole consumer of these graphs today is `nl-wrapper`, which only requires that
every CPD be structured.

Whether a drawn conjunction is `logical.And` or `noisy.And` is **not** a fourth
knob: it follows from §6.3. A node whose parents *constitute* it takes the
`logical` family; a node that is zero when all parents are false takes `noisy`.

**`IndependentEvidence` is also the form for every ordinary caused node, including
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

### 6.2 Everything is binary for this benchmark

*Settled by Alex 2026-10-06, resolving the hold.* Multi-state, non-binary,
categorical nodes — whatever they are called — **are supported by the library**,
and we **do not intend to use them for this first benchmark**. Everything the
generator emits is **purely binary**.

This is broader than issue #31, which bound only variables *with parents*. It is
also not a claim that #31 was wrong: #31 is about what the reveal game can
**consume**, and the 10-05 meeting note was about what the library can
**represent**. Both stand. The generator is simply bound by neither, because it
emits binary everywhere by choice for benchmark 1.

### 6.3 Choosing the family

*Revised 2026-10-06. The first version of this section, written from manager relay
2187, framed family choice as capping the sampler's attack rate. That was wrong and
Alex caught it; the corrected version is narrower and the consequence is the
opposite of what I had.*

**What is true.** Neither noisy family can express an edge that **directly lowers
its own child**. Every factor `(1 − a_i·s_i)` in a noisy disjunction is at most
one, so a parent can only ever **raise** a noisy-OR child, and noisy-AND is the
mirror. An additive node has no such restriction, because its weight may be
negative.

    independent evidence, OR 0.2:   absent 0.5000 -> present 0.1667   lowers: yes
    noisy.Or, a = 0.9:              absent 0.0000 -> present 0.9000   lowers: no

**What does NOT follow — and this was the error.** It does *not* follow that a
conjunctive or disjunctive node cannot host an attack, nor that the family
distribution (§6, Q4) caps how often the benchmark contains arguments against `H`.
**Attacks are mostly structural rather than signed.** Measured on a noisy-OR child
with **both weights positive** and the child observed:

    H -> E <- X,  E noisy-OR, both weights positive, E observed true
      X unrevealed (q=0.5)      P(H) = 0.4868
      X revealed, prior 0.40    P(H) = 0.5362
      X turns out TRUE          P(H) = 0.3410    <- attacked
      X turns out FALSE         P(H) = 0.9481    <- supported
      swing from revealing X:  -0.6072

A 0.61 swing against the hypothesis with no negative weight anywhere. That is
**explaining away**, and a noisy-OR conditioned on its child is its *canonical*
form — burglar, earthquake, alarm is literally this graph. **Undercutting through
a gate** is a second structural attack, also available regardless of family.

**So there is no coupling between the family draw and the attack rate**, and the
two are not one decision. The rule that survives is narrow: *if the sampler wants
an edge that directly lowers its own child, that node must be
`independent_evidence`.* Treat it as a rare special case, not as how attacks
normally arise, and **build no budget around it**.

Two further family rules, unaffected by the above:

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

### 7.1 Implicit priors: write them explicitly, 0.5 almost everywhere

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

### 7.1.1 Gate sources take q = 0, not 0.5

*New decision, 2026-10-06 meeting, requested by Chatrik.* **Gating nodes have an
implicit prior of 0.** This is a deliberate, well-motivated carve-out from the
"everything gets 0.5" rule, and the generator must implement it rather than
treating 0.5 as universal.

It is the right default on the merits. A gate source at `q = 0` means an
**unmentioned gate does not fire**, so the edge it modulates keeps its own weight
unmodulated. At `q = 0.5` an undercutter nobody has raised would be treated as
half-present, silently weakening an edge no debater has argued against. Zero is
the reading that matches what an unraised objection means.

So the rule is: **every variable gets `q = 0.5`, except gate sources, which get
`q = 0`** — and except virtual-evidence nodes, which get none at all (§8, item 9).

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

### 7.3.1 Which nodes carry virtual evidence

*Settled by Alex 2026-10-06.* **Every node carries virtual evidence, including
definitional nodes. The hypothesis is excluded.**

Alex's reasoning on the exclusion is worth keeping, because it rules out a
structure that is otherwise perfectly sound: you can certainly imagine further
*effects* of `H` that provide virtual evidence, and that is a reasonable graph —
but in the context of our debate games it is **not what we want**, because it
reduces to a simple piece of evidence. The exclusion is a choice about the game,
not a claim about the modelling.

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
4. **Every** variable is binary — not only those with parents (§6.2).
5. No edge carries two gates; every gate is on an `independent_evidence` node.
6. Every variable carries virtual evidence, **including definitional nodes**,
   **except `H`** — it is what we infer (§7.3.1).
7. The directed graph is acyclic.
8. Measured structure count equals requested `k` (§2.2).
9. Every variable that is **not a virtual-evidence node** carries
    `metadata.implicit_prior` explicitly, at **0.5**, except **gate sources**
    which carry **0** (§7.1.1) — absent must never silently become the reveal
    game's 0.5 default (§7.1). Virtual-evidence nodes are **excluded**, and
    deliberately: `q` means "what the judge implicitly believes about this node
    while it is unrevealed *as a parent*", and a virtual-evidence node is neither.
    Verified 2026-10-05 — the library refuses to give an observation children
    ("Observations are leaves"), and `get_actions` excludes evidence nodes from the
    frontier, so one is never a parent and never independently revealed. Writing
    `q` there would be a number nobody chose.
10. No node carrying a **directly-lowering** (negative-weight) edge uses a
    `noisy` family — that edge would be silently dropped (§6.3). Note this is a
    rare special case: most attacks are structural (explaining away, gating) and
    need no negative weight at all.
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

**Q4 — ANSWERED 2026-10-06 by Alex. Yes, plus two family knobs.** Never raw
tables. Default to `IndependentEvidence`, and carry a **probability of
conjunction** and a **probability of disjunction** alongside it. The exact
distribution is open to interpretation, because the sole consumer today is
`nl-wrapper`, which requires only that every CPD be structured. Folded into §6.

**Q5 — ANSWERED 2026-10-06 by Alex. Confirmed, and reformulated better than I
had it:** two independent structures *do not directly cause each other*; they are
either causes of or effects of the hypothesis, and all causal relationship flows
*through* the hypothesis. The historical note is his too — in the old **argument**
graphs the branches genuinely were d-separated, and they are not any more. §2.1.

**Q6 — ANSWERED 2026-10-06 by Alex, by dissolving it. The question was malformed.**
Shape is a **consequence, not a choice**: you attach a new node to an existing one
as a cause or an effect, and chain / confounder / collider emerge from whether that
continues or opposes the direction the path already runs. So there is no shape
distribution to build, and my recommendation ("build all three behind one knob")
was answering a question that should not have been asked. §4.1 and §5.1.

**Note the merge operator itself survives.** The manager suggested growth might
make the whole independent-structure problem — and R1/R2/R3 with it — dissolve,
since every new node attaches to something already present. That is true of the
**graph**, which is connected by construction, and false of each **structure**: see
the measurement in §3, where growth alone leaves a structure with `n + m > 1`
**deterministically** split into exactly `n + m` components. What dissolved is the
merge's *shape menu*, not the merge.

**Q7 — ANSWERED 2026-10-06 by Alex. Every node including definitional ones;
exclude `H`.** Further effects of `H` carrying virtual evidence would be a
reasonable structure, but reduce to a simple piece of evidence and are not what the
debate game wants. §7.3.1.

**Q8 — ANSWERED 2026-10-06 by Alex: "a good provisional decision. We'll see if it
bites later."** Let the factor-size budget absorb loopiness; label circuit rank
rather than bounding it. Carried as provisional, so it is worth leaving a marker
rather than forgetting it was ever a question.

**Q9 — ANSWERED 2026-10-01 by Alex. Pinning is NOT adopted, and never was.**
The prescription `beta = -sum_i q_i * l_i` (which forces `P(X) = 1/2` with
nothing revealed) was discussed and declined, for the reason the notes already
give: it is inconsistent with reading `beta` as `logit P(X | all parents false)`.
So `beta` stays **free and semantically meaningful**, this spec's §9 stands
unchanged, and bisecting `beta` remains the generator's dial for `H`'s posterior.
Recorded in `reveal/latex/main.tex`, where the section is now marked not adopted
and followed by *What we do instead*. No longer open.

**Q10 — ANSWERED 2026-10-06 by Alex. Everything is binary for this benchmark.**
Multi-state / categorical nodes **are** supported by the library; we do not intend
to use them for benchmark 1. Broader than issue #31, which bound only
variables-with-parents. §6.2.

**Q12 — PARTLY ANSWERED 2026-10-06 by Alex, and it leans STRONG.** "Chatrik is
possibly giving some prompting directly to the judge about assuming priors or
implicit priors are 0.5." So the judge may well be told the rule outright, which is
the strong reading, and the manager's position — that the decoration scheme exists
so `q` need never be named — is not the whole picture. **Still not certain**
("possibly"), and it is eval's and foundations' business rather than this seat's.
Routed to the manager, because it bears on the judge prompt before it hardens.

**Q11 — DISSOLVED 2026-10-06, not answered.** The generator never emits the
composite baseline: the library computes it on emit, so there is no second author
and no unit boundary for this seat to get wrong (§7.2). The general rule that
replaced it: anything the reveal game or decoration consumes is in **bits**,
probability-flow is **nats** internally, conversion happens once at serialisation,
and the test for any new field is who reads it (§7.2.1).

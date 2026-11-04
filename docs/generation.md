# Generating synthetic causal graphs

**Status: the generative model is APPROVED (Alex, 2026-10-06), and
`probability_flow/generation.py` implements it.** Written 2026-09-30 by the `generation` seat to the spec Alex gave at the
2026-09-25 meeting, refined with him 2026-09-29 to 10-06. Eleven of twelve open
questions are settled; §13 records each with its answer and who gave it.

Two things are still open and **neither blocks the structural sampler**: where the
ground-truth world is stored (Q1's second half) and whether the judge is told the
implicit priors outright (Q12, which is eval's business more than this seat's).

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
(`debate_pipeline.causal_environment.CausalEnvironment`), which builds a
**revealed subgraph** by filtering the document down to the revealed variables and
the edges between them, and grows that subgraph outward from the hypothesis one
node at a time.

Two consequences, both hard constraints rather than preferences:

- **The graph must be connected**, and every node reachable from `H` by
  undirected edges. The reveal game can never reach a node that is not, so an
  unreachable node is not "extra context" — it is a silent contributor to the
  true posterior `A` that no debater can ever put in front of the judge.
  (Issue #30 records a shipped example that went out as two components, with
  nothing in the library able to notice.)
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

## 3. The problem Alex named, and why it is now retired

*Kept because the measurement is the reason the model changed, not as live
guidance. The design in §4 makes this problem unreachable.*

The original model grew `n + m` branches **out of** `H` and relied on `share_prob`
to reconnect them into one structure. Alex named the gap himself (09-25): if a
structure generates more than one node attached to `H`, we expect them to connect
at some point, and `share_prob` alone does not guarantee it.

Measured 2026-10-06, and it was worse than "not guaranteed". Under growth —
attach a *new* node to an *existing* one — a structure with `n + m > 1` was
**deterministically** disconnected, because the `n + m` attachment points are
created independently and attaching a new node to **one** existing node can never
bridge two existing subtrees:

    growth only, 300 samples per shape, components after deleting H
      n=1 m=0 -> always 1     n=2 m=1 -> always 3
      n=2 m=0 -> always 2     n=3 m=2 -> always 5

Adding free shares made connection possible but not certain (`n=3, m=2`,
`share=0.2` reached 1 component only **6%** of the time), and forcing shares to
merge — the `R2` rule this spec used to carry — bought connectivity by spending
the budget that makes loops. Scripts:
`agents/state/generation/{growth-connectivity-check,share-prob-r2-tradeoff}.py`.

**None of this applies to the approved model**, because nothing is ever in two
pieces.

---

## 4. The approved generative model

*Approved by Alex 2026-10-06.* **Grow each structure as a connected DAG in its own
right, then designate `n` of its nodes as causes of `H` and `m` as effects of `H`.**

`n` and `m` keep exactly their meaning from §2 — how many places this structure
touches `H`. What changes is that **connectedness is an invariant of construction**
rather than something a later phase establishes. There are never two pieces, so
there is nothing to detect, repair, reject or force.

**Alex's reason for not simply forcing early connection, which is the part worth
carrying:** forcing two `H`-adjacent branches together straight away guarantees
only **tight loops around the hypothesis**. Growing first and attaching afterwards
gives **long-range loops for free**.

### 4.1 What this retires

- **R1 stays.** Shares are drawn only from within the current structure, never
  across it. That also delivers node-disjointness and an exact structure count.
- **R2 goes.** The union-find rule forcing each share to merge components is
  exactly what would have made loopiness unreachable: a loop *is* a share within a
  component, so a rule that every share joins two components forbids every loop.
  Q8 on circuit rank would have had no subject.
- **R3's repair and rejection go** as a connectedness backstop. Rejection may stay
  for other invariants; it is not load-bearing here.
- **The merge operator goes entirely**, and with it the shape menu already removed
  under Q6.

### 4.2 The one constraint the new model introduces

Attaching a connected structure to `H` at several points can close a **directed
cycle**: if `X` is an effect-attachment (`H → X`) and `Y` a cause-attachment
(`Y → H`) and a path runs `X → … → Y` inside the structure, then
`H → X → … → Y → H` is a cycle.

**The rule: no cause-attachment may be a descendant of any effect-attachment.**

Core shipped the causal order for exactly this on 2026-10-06 (`73683bb`, now behind
`252f461` on `causal-graphs`):

```python
ok = not any(y.is_effect_of(x) for x in effect_attachments
                               for y in cause_attachments)
```

**Use the predicates, not the operators.** Verified on the shipped code:

    a.is_cause_of(d)  -> False          # a and d unrelated
    a.is_effect_of(d) -> False
    a < d             -> TypeError: "INDETERMINATE causal relation"
    sorted([c, a, b]) -> ['a','b','c']  # a chain sorts cause-first
    sorted([c,a,b,d]) -> TypeError      # one unrelated node and it raises

The operators are strict and **temporal** — `a < b` means `a` is a cause of `b` —
and they **refuse** an indeterminate pair rather than returning `False`, so that
`sorted()` fails loudly instead of inventing an order. For the attachment check
*"no path either way"* is a legitimate and common outcome, so the predicates are
the right tool and `<` would raise on the ordinary case.

### 4.3 Every loop through H is undirected

Since §4.2 forbids the directed cycle, every cycle through `H` is an **undirected**
one: `H` as a **collider** between two cause-attachments, or as a **confounder**
above two effect-attachments. That is the earthquake-and-two-alarms shape, and it
is the loopy case §2 wants. **"`H` sits in a loopy structure" never licenses a
directed cycle.**

---

## 5. Growth

### 5.1 The growth move, and its two knobs

*Alex, 2026-10-06:* you grow by attaching a **new** node to an **existing** one, as
either a **cause** or an **effect**, with a probability for each — *"All you have
to think about is adding causes or effects to nodes… This just emerges naturally,
and that's what we mean by generate a random graph."*

So the first knob is `p_cause` against `p_effect`, and chain / confounder /
collider are **emergent, never selected** (Q6): continuing the direction of the
path already running through the anchor makes a chain; opposing it makes a fork,
which is a confounder above `H` and a collider below it.

**The second knob is how the anchor is chosen**, and it is the shape dial. Measured
over 400 samples per cell (`agents/state/generation/seed-growth-shape.py`), where
*span* is the undirected diameter — a chain of size `n` has `span/size → 1.0`, a
star has span 2:

    size   anchor    | span  span/size  leaves  max degree
      8    uniform   | 4.72    0.59      2.8      3.6
     16    uniform   | 7.01    0.44      5.5      4.6
     32    uniform   | 9.66    0.30     10.7      5.8
     32    recent    |18.22    0.57      9.5      3.8
     32    degree    | 8.34    0.26     11.5      8.2

The concern that single-seed growth gives "one long structure with side-shoots"
is **a property of the anchor rule, not of single-seed growth**. Under **uniform**
anchoring `span/size` *falls* as the structure grows (0.59 → 0.44 → 0.30) and span
grows sub-linearly: these are bushes, not chains. Recency-biased anchoring is what
produces the long thin shape (`span/size` 0.57 at size 32, span growing nearly
linearly), and degree-preferential anchoring gives the bushiest structures with
hubs (max degree 8.2).

So `anchor_rule ∈ {uniform, recent, degree}` is a real dial over argument shape,
with uniform the default.

### 5.2 share_prob does exactly one job

When an edge is created, `share_prob` is the probability that **its far end is an
existing node rather than a new one**. Under the approved model that is its only
job: **adding cycles inside a structure that is already connected**. Nothing is
ever forced to fire, and there is no merging — Alex: *"there's really no notion of
merging in my conception."*

Shares are drawn only from within the current structure (R1), which is what keeps
structures node-disjoint and the structure count exact.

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

**The name is "gate", not "undercutter"** (Alex, 2026-10-07). An earlier version of
this spec called them undercutters, which I had generalised out of one phrase in a
meeting relay. It is wrong on the substance. `weight_when_gated` **replaces** the
edge's weight rather than scaling it, so a gate is a **multiplexer**: it can weaken
an edge, strengthen it, or reverse its sign. The library says so in `Gate`'s own
docstring — *"gating generalises undercutting rather than only weakening"* — and
undercutting is the single special case `weight_when_gated == 0`.

It is not only a naming preference. Measured on this generator's own output, 691
gates over 150 seeds:

      hard, w' = 0 (the undercut case)      0.0%
      weakened,  |w'| < |w|                68.5%
      strengthened, |w'| > |w|              3.8%
      reversed, the sign flips             27.8%

So **31.5% of what the generator produces are not undercuts at all**, and with the
current `gate_weight_bits_range` the pure undercut never occurs. Calling the knob
`undercut_prob` was wrong about a third of its own output.


*Redesigned 2026-10-07 by Alex. This REVERSES the co-cause rule this spec carried
on 10-06, under which the gate source was drawn from the target's existing
parents. Alex: "well then the design is wrong. We do not want the edge."*

A gate is a **new node** that **targets an edge**. It is rolled **per
edge** at construction, not per node:

- the gate source is a fresh node, never an existing parent of the target;
- it contributes no cause of its own, so it is **not counted as ordinary fan-in**
  and not in `N`;
- it carries `q = 0` (§7.1.1) and its own **cluster tag** and closed
  subcomponent (§2.3);
- it is still a node in the graph and still **revealable**;
- **`H` is never gated and never a gate.** Its attachment edges do not roll.
  Alex: *"This decision may be subject to change in the future, but that's what it
  is now."*
- an edge **incident to** an already-gated edge does not roll.

Gates live **only** on `independent_evidence`, so a node carrying one is forced
into that family — which is also why such a node was never in the definitional
pool (§6.4).

**One divergence, reported upward rather than worked around.** The library
**refuses** a gate whose source is not also a parent edge of the target, and it is
right to: `P(target | cause, gate)` genuinely depends on the gate,
so the dependency must exist in the network. That is arithmetic, not a
representation choice. The consequence is that the `gate -> target` edge
exists and is emitted as `kind: "causal"`, indistinguishable in `edges` from an
ordinary cause — which is exactly what Alex asked not to have, and what Chatrik is
stripping by hand.

What identifies a gate in the document is that it appears as a
**`gates[].source`**. That alone, and nothing else. It is tempting to add "and
carries weight 0.0", and that is wrong: an ordinary cause may honestly have a zero
weight, so the conjunction matches things that are not gates. The weight
answers a *drawing* question — whether the node is also a direct cause and so needs
its own arrow — which is what `viz` uses it for, correctly. It cannot answer an
identity question.

### 6.1.2 A gate's component lives INSIDE its structure

*Alex, 2026-10-08, correcting what this spec had. Gates used to be placed in a
second phase over a finished structure, each getting a component of its own that
was **additional** to the structure's size. That was wrong in three ways at once.*

- **A sub-component's nodes count toward its structure's size.** They sit *within*
  it. A structure asked for 22 nodes yields 22, however they are distributed
  between its root cluster and its gates' components.
- **Growth picks an anchor from every node in the structure, sub-components
  included.** That is what lets a sub-component grow at all, and it needs no new
  machinery — it is the existing `anchor_rule` over a larger pool.
- **Gates nest.** A gate may be rolled on an edge *inside* a sub-component, so an
  edge in `"0"` yields a gate in `"0.0"`, an edge inside `"0.0"` yields `"0.0.0"`,
  and so on. Measured at `gate_prob = 0.6`, tags reach depth 6.

Closure is unchanged and is what keeps a sub-component meaningful: a new node
inherits its anchor's cluster, a shared far end must already carry that cluster,
and **the only edge that ever crosses a cluster boundary is a gate's own edge** to
the node whose edge it modulates. Measured over 450 structures: zero crossings.

Two consequences worth stating:

- **Only the root cluster offers attachment points.** Attaching `H` to a node
  inside a closed sub-component would be a second edge across its boundary.
- **The root cluster is owed `n + m` nodes before anything else may grow.** Until
  it has them, growth is confined to the root and no gate is rolled. Without that
  reservation a structure can spend its budget on sub-components and leave itself
  unable to attach — not a rare corner: the zoo's `StructureSpec(3, 0, 8)` hit it
  on the first build. The reservation removed the failure mode entirely, and took
  the pre-existing acyclicity rejections with it, since those were downstream of a
  thin root: **300/300 across every configuration tried**, where `size=6,
  gate_prob=0.5` previously failed ~9%.

An edge whose target is itself a gate node is eligible for gating like any other,
provided both ends share a cluster — which reads as an argument against the gate
rather than against what it gates, and is a real shape.

### 6.1.5 Definitional nodes: three passes, and type is mostly DERIVED

*Built 2026-10-07 to Alex's specification. This closes the gap §6 declared, where
`conjunction_prob` and `disjunction_prob` produced `noisy.And` / `noisy.Or`, which
are CAUSAL rather than CONSTITUTIVE.*

**The order is forced by the library, not chosen.** A `Definition` refuses a causal
in-edge and an ordinary node refuses a constitutive one, so a node's type must be
settled **before a single edge is added**. The whole topology is therefore planned
as names, typed, and only then built.

**Pass 1 — topology**, including gates and their components.

**Pass 2 — typing, and most of it is derived rather than rolled.** A gate targets
an edge, and a gate-targeted edge is causal by definition, so a node with one is
**already ordinary** — and since a node's type fixes *all* its in-edges, every
other edge into it is causal too. Ordinary-ness propagates outward from gated
edges. Only what is left undetermined is rolled, at `definitional_prob`. Three
exclusions: `H` (Alex: *"for now, H is excluded from being definitional"*), any
node with fewer than **two** parents (*"the role does require at least two
constituents"* — a one-parent definition is an identity), and roots, which fall
outside entirely since their CPD is just a prior.

**Pass 3 — CPDs, conditional on type.** Two different things are true here and
they must not be collapsed:

- **What is ALLOWED.** Ordinary nodes may take `noisy.*` or
  `independent_evidence`; definitional nodes take **`logical.*` only**, with their
  own leak range and operator weights rather than the ordinary parameters.
- **What is DRAWN, today.** `conjunction_prob` and `disjunction_prob` both default
  to **0.0**, so ordinary nodes are **independent evidence only**. Alex,
  2026-10-07: *"If you add definitional nodes and constitutive edges separately, I
  would keep both of these at zero… constitutive/definitional nodes might have the
  exotic CPDs, and the rest of them are just independent."*

The two knobs **stay** rather than being removed — Chatrik asked for them to be
left in and merely defaulted to zero. Noisy ands and ors on ordinary nodes are
something Alex wants later: *"having ands and ors other than the definitions makes
sense as a real-world thing, but probably not right now, because there's a lot to
deal with already."* Alex's
reasoning: the rule is *"actually only that it doesn't make sense for definitions
to have independent evidence CPDs"*. Noisy definitions are reasonable in general
and may come later, and it is barely a restriction on ordinary nodes, since a
noisy OR reduces to a logical OR in the limit.

**Do not collapse passes 2 and 3.** LOGICAL is a property of a *CPD* and
DEFINITIONAL is a property of a *node*; they travel together here by choice, not
necessity.

Verified over 120 seeds: 132 definitional nodes, none of them `H`, none with fewer
than two constituents, none carrying a gate, and none with a non-constitutive
in-edge. End to end through the reveal game, **B converges to A at full reveal**
on a graph carrying both gates and definitional nodes.

**One instruction I could not act on, flagged rather than guessed.** The relayed
spec says *"evidence-eligible nodes are forced into independent evidence, other
CPD-family probabilities zeroed"*. Every node in this benchmark carries virtual
evidence (§7.3.1), so read literally that zeroes every other family everywhere and
contradicts the two lines above it. "Evidence-eligible" must mean something
narrower, and I do not know what. Not implemented.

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

**A conjunctive or disjunctive CPD needs at least two parents** (Alex,
2026-10-08). An `And` over one conjunct is just that conjunct and an `Or` over one
disjunct likewise, so neither says anything the edge did not already say. The
filter sits on the **eligible family set** at assignment time rather than being a
repair afterwards: fan-in is fixed by pass 1, so the question is already
answerable when the family is chosen, and the mass falls through to
`independent_evidence`, which is what a one-parent ordinary node should carry.

Alex said "conjunctive"; the same argument covers **disjunctive** with no
remainder, so both are filtered.

Measured before implementing, because the guard is worth nothing if the case
cannot arise. On the **shipped defaults** it could not: with
`conjunction_prob = disjunction_prob = 0.0` no ordinary node draws a noisy family
at all, and definitional nodes already require two constituents — 0 occurrences
and 0 definitional nodes with one parent, over 200 graphs. But at the settings the
**notebook and the zoo** use (0.15 each), **486 of 875 noisy nodes had fan-in 1**
— 257 `And` and 229 `Or`. So it was unreachable in the benchmark configuration and
common in exactly the two places the graphs get looked at.

**Which logical families a definitional node may draw is a parameter**
(`definition_cpds`, Alex 2026-10-12). It takes the **classes themselves**, as a
sequence sampled uniformly or a dict of weights — classes are hashable, so they key
a dict perfectly well:

    definition_cpds = [logical.And, logical.Or]            # a coin flip
    definition_cpds = {logical.And: 0.7, logical.Or: 0.3}  # weighted

**The default is `(logical.And, logical.Or)`** — the coin flip between two Alex
described. That settles the open question about the counted operators by *not
drawing them by default* rather than by removing them, which is the same
keep-the-parameter-default-it-to-zero shape he and Chatrik chose for the noisy
knobs.

`AtLeast`, `Exactly` and `AtMost` remain usable and are deliberately out of the
default. Two different things were conflated here until 2026-10-27, and separating
them is what settled the open question:

**`AtMost(k == n)` is not degenerate, it is ILLEGAL, and it was being drawn.**
`AtMost.holds` is `count <= k` and `count` runs `0..n`, so `k == n` is
unconditionally true and the node stops depending on its constituents. The library
refuses to build one — *"that is a constant, not a definition"* — so the generator
was not producing a weak graph, it was producing **no graph**: `generate` raised.
`P = 1/n`, which is **50% at two constituents**. It accounted for the entire
observed rejection rate, all 3 of 24 canonical seeds, and for nothing else.
`AtMost` now draws `k` from `1..n-1`.

**The fix is specific to `AtMost` because the problem is.** Only an upper bound can
be satisfied by everything. `AtLeast` is meaningful at both ends — `k=1` is `Or`,
`k=n` is `And` — and `Exactly` at every `k`. Narrowing them too would have removed
real operators to no purpose.

Nothing generated before the fix can carry a degenerate `AtMost`, because the
default pool is `(And, Or)` and neither takes a threshold. It only ever bit a caller
who passed `AtMost` explicitly — which is exactly what someone exploring other kinds
of argument would do, so it was a trap laid for the next person rather than a live
fault.

**What remains is the genuine redundancy, and it is a choice rather than a bug.** At
the ends, `AtLeast(1)` *is* `Or`, and `AtLeast(n)` and `Exactly(n)` *are* `And`. Over
120 seeds, 26 of 124 definitional CPDs (21%) were degenerate or a duplicate of a
simpler operator, with only 13 of 39 counted draws genuinely distinct. Subtracting
the illegal `AtMost` draws from that count leaves duplication, not nullity: a node
that says `And` by another name still says something. Whether to exclude those ends
too is open, and it is a question about variety rather than correctness.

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
unmodulated. At `q = 0.5` a gate nobody has raised would be treated as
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

### 7.3.2 What the evidence is eventually revealed to say

*Alex, 2026-10-12, routed via `manager`.* `evidence_observed` controls the value a
virtual-evidence node eventually reveals:

    "world"   drawn FROM the sampled world   (the default)
    True      always revealed true
    False     always revealed false
    0.0-1.0   revealed true with that probability

His three settings are **one parameter whose named extremes are 1.0 and 0.0** —
*"true, false, ran— yeah, or, like, just, like, probability that the evidence is
true"*.

**The reported problem is not a bug in the draw, and that matters for the default.**
Chatrik reported that generated graphs come up `observed=False`. Measured over 300
graphs, observations are **71.7% false and 28.3% true** — and the first shipped
generator (`373b477`) gave 71.5% / 28.5%, so no version ever produced all-false.
What does happen is that a *small* graph often comes out all-false by chance:

    structure size  4    28.2% of whole graphs have every observation False
    structure size  6    19.8%
    structure size  8     7.8%
    structure size 12     1.8%
    structure size 20     0.0%

So looking at one size-4 graph and seeing nothing but `False` is roughly a one-in-
four event. The skew itself is downstream of priors (0.1–0.6) and baselines
(0.02–0.3) making nodes mostly false, and a false node reading positive only at its
false-positive rate, which averages 0.19. The knob is therefore a **control**, not
a repair.

**THE DEFAULT IS NOW `True`. This reverses the ruling above, which said the default
stays `"world"`.** *Alex, 2026-11-04, routed via `manager`: "a convention here is
that we want all of the virtual evidence to be true. It's all going to be observed
as true."* The reading is the **report** — "the record says this holds" — and the
likelihood ratio carries whether that report helps or hurts its parent. The
hand-built graphs already satisfied the convention (speeding-play 7/7, junction9
19/19, kic9 19/19); the generated ones did not, at 264 True against 700 False.

**The cost argued on 2026-10-12 is real, and narrower than it was written there.**
That argument lumped a fixed value together with a flat probability. They differ:

- A **flat probability** does sever the reading from the node. The value no longer
  depends on the parent while the CPD still claims it does, so the document asserts
  *"this instrument has likelihood ratio 5"* about a value a coin chose.
- A **fixed `True`** is a deliberate conditioning, not a severance. **A** becomes
  P(hypothesis | every report positive), which is a posterior of the model and is
  the one a judge shown asserted facts is actually holding.

What a fixed `True` does cost is the sampling interpretation: **A** is no longer the
posterior given a *sample from the joint*, so a set built this way is **not a sample
of worlds and must not be described as one**. That sentence is the whole of the
remaining cost, and it is a documentation duty rather than a modelling defect.

**The reversal also repairs `p_evidence_against`, which the old default silently
overrode.** Measured on the fifty-graph set: under `"world"`, 530 of 964 evidence
channels argued **against** their parent, 55%, while `p_evidence_against` asked for
25%. The readings were setting the attack rate, not the knob — most nodes are false,
a false node mostly reads `False`, and a `False` reading inverts a supporting
channel. Under `True` the realised rate is 224 of 964, 23%, which is the knob. So
the convention makes that parameter mean what it says.

**It does not fight `p_evidence_against`.** They are separate axes and compose:
with `evidence_observed=True` and `p_evidence_against=0.5`, every instrument reads
true while 51% of them argue *against* their parent.

### 7.3.3 Evidence strength by depth, and where the depth limit actually comes from

*Alex, 2026-10-23, naming one of two structures he wants: "a situation where all
the strongest evidence is on the leaves, and they have to get all the way down to
the leaf nodes to reveal it."* `evidence_depth_tilt` delivers the layout. Whether
it delivers the debate depends entirely on `weight_bits_range`, which is the
correction in this section.

**What the knob does.** Centred on the middle depth, so it redistributes rather
than inflates. Re-measured 2026-10-26, after the evidence pair was fixed (§7.3.4)
so the tilt moves the weight instead of the anchor, over 120 graphs per setting:

      tilt   |bits| shallow   |bits| deep   ratio
      0.0         2.24             2.17      0.97
      1.0         1.98             2.76      1.40
      3.0         1.54             3.90      2.53
      5.0         1.25             4.77      3.81

Shallow evidence gets weaker by as much as deep gets stronger. An **uncentred**
first attempt raised everything — shallow went 1.86 → 3.57 alongside deep — which
is a volume knob wearing a layout knob's name, and it is why this one is centred.
It used to reach only 1.58 at tilt 5 because it worked by moving `p_if_not` to lift
the clipping ceiling; now that the weight is sovereign it moves the weight directly.

#### The correction: it is our weight range, not the format

An earlier version of this section said strong leaf evidence is *irrelevant*
evidence and that depth "cannot be bought with evidence strength, since each hop
costs roughly 2.5 bits while the ceiling caps evidence at 5.6." **The second
clause is wrong, and the first is true only of the weights we ship.** The manager
tested the claim independently and found depth-4 evidence swinging H by 0.50 at 8
to 12 bits per link; this is my own replication, on a lone chain of symmetric
links with one piece of evidence at depth d, `|ΔP(H)|`:

      bits per link      d1      d2      d4      d6
           1.0         0.067   0.011   0.000   0.000
           2.0         0.130   0.043   0.005   0.001
           4.0         0.233   0.140   0.050   0.018
           8.0         0.343   0.303   0.236   0.184
          12.0         0.377   0.365   0.343   0.322

At 12 bits a hop costs almost nothing and depth 6 still moves H by 0.32. The
formalism reaches deep evidence perfectly well. **`weight_bits_range = (0.5, 4.0)`
does not**, and that is a parameter we chose.

#### Which of the two limits binds: the ceiling or the link weight

The live question the manager put next to this. Separating them needs a third
row — the deep node **pinned true**, which is the most any evidence could ever
achieve — against the strongest pair the format allows (`p_if_not = 0.001`, 9.95
bits) and against a shipped draw:

      bits/link   mode           d1      d2      d4      d6
         2.0      pinned        0.167   0.056   0.006   0.001
         2.0      best legal    0.166   0.055   0.006   0.001
         2.0      shipped       0.109   0.036   0.004   0.000

        12.0      pinned        0.485   0.470   0.441   0.415
        12.0      best legal    0.484   0.469   0.440   0.414
        12.0      shipped       0.316   0.307   0.288   0.271

**The ceiling costs nothing.** "Best legal" matches "pinned" to three decimals at
every depth and every link weight: evidence at 9.95 bits is already
indistinguishable from certainty, so raising the ceiling would buy exactly zero
depth. And **shipped evidence loses a constant factor, not a depth-dependent
one** — 0.65 of the structural maximum at 2 bits and depth 1, and 0.65 of it at 12
bits and depth 6. Evidence strength is a uniform multiplier on the whole graph.

So the decomposition is clean, and it is one-sided: **the depth limit is the link
weight range, essentially in full.** Evidence strength scales the answer; only
`weight_bits_range` changes its shape across depth.

What still stands from the earlier measurement: at the **shipped** weights,
influence decays about fivefold per hop, depth 4 lands at 1–3% of depth 1, and an
H-outward reveal order puts 1–2% of total movement in the last third of reveals.
That is a true description of the graphs we have been generating. It is not a
property of the representation, and the fix is a knob, not a redesign.

**Use the tilt for the layout, which is a real and controllable fact about the
graph. To make deep evidence matter, raise `weight_bits_range`** — 8 bits per link
is where depth 4 stops being noise. Whether graphs that conductive are good
debates is a separate question, and unmeasured: a chain at 12 bits is nearly a
copy wire, so every node in it says almost the same thing.

### 7.3.4 The evidence pair: the weight is drawn first

**A knob whose stated range is not the range it produces is a defect.** This one
was, until 2026-10-26, and every graph generated before then carries it.

`p_if = p_if_not * 2**bits` has to stay a probability, so the two evidence knobs
are not independent: an anchor of 0.35 can carry at most `log2(0.99/0.35)` = 1.5
bits, and the floor of `evidence_baseline_range` sets the best case at
`log2(0.99/0.02)` = 5.63. The original code drew the anchor first and then capped
the weight to fit. Measured over 8000 draws from a two-structure spec:

      requested |bits|   clipped   mean bits lost
        0.50 - 0.85        0.0%         0.00
        1.24 - 1.59        0.8%         0.00
        1.92 - 2.28       34.8%         0.12
        2.62 - 2.95       63.8%         0.45
        3.31 - 3.65       78.2%         0.91
        3.65 - 4.00       86.5%         1.26

**The clipping is not uniform, and not even-handed.** It is monotone in the
strength requested: nothing in the bottom two deciles, 86.5% of the top one, which
means the generator was systematically flattening exactly the high-information
nodes that make a debate worth having. And it could only ever bite a **positive**
draw — a negative weight shrinks `p_if`, so it is always legal. Clip rate was
40.4% on supporting evidence and **0.0% on opposing evidence**. So:

- the realised weight distribution piled up at 1.5–2.0 bits (32.8% of supporting
  draws) with the top eighth stripped to 3.0%, where log-uniform wants an eighth;
- 30.3% of all evidence sat at `p_if` = 0.99 exactly, a ridge rather than a tail;
- `p_evidence_against` is documented as how **often** evidence opposes its parent,
  but it also controlled how **strongly**: support came out 16% weaker than
  opposition (1.89 against 2.25 mean bits) in every graph we had generated.

**The fix is an order swap: the weight is drawn first and the anchor second,** from
the part of `evidence_baseline_range` that can carry the weight already drawn.
Both knobs then mean what they say — the weight keeps its exact stated
distribution, the anchor stays inside its stated range — and the realised
histogram is flat to within 1.2 points across the range. The price is that the two
become **dependent**: mean `p_if_not` falls 0.189 → 0.054 across the weight
quartiles. That is not a distortion to apologise for. A low false-positive rate is
what makes a piece of evidence strong; the independent draw was the incoherent
version, and the clip was it failing loudly enough to measure.

The feasibility condition is now a **spec error** rather than a silent cap:
`evidence_weight_bits_range` may not top out at or above `log2(0.99 / lo)` for the
floor `lo` of `evidence_baseline_range`. It is a trade, not a wall at 5.63 bits —
`evidence_baseline_range = (0.001, 0.05)` carries 8 bits fine. The one place a
weight still gives way is `evidence_depth_tilt`, which can ask for more than any
anchor in range can carry; that clamp is at the validated ceiling and documented
in `_evidence_pair`.

**This changes every generated document.** The draw order moved, so the RNG stream
moved, and a given seed no longer produces the graph it produced last week. Nine
tests in `tests/test_generation_evidence.py` hold the new guarantees; three of them
fail against the old draw, the sharpest being that no evidence node may sit at
`p_if` = 0.99. There was no test file for generation's evidence at all before this,
which is how a knob got to lie for three weeks.

### 7.4 The ground-truth world, and why it is not in the document

*Q1 answered YES by Alex 2026-10-06 — there IS a sampled world. He then asked, on
2026-10-12, that it stop being written into the document. Both stand, and they are
not in tension: the world is generated and used, it is simply not stored.*

Generation samples a world by ancestral sampling — one joint assignment over every
non-evidence node — and **each observation is drawn from it**: `p_if` when the node
is true, `p_if_not` when it is false. That is what makes an observation a reading
*of* something rather than a free-floating number, and it is why an instrument is
wrong exactly as often as its two numbers say.

**The world is not written into the document.** It used to sit in each node's
`metadata`, where it survived only because the reveal game strips metadata when it
builds the revealed subgraph — one undocumented line in another repo standing
between the answer and the judge.

**What makes removing it safe is determinism, not disuse.** Nothing read it, which
is the answer to "is it needed", but the reason nothing is lost is that generation
is **pure and seeded**: the same seed reproduces the identical world, so it is one
`generate(seed=N)` away whenever anyone wants it. Read the removal as "recompute it
when you want it", not as a capability that has gone.

**Which is why the document now pins the generator.** A seed records nothing unless
the code is pinned too — `generate(seed=N)` yields a different world whenever this
module changes, and it changed four times in the five days to 2026-10-12. So
`graph.metadata` carries `generator_version`, a `generator_commit` when the package
runs from a checkout, and `generator_dirty` when `generation.py` is uncommitted, since
a sha alone would be a lie mid-edit. The **spec** is still the caller's and is not
stored, so full recovery needs the caller to have kept it.

**The leak class disappears, which is the strongest argument for the change and
nobody made it.** There is no longer anything to strip, so there is nothing to
leak: `check_reveal_legal` now asserts the world is absent from every emitted
document, turning what was a downstream mitigation into a construction guarantee.
`leaks_ground_truth()` is kept as the regression guard — it answers "did anyone put
it back", which would otherwise be silent, since a document carrying the world still
validates and still infers correctly.

Eval's canary test is unaffected: it writes its own `ground_truth_world` fixture to
prove the strip works, which is its own property and not a consumer of this field.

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
7. The directed graph is acyclic — and specifically **no cause-attachment is a
   descendant of any effect-attachment**, checked with `is_effect_of`, never with
   `<` (§4.2).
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
from probability_flow.generation import StructureSpec, GraphSpec, generate, generate_batch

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

**Q1 — FULLY ANSWERED. Yes there is a sampled world, and it is not stored.**
Alex, 2026-10-06: it is a constructed artifact that shifts with the causal graph,
and revealing an observation draws from it. Then 2026-10-12: *"I think we actually
don't want ground_truth at all."* So the generator samples a world and draws every
observation from it, and writes none of it into the document.

The storage question that sat open here is therefore **closed by removal** rather
than decided — neither per-node `metadata` nor a top-level block. What makes that
safe is determinism, not disuse, which is why the document pins the generator
(§7.4).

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

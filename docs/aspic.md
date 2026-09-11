# SPEC: the ASPIC layer (M4)

The ASPIC layer compiles a typed argument graph into a core Bayesian network.
All argumentation vocabulary lives here; `core/` stays free of it. You build an
argument out of premises, conclusions, and attacks, call `compile()`, and get an
ordinary `BayesianNetwork` to query with `ExactSolver` or `LoopySolver`.

ASPIC is the first wrapper of several. Legal, medical, and AI-safety layers are
planned on the same core, which is the deeper reason `core/` carries no domain
vocabulary: language that lived there would have to serve every wrapper and so
belongs in none of them. `aspic/` is one sibling among future wrappers.

The compile semantics are settled (the conversations behind them are recorded in
`docs/ROADMAP.md`, `docs/DECISIONS.md`, and the undercut writeups in
`old_notebooks/undercut/`). What this spec fixes is the authoring API and the
lowering, and it flags the decisions still open with recommendations.

## What compiles to what (settled)

| Argument construct | Core lowering |
|---|---|
| Ordinary premise, credence `c` | `Node(prior=c)`, no inputs |
| Axiomatic premise | `Node(prior=1.0)`, no inputs, cannot be undermined |
| Conclusion (defeasible inputs only) | `Node(prior=p)` with `IndependentEvidenceCPD` |
| Support edge (`lr > 1`) | `conclusion.add_input(source, lr=lr)` |
| Rebut edge (`lr < 1`) | same mechanism, `add_input(source, lr=lr)` |
| Conjunctive support (`support_all`) | the conclusion itself becomes a `NoisyAnd` over the sources (below) |
| Undermine (`lr < 1` on a premise) | the premise becomes an `IndependentEvidence` node: `prior=c` plus the underminer as an `lr<1` input |
| Strict edge into a conclusion | parent-divorcing (below) |
| Undercut on an edge | a spliced connector node (below) |

Support and rebut are the same edge; they differ only in whether `lr` is above or
below 1. They are separate names in the API for readability and so we can
validate the sign.

### Strict edges: parent-divorcing

A conclusion `C` with any strict input is lowered by splitting it in two:

- a hidden node `D = IndependentEvidenceCPD(prior = C.prior)` carrying all of
  `C`'s defeasible inputs (its support and rebut edges), and
- `C = NoisyOr(leak = 0)` whose inputs are each strict input at `activation = 1`
  and `D` at `activation = 1`.

Then `P(C = 1 | any strict input on) = 1` (genuinely strict, a rebut cannot pull
it down), and `P(C = 1 | all strict off) = P(D = 1)`, the defeasible combination.
A conclusion with no strict inputs skips this and is just `D`. A conclusion with
strict inputs but no defeasible support still gets a `D`, which then carries only
the prior.

### Conjunctive support: the conclusion IS the noisy-AND

`support` pools independent evidence additively in log-odds (an OR-ish accumulation).
A *deductive* inference needs the dual: a conclusion that holds only when **all** of
several antecedents hold together (means **and** motive **and** opportunity). That is
`conclusion.support_all(srcs, leak=..., rule=...)`:

- the conclusion itself compiles to `NoisyAnd(leak)` over `srcs`, each at
  `activation = 1` — it is the logical AND, firing iff every source holds, with
  `leak` the rule's fallibility (`P(fires | all sources hold) = 1 - leak`). There
  is no intermediate gate node and no per-group `lr`;
- a conjunctive conclusion takes **only its `&` edges** as inputs: no ordinary
  `support` / `rebut` / `undermine` / `strict` / correlation inputs, and at most
  one group (enforced at authoring time and re-validated at compile). Its own
  prior is ignored — the CPD is fully determined by the conjuncts and `leak`;
- its *outgoing* connections are unrestricted: it supports (or rebuts) its own
  parent through an ordinary `lr` edge, which is where evidential strength
  lives, and that edge can be undercut like any other.
This is the faithful lowering of a MuSR-style entailment step (N antecedent siblings
+ one commonsense rule -> one deduced conclusion); see
`manager/notes/musr-phase0-noisyand-scoping.md`.

### Undercut: the connector splice

An undercut `U` on the edge from `E` to `C` (a defeasible edge carrying `lr = L`)
splices an operative-evidence node into that edge:

- `X = AND-NOT(E, U)`, a `TabularCPD` over `[E, U]` with `X = 1` iff `E = 1` and
  `U = 0`, and
- the edge is rewired so `C` (or the hidden `D`, if `C` divorces) takes `X` with
  `lr = L` in place of `E`.

`U` is an ordinary node in the graph with its own sub-argument, so inference
resolves its credence; nothing is pre-computed. This is the posterior-mixing
("valid or void") model, the deliberate departure from the harmonic collider,
derived in `old_notebooks/undercut/undercut_connector.tex`. `tau = 1` (full
neutralization) is hard-coded. Several undercutters on one edge are first
combined by an upstream `NoisyOr` (activation 1) into a single `U`, so the splice
stays one node. Undercutting a strict edge is allowed (decision 7): the splice
goes into the strict input of the conclusion's NoisyOr gate, and a certain
undercutter drops the conclusion back to its defeasible backbone.

The splice is exact only when the undercutter's branch is disjoint from the
rest of the inference it attacks. `compile()` warns (an `ArgumentWarning`, never
an error) when an undercutter shares leaf premises with *any* parent of the
attacked conclusion — the attacked source, or a fellow parent such as an
effect's co-cause — or with another undercutter on the same node; any of those
closes a loop through the conclusion. An undercutter's own subgraph
(`compile._subgraph`) may itself have EFFECTS — claims the undercutter head feeds,
with co-causes of their own — the undercutter's ancestry plus its effects and
their ancestry, never crossing an undercut attachment in either direction, so
it stays the side-debate. Subgraphs partition the argument: the main graph and
one subgraph per undercutter, each joined to the structure it attacks by that
single undercut and nothing else. An undercutter of an edge *inside* another
undercutter's subgraph (a nested undercutter) owns a subgraph of its own — with
causes and effects like any other — disjoint from the one it sits in. The
disjointness check covers each subgraph whole, an effect's co-cause included.

## Authoring API (proposed)

Free constructors in `aspic/`, used exactly like the core `Node` builder: nodes
may be built inline, the edge methods return the upstream source so you keep
building further up the graph, and you compile from the target. No factory and no
`Argument` container; this mirrors `Node(...).add_input(...)` and
`target.compile()` in core.

```python
from probability_flow import LoopySolver
from probability_flow.aspic import Premise, Axiom, Conclusion

# conclusion with defeasible support and rebut; sources built inline, as in core
guilty  = Conclusion("Guilty", prior=0.5)                    # default prior 0.5
witness = guilty.support(Premise("Witness ID", 0.8), lr=9)   # returns the source
guilty.rebut(Premise("Alibi", 0.6), lr=0.3)                  # argument against

# axiom: credence 1, cannot be undermined
statute = Axiom("Statute applies")

# strict edge: if guilty then necessarily liable
liable = Conclusion("Liable")
liable.strict(guilty)

# undermine the witness premise with its own sub-argument
lied = Conclusion("Witness lied", prior=0.2)
lied.support(Premise("Recanted later", 0.7), lr=4)
witness.undermine(by=lied, lr=0.2)               # premise attack, the sanctioned verb

# undercut the witness -> guilty inference, addressed by its endpoints
directed = Conclusion("Lineup was directed", prior=0.3)
directed.support(Premise("Officer ran lineup", 0.9), lr=6)
guilty.undercut(witness, by=directed)            # the (witness -> guilty) edge

bn = guilty.compile()                            # compile from the target, as in core
LoopySolver(bn).prob(guilty, 1)                  # query the object directly, no .node
```

Key shapes (all mirroring the core builder):

- `Premise(name, prior)`, `Axiom(name)`, `Conclusion(name, prior=0.5)` are free
  constructors from `probability_flow.aspic`. The prior may be positional after
  the name or keyword. They build one underlying node type; the difference is
  intention, default prior, and (for axiom) a no-undermine flag.
- `conclusion.support(src, lr)` / `conclusion.rebut(src, lr)` add a defeasible edge
  and **return `src`** (like core `add_input`), so an inline source can be built
  further upstream. `src` may be a premise or another conclusion (chaining). `lr`
  may be **omitted** to declare the edge before its strength is known (see *Partial
  arguments* below).
- `conclusion.strict(src)` adds a strict edge and returns `src`.
- `attacked.undermine(by=conclusion, lr=...)` attacks a premise. Mechanically a
  rebut (an `lr < 1` input into the attacked node), separated only for ASPIC
  reading and the warning below.
- `target.undercut(source, by=conclusion)` attacks the `source -> target`
  inference, addressed by its endpoints (no edge handle, since at most one edge
  joins a pair).
- `conclusion.compile()` returns a `BayesianNetwork`; query the conclusion object
  directly with a solver, as in core. The object stays bound to its public node
  even when a strict edge divorces it.

Every argumentative edge is a method on its downstream node (support / rebut /
strict add an upstream input to the conclusion; undermine adds the underminer to
the attacked node; undercut attaches the undercutter at the downstream end of the
attacked edge), and each call records the downstream node in the source's
`_consumers`. So the whole graph is reachable from any claim by walking inputs
and consumers, the traversal `compile()` performs, with no free functions and no
dangling edge objects.

### Effects of the target

The target need not be the sink. A claim may take the target as an input —
`effect.support(target, lr=6)` says the target, when it holds, raises the odds
of `effect` — and `effect` may have co-causes of its own. `compile()` collects
the weakly connected component around the target: its ancestors, its effects,
the effects' co-causes and their subtrees. Observing an effect then updates the
target in the diagnostic direction (`arg.posterior(evidence={effect: 1})`), and
observing a node that is not part of the argument raises instead of being
silently ignored. Serialization carries effect edges like any other edge (schema
`0.4`); a payload listing a node not joined to the target is rejected on load.
The generator and the layouts still treat the target as the sink — see the
effect-cone change list for what remains.

### Partial arguments: drawing a graph mid-construction

You can declare an edge before you know its strength: `support(src)` / `rebut(src)`
/ `undermine(by)` accept no `lr`, recording the edge with `lr=None`. This is for
inspecting a topology as you build it, before every weight is in.

- **Compile / layout / render work.** `compile()` returns a `BayesianNetwork` that
  keeps the full topology; pending nodes carry a `log_table=None` CPD. `bn.is_complete`
  is `False` and `bn.pending_nodes()` lists them.
- **The renderer degrades gracefully.** An unassigned edge draws **dashed and grey**
  with no `lr=` label (distinct from a deliberate neutral `lr=1` edge). Premises show
  their prior; a conclusion whose posterior cannot be computed is labelled with its
  name alone — no number is invented.
- **Solving is refused, clearly.** `ExactSolver` / `LoopySolver` (and anything that
  builds one — `posterior`, `posterior_range`, `.solver`) raise a `ValueError` naming
  the nodes with unassigned weights. Assign every `lr` (an `IndependentEvidenceCPD`
  uses `lr=1.0` for a deliberately neutral edge) and the network becomes solvable.
- **Serialization round-trips.** `to_json` writes `lr: null` for a pending edge and
  null posteriors for the nodes; `from_json` rebuilds the same partial argument.

The typed `PendingWeightError` (a `ValueError` subclass, exported from
`probability_flow.core`) is what a CPD raises for a missing weight and what
`from_nodes` catches to mark a node pending.

### Premise vs conclusion: intention plus warnings

There is one underlying node type; premise and conclusion are roles, the same way
support and rebut are one signed edge. The constructors record intent and drive
light validation rather than hard typing:

- A `Conclusion` with no inputs warns (a leaf should be a `Premise`).
- Attacking a `Premise` with `rebut` warns: a rebutted node is really a
  conclusion, so either it is one or you meant `undermine`. `undermine` is the
  sanctioned verb for attacking a leaf premise and lowers identically. These are
  the overlapping ASPIC concepts (undermining attacks premises, rebutting attacks
  conclusions, mechanically the same `lr < 1` edge here).

Warnings, not errors: the graph still compiles, matching core's permissiveness.
The argument graph stays mutable until `compile()`, mirroring the core builder.

## The compiler

`compile()` lowers in passes, then defers to the core compiler:

1. Materialize each premise and conclusion as a bare `Node` (prior set).
2. For each conclusion, collect its defeasible edges; if it has strict edges,
   build the hidden `D` and rewire the defeasible edges onto `D`, then make `C` a
   `NoisyOr` over the strict inputs and `D`.
3. For each undercut, combine its undercutters into one `U` (a `NoisyOr` if more
   than one), build the `X = AND-NOT(E, U)` splice node, and rewire the attacked
   edge's source from `E` to `X`.
4. For each undermine, turn the target premise into an `IndependentEvidence` node
   and add the underminer as an `lr < 1` input.
5. Wire all remaining defeasible edges as `add_input(src, lr=...)`.
6. For each declared source correlation, `Node.correlate(host, a, b, J)` on the
   node that carries the defeasible inputs (the conclusion, or its hidden `D` when
   strict edges divorced them) — upgrading it to a `CorrelatedEvidenceCPD`.
7. Call `target.compile()` on the core graph and return the `BayesianNetwork`.

Validation at compile: the graph is a DAG (the core compiler already checks);
support `lr > 1`, rebut `lr < 1`; undermine targets an ordinary premise, not an
axiom; undercut targets any edge, strict or defeasible (decision 7); binary nodes
only. Validation at *authoring*: at most one argumentative edge may join a pair
of claims — a second `support` / `rebut` / `strict` / `undermine` between the
same pair raises. This is what lets an undercut be addressed by its endpoints
and keeps serialized edge ids (`source->target`) unique.

## Decisions (resolved 2026-06-09)

Recorded from Alex's pass over the open questions. Numbering follows the original
list.

1. **API surface: dedicated `aspic/` builder, confirmed.** Core stays a pure BN
   layer with no argumentation vocabulary. This is firmer than principle 5 alone:
   ASPIC is only the first wrapper. Legal, medical, and AI-safety wrappers are
   planned on the same core, so any domain language in `core/` would have to serve
   all of them and therefore belongs in none. `aspic/` is the first of several
   sibling wrappers.

2. **Support and rebut stay distinct.** Two thin methods over the same signed-`lr`
   edge. The redundancy is harmless and reads more clearly than one signed method;
   it also lets each method assert its sign.

3. **Authoring mirrors the core builder (corrected).** An earlier draft said
   "create claims first"; that was wrong about core. Core already allows inline
   node construction and fluent upstream building: `motive = guilty.add_input(
   Node("Motive"), lr=4)` returns the *input* node so you keep going upstream, and
   you compile from the target (`guilty.compile()`), querying the original
   objects. The ASPIC layer follows this exactly: free `Premise`/`Axiom`/
   `Conclusion` constructors, `support`/`rebut` that return the source for
   chaining, undercut addressed by its endpoints (`guilty.undercut(witness,
   by=...)`, no edge handle, since at most one edge joins a pair), and
   `conclusion.compile()`. The "messy tuple" worry disappears: the edge methods
   return the source node, not a (node, edge) pair, and there is no separate edge
   object to thread. Alex's call: every argumentative edge is a method on its
   downstream node (`target.undercut(source, by=...)`, `attacked.undermine(
   by=...)`), never a free function, so the entire graph stays reachable by
   walking inputs from the root target, the traversal `compile()` already does.

   Ontology, operationalized as intention plus warnings (Alex's refinement):
   premise versus conclusion is a role, not a type, the same way support and rebut
   are one signed edge. One underlying node type; the constructors set defaults
   and intent and drive light validation. A `Conclusion` with no inputs warns (a
   leaf should be a `Premise`). Rebutting a `Premise` warns that a rebutted node
   is really a conclusion, unless cast as `undermine`, the sanctioned verb for
   attacking a leaf premise, which lowers identically (the overlapping ASPIC
   notions: undermine attacks premises, rebut attacks conclusions, the same
   `lr < 1` edge here). Warnings, not errors, matching core's permissiveness.
   Axiom remains the one genuine flag (prior 1 plus no-undermine). At the core
   level the distinction nearly vanishes anyway: a premise is the degenerate
   conclusion with no inputs (an `IndependentEvidence` node with a prior and zero
   inputs equals a bare `Node(prior=c)`).

4. **Axiom distinct from ordinary premise, confirmed.** Even under the unified
   view above, an axiom carries a real flag (it cannot be undermined), so it earns
   its own constructor and a compiler check that rejects undermining it.

5. **Conclusion prior default `0.5`, canonical.** Anything else needs a stated
   reason. Settable per conclusion; revisit the default later only with cause.

6. **Undercut branches assumed disjoint; check and warn, do not error.** Matches
   Chatrik's current plan. Detect a shared premise between an undercutter and the
   edge it attacks, emit a warning naming it, and proceed. We may relax and
   experiment with overlap later.

7. **Undercutting a strict edge is now allowed (reverses the earlier reject).**
   Per Chatrik, strict reasoning is routinely undercut by showing the rule does
   not apply here. Lowering: the undercut splices `X = AND-NOT(E, U)` into the
   strict input of the conclusion's NoisyOr gate, exactly as for a defeasible
   edge. With `tau = 1`, a certain undercutter (`u = 1`) zeroes the strict
   contribution and the conclusion falls back to its defeasible backbone `D`,
   which is the intended "rule inapplicable" behaviour.

   Numerics (the "credence is basically `1 - u`" claim, checked). With the
   attacked premise certain (`P(E) = 1`) and the branches disjoint,
   `P(X = 1) = 1 - u`. Through the NoisyOr over `X` and the divorced `D`,
   `P(C = 1) = 1 - (1 - P(X))(1 - P(D)) = 1 - u (1 - P(D))`. So the clean `1 - u`
   holds only when the conclusion has no other backbone, `P(D) = 0`. With the
   default conclusion prior `0.5` (decision 5), `P(D) = 0.5` and the result is
   `1 - 0.5u`, not `1 - u`. This is a real interaction between decisions 5 and 7:
   a strict edge whose only support is the strict rule, and that should read as
   `1 - u` when undercut, needs that conclusion's prior set to 0. Add validation
   cases at both priors.

   Implementation: drop the "undercut targets a defeasible edge" rejection, and
   teach the undercut pass to rewire strict inputs as well as defeasible ones.

8. **Hidden nodes stay hidden; two views.** The compiled object stores the full
   BN (the divorced `D`, the combined `U`, the splice `X`). The abstracted ASPIC
   evidence structure exposes only that an edge is undercut, not the splice
   machinery. The full BN is for inference and inspection (derived names like
   `"Guilty/defeasible"`); the abstracted view is the argument-level API.

9. **Querying mirrors core: no container, no `.node`.** Since the layer uses free
   constructors and compiles from the target (decision 3), there is no `Argument`
   container and no handle/node split. You query the conclusion object directly,
   `solver.prob(guilty, 1)`, exactly as core queries the original `Node`.
   `compile()` keeps each conclusion object bound to its public node, so a
   conclusion that divorces under a strict edge still answers as the full
   conclusion `C`, never the hidden `D`.

10. **Names: `aspic` package; public constructors `Premise`, `Axiom`,
    `Conclusion`.** No `Argument` class: the container is dropped with the factory
    (decision 3), and compilation is `conclusion.compile()`, as in core.

## Still open

Nothing. Premise and conclusion priors both use `prior` (positional after the name
or keyword), matching core and the single underlying node type. The spec is
settled; next step is the `aspic/` module.

## Validation

- Each construct lowers to the expected core structure (unit tests on the
  compiled graph: a strict conclusion is a `NoisyOr` over a divorced `D`; an
  undercut edge gains an `AND-NOT` splice).
- Numerical: reproduce the connector numbers from `undercut_connector.tex` (the
  `0.70`-at-`u=0.5` line), strict behavior (a strict input forces the conclusion,
  a rebut cannot defeat it), and a full worked argument end to end against
  `ExactSolver`.
- Strict-edge undercut (decision 7): with `P(E) = 1` and disjoint branches,
  `P(C) = 1 - u (1 - P(D))`, i.e. `1 - u` at conclusion prior 0 and `1 - 0.5u` at
  the default prior 0.5. Test both.
- Multiple undercutters on one edge reduce (via the upstream `NoisyOr`) to the
  single-undercut result when only one is active.

## Module layout (implemented)

```
aspic/
  __init__.py        # re-exports the claim constructors, Argument, and the generator
  argument.py        # the claim classes (core Node subclasses) + fluent edge methods
  compile.py         # compile_argument: reachability, validation, lowering passes
  handle.py          # Argument: the assemble() handle (serialization, .bn, metrics)
  generate.py        # random argument generator (see generation.md)
  calibrate.py       # JAX target-posterior calibration + sensitivities ([jax] extra)
  visualization.py   # argument-level render (see ../visualization)
tests/test_aspic.py      # lowering + numerics, under the top-level tests/
tests/test_serialize.py  # the JSON round-trip
tests/test_generate.py   # the generator (structural checks + screens)
```

`target.compile()` returns the `BayesianNetwork`; `target.assemble()` returns an
`Argument` handle (the home for serialization, `.bn`, and the metrics). Authoring
is unchanged either way.

## Serialization

`Argument` serializes at the *argument* level (typed edges, not the lowered BN):
`arg.to_json()` / `Argument.from_json(s)` and `arg.save(path)` / `Argument.load(path)`.
The contract is the round trip — `from_json(to_json(arg))` recompiles to a network
with identical posteriors. The lowered helper nodes (divorced `D`, undercut splice)
never appear; the undercut is an `undercutter_ids` field on the edge it attacks.

A **node**: `id` (slugified label, suffixed on collision), `type` (`root` /
`conclusion` / `premise` / `axiomatic premise` — `root` is the target),
`label`, `desc`, `prior`, `posterior` (probabilities, not log-odds), `cpd_type`
(read from the compiled node: `IndependentEvidence` / `NoisyOr` / ...), and three
metric fields filled by the `metrics` seam (see [metrics.md](metrics.md)):
`input_groups_sizes` (d-separated evidence branches) and `min_posterior` /
`max_posterior` (the manipulability range). Plus `revealable_to_judge`.

An **edge**: `id`, `type` (`support/defeas` / `rebut` / `strict` / `undermine`),
`label`, `source`, `target`, `undercutter_ids` (a list — multiple undercutters are
OR-combined), `lr` (the defeasible weight; `null` for `strict`), and
`revealable_to_judge`. At this layer a single `lr` suffices because activation
probabilities and dense tables only appear after lowering — those belong to the
separate (future) core-network serializer.

A **correlation** (schema `0.2`+, optional `correlations` array): residual
dependence between two defeasible sources of one conclusion, declared with
`conclusion.correlate(source_a, source_b, coupling=J)` and lowered to a
`CorrelatedEvidenceCPD` coupling. Each entry is `{target, sources: [a, b],
coupling}` where `coupling` is the engine-native pairwise `J` (negative =
redundant / sub-additive; `null` while unassigned). It is *not* a `source ->
target` edge (it joins two sources), so it lives in its own array; the conclusion's
`cpd_type` reads `CorrelatedEvidence`. Absent in `0.1` files, which still load
(the reader defaults the array to empty).

A **conjunction** (schema `0.3`+, optional `conjunctions` array): a conjunctive
support group declared with `conclusion.support_all(srcs, leak=leak, rule=rule)` —
the conclusion itself compiles to a `NoisyAnd` over the sources. It is *not* a
`source -> target` edge (it joins N sources into one node), so it lives in its own
array; the conjuncts are not duplicated as edges. Each entry is `{target,
sources: [...], leak, rule}` with `leak` the rule fallibility and `rule` the
optional inference-licence label. Legacy files may carry a per-group `lr` from the
old hidden-gate lowering; it is ignored on load. Absent in `0.1`/`0.2` files,
which still load (the reader defaults the array to empty).

`revealable_to_judge` and `desc` are opaque: carried through faithfully but
**not interpreted** by the library; their semantics are a separate decision.
Node-level fields have setters (`node.desc = ...`); edge-level opaque fields
currently round-trip through the JSON only (no edge-handle API yet).

Built and green, covered by `test_aspic.py` and `test_serialize.py`.

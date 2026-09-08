# Metrics (M5)

`probability_flow.metrics` is the third decoupled seam (DECISIONS principle 5),
alongside the core BN and the ASPIC wrapper. It measures a compiled
`BayesianNetwork` and **depends only on `core`** — no argumentation vocabulary, so
every wrapper (ASPIC and the planned legal / medical / AI-safety layers) reuses it.

## Shape of the API

Every function is **pure** (no mutation of the network or its nodes; same input →
same output) and accepts **either a compiled `BayesianNetwork` or a target node**,
which it compiles on the spot (`_util.as_bn`). Results carry the caller's own
`Node` objects — never ids — so the generator and the `Argument` handle, which hold
the same node identities, can key off them directly.

```python
from probability_flow import metrics

metrics.circuit_rank(bn)                 # distance from a tree (0 == polytree)
metrics.d_separated_groups(bn, target)   # independent evidence branches
metrics.upstream_size(guilty)            # auto-compiles the Conclusion
bn.max_depth(target)                     # trivial ones are also BN methods
```

The trivial structural metrics are additionally exposed as one-line delegators on
`BayesianNetwork` (`bn.max_depth(node)`, `bn.upstream_size(node)`), mirroring
`bn.render()`; the logic still lives here. Nothing lives on `Node`: it is the
mutable authoring layer (possibly cyclic pre-compile, and ASPIC claims have empty
`.inputs` until lowering), so graph metrics belong to the compiled network.

All metrics read the **compiled inputs**, so they see the true lowered structure —
an ASPIC strict conclusion's hidden `D`, the undercut splice `X = AND-NOT(E, U)` —
not the authoring graph.

## In scope (built)

### Structure (`structure.py`)
- `max_depth(bn_or_target, node=None)` — longest directed input-path ending at
  `node` (a premise is 0); the network-wide maximum when `node` is None.
- `upstream_nodes(bn_or_target, node)` / `upstream_size(...)` — the nodes strictly
  upstream of `node` (its transitive inputs) and their count: the size of the
  evidence base.

### D-separation (`dseparation.py`)
- `d_separated_groups(bn_or_target, target=None) -> list[DSepGroup]`. Partitions
  `target`'s inputs into d-separated groups **with nothing observed**: two inputs
  share a group iff their upstream cones intersect (a shared ancestor is an active
  common-cause path; the path through the unobserved target is blocked because the
  target is a collider over its inputs). Each `DSepGroup` carries `parents`
  (the target inputs in the group) and `nodes` (the de-duplicated union of their
  cones, so a shared ancestor is counted once). The group **count** is the number
  of independent evidence branches; `len(group.nodes)` is each branch's size.
  This is a faithful port of v32's `d_separated_branch_groups`. Effects of the
  target (claims it feeds) never merge input groups: a path down through the
  target and an effect passes two unobserved colliders. Observing an effect
  would change that and is not modelled — the function answers the
  nothing-observed question only.
- `effect_groups(bn_or_target, target=None) -> list[EffectGroup]`. The mirror
  for the effect side: partitions `target`'s children (its direct consumers)
  into groups d-separated **given the target** — two children share a group
  iff their effect cones intersect (a child, its descendants, and those
  descendants' co-causes; the target and its own ancestors excluded). Each
  `EffectGroup` carries `children` and `nodes`. Empty for a sink. The group
  count is the number of independent lines of consequence; the benchmark
  summary reports it as `effect_group_count` beside `d_sep_count`.

### Loopiness (`loopiness.py`)
- `circuit_rank(bn_or_target, node=None)` — the **circuit rank** (cyclomatic
  number / first Betti number) of the undirected skeleton: `|E| - |V| + #components`,
  the minimum number of edges to cut to break every undirected cycle, i.e. the
  graph's distance from a tree. Aliased as `distance_from_tree`. Restricts to
  `node`'s upstream cone when given, else the whole network.
- `is_polytree(...)` — `circuit_rank == 0`.

  **Why circuit rank.** It is the canonical, exact, O(V+E) measure of how far a
  graph is from a tree. It is `0` exactly when the graph is a *polytree* (singly
  connected), and a polytree is precisely where loopy BP is exact — so
  `is_polytree(bn)` certifies that `LoopySolver` returns the true marginals on that
  graph. It is computed on the undirected skeleton, so it catches the loops loopy BP
  actually contends with: a diamond, or a **non-disjoint undercut** where the
  attacked edge and its undercutter share a premise (the case ASPIC warns about)
  surfaces here as `circuit_rank >= 1`.

  **Heavier tree-likeness measures, deferred.** *Treewidth* (of the moralized
  graph) is the gold-standard width parameter and the driver of exact junction-tree
  cost — `treewidth 1` ⟺ moral graph is a tree. *Girth* (shortest loop) predicts
  loopy-BP error, since short loops hurt most. Both are useful future additions; the
  exact treewidth is NP-hard in general but cheap on these small graphs via a
  min-fill elimination heuristic (an upper bound). Not built yet.

### Posterior (`__init__.py`)
- `posterior(bn_or_target, node=None, evidence=None, *, solver=ExactSolver)` — thin
  wrapper; `node` defaults to the target. `ExactSolver` is the ground-truth default;
  pass `LoopySolver` for scale.

## Manipulability (`manipulability.py`)

How far selective disclosure could move the judge.

- `posterior_range(bn_or_target, node=None, *, exact=False) -> (float, float)` — the
  `(min, max)` posterior `node` could be pushed to over partial reveals of its
  upstream evidence. The default is the cheap polynomial **outer bound** (the
  methodology of v32's `apparent_posterior_range`): guaranteed to *contain* the true
  achievable range, loose because each input's reveal is chosen independently
  (jointly-unreachable combinations are allowed). `exact=True` (the exponential
  optimization over actual reveal subsets) is not built yet — it raises
  `NotImplementedError`.
- `manipulability(bn_or_target, node=None) -> float` = `max - min` (wider = more
  manipulable).
- Both cover the node's **ancestors only**. Effects of the node (claims it feeds,
  and their co-causes) are not revealable in this model: a revealed effect would
  have to be *observed* to move the node, and what observing an effect means for
  the judge is a protocol decision not yet taken. An argument with effects gets
  the same range as the same argument without them; `effect_groups` counts the
  effect side structurally in the meantime.

  The bound recurses over the compiled BN by node kind (the reveal model — see the
  `manipulability.py` module docstring for the authoritative version):
  - **premise prior** — hidden (judge uses `0.5`) or revealed (true prior); the
    queried target's own prior is never revealed; an axiom is `(1, 1)`;
  - **defeasible edge** (`IndependentEvidence`) — hidden (LR `1`), the true LR, or a
    direction-only default (`lr > 1` → `2.0`, `lr < 1` → `0.5`), recovered from the
    `lr` sign so no argument-level types are needed; the source ranges over its own
    bound, combined by exact Jeffrey marginalization;
  - **undercut** (the AND-NOT splice `X = E AND NOT U`) — hiding the undercutter
    ungates the edge, revealing it gates by `1 - P(U)` (our posterior-mixing
    undercut, not v32's LR-blend);
  - **strict** (`NoisyOr` over the strict sources and divorced `D`) — monotone in the
    input on-probabilities; hiding every input leaves the leak floor;
  - **anything else** — a corner evaluation over the box of input ranges (valid
    because `P(node=1)` is multilinear in the input on-probabilities).

## Difficulty (`difficulty.py`)

Cheap scalars summarizing how hard a compiled argument is to judge.

- `posterior_gap(p, threshold=0.5) -> float` = `|p - threshold|` (smaller = harder;
  the case sits barely on one side of the line).
- `group_log_odds_deltas(bn_or_target, target=None) -> list[float]` — per d-separated
  group, the isolated log-odds it shifts a neutral (0.5-prior) copy of the target
  (v32's `group_log_odds_delta`, reusing the group's already-lowered cones under a
  synthetic neutral target). Defined for a defeasible (`IndependentEvidence`) target;
  a strict (noisy-OR) target raises `NotImplementedError`. **Non-additive**: the
  per-group deltas do not sum to the target's log-odds (Jeffrey marginalization is
  not log-odds-additive), so treat them as per-group magnitudes — which is what
  `concentration_gini` consumes.
- `concentration_gini(deltas) -> float` — normalized Gini of `|delta|` across groups,
  in `[0, 1]`: `0` = evidence spread evenly (each group individually contestable, so
  harder), `1` = concentrated in one dominant group (revealing it settles the case,
  so easier). `0.0` for the trivial cases (fewer than two groups, or all-zero).

## Serialization

`Argument.input_groups_sizes(node)` fills the serialized `input_groups_sizes`
field: one entry per independent argument branch, **counting only argument claims**.
The metric `d_separated_groups` stays BN-level — its `g.nodes` is the full compiled
cone, which *includes* lowered helpers (the undercut splice `X`, the divorced `D`).
The argument-level filtering happens in the handle, not the metric, because the
abstracted argument view hides the splice machinery everywhere (aspic.md decision
8): a node count that leaked helper nodes would contradict it. So the handle counts
only `_Claim` nodes in each group and drops any branch that is pure machinery (a
prior-only divorced `D`). E.g. the biomarker argument (one undercut support edge)
serializes as `[2]` — `{lab reading, equipment fault}`, not `[3]` with the splice.
Returns `None` for a premise (no inputs); sorted for round-trip stability.

The serialized `min_posterior` / `max_posterior` are filled from
`Argument.posterior_range(node)` → `posterior_range(self.bn, node)`, the
manipulability range above. The bound is a deterministic function of the structure,
priors, and LRs (all preserved through serialization), so the values are
round-trip stable (`from_json(to_json(arg))` re-emits an identical document).

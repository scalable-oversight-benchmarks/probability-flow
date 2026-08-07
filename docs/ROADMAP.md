# ROADMAP

Milestones and questions for `probability_flow`. Design: [SPEC.md](SPEC.md).
Settled decisions: [DECISIONS.md](DECISIONS.md).

## Milestones (each ends with passing tests)

- **M1 — Core + solver (build → compile → exact).**
  `Node` + `add_input` + `compile()`; `CPD` base; `IndependentEvidenceCPD` and
  `TabularCPD` (with `as_tabular`); `BayesianNetwork`; `ExactSolver`
  (brute-force, evidence-capable). Tests seeded on the homework numbers
  (chain 0.55 / 0.818; collider 0.643 / explaining-away 0.5; log-odds 0.822).
  CPD *messages* are deferred — M1 runs everything through the solver.
- **M2 — Loopy BP.** Message-passing engine via the CPD contract. Exact on
  polytrees; close to the solver on small loopy graphs.
- **M3 — Fast CPD messages. DONE.** O(k) `message_to_*` overrides, wired through
  the engine and validated against the dense `as_tabular` reference and the exact
  solver. The prerequisite refactor landed: `compile()` / `CompiledCPD` preserve a
  message-capable handle (`CompiledCPD.cpd`) and `LoopySolver` holds it directly
  ([engine.py](../probability_flow/core/bp/engine.py)), so structured CPDs answer
  in O(k) and an arbitrary `TabularCPD` falls back to the dense default. Gate
  messages (`NoisyOr` / `NoisyAnd`) are exact (factorize over inputs); the default
  `IndependentEvidence` is a sigmoid of a sum that does not factorize, so its
  message is **exact below a fan-in threshold (`MSG_EXACT_MAX = 12`) and a
  capped-bucket convolution above it (`MSG_BUCKETS = 256`)**. Accuracy bar: a node
  marginal within `1e-3` of the exact solver (validated, including the
  dominant-weight worst case), and the error does **not** compound with depth
  (~1.6e-3 across two stacked layers even at 4 buckets). See
  [fast_messages.md](fast_messages.md) and `tests/test_bp.py`. `DeterministicCPD`
  is **deferred, not built**: it was listed here for strict rules / axioms, but the
  ASPIC layer routes around it (strict → parent-divorcing noisy-OR, axiom → prior
  1.0), so nothing consumes it yet. Build it only when a use appears.
- **M4 — ASPIC layer. DONE.** `aspic/` compiles a typed argument graph into a
  core BN: log-odds support / rebut / undermine, parent-divorcing noisy-OR strict,
  and the undercut connector splice (`X = E AND NOT U`, tau 1). Free
  `Premise` / `Axiom` / `Conclusion` constructors mirroring the core builder;
  every argumentative edge is a method on its downstream node; compile from the
  target. Tests in `tests/test_aspic.py` reproduce the undercut-note line
  (0.9 - 0.4u, exact 0.70 at u=0.5) and the strict / strict-undercut numbers. See
  [aspic.md](aspic.md) for the settled spec.
- **Serialization. Structural pass DONE.** `target.assemble()` returns an
  `Argument` handle with `to_json` / `from_json` / `save` / `load`, at the
  argument level (typed edges, undercut as `undercutter_ids` on the attacked
  edge); the round trip recompiles to identical posteriors
  (`tests/test_serialize.py`). The metric node-fields (`min_posterior`,
  `max_posterior` from the manipulability range, `input_groups_sizes` from
  d-separation) are filled by the metrics seam (M5); `revealable_to_judge` /
  `desc` are opaque pass-through. The handle picks its solver by topology:
  loopy BP on a polytree (exact there, linear), brute-force enumeration only on
  loopy graphs. The separate **core-network serializer** (general BNs, with
  typed edge params for activations / dense tables) is still to do. See
  [aspic.md](aspic.md#serialization).
- **M5 — Metrics. DONE.** The `metrics/` seam (core-only, pure, accepts a
  `BayesianNetwork` or a target node) ships d-separation grouping
  (`d_separated_groups` → `DSepGroup{parents, nodes}`, the v32
  `d_separated_branch_groups` semantics), structure (`max_depth`, `upstream_size`,
  also as `BayesianNetwork` delegators), loopiness (`circuit_rank` /
  `distance_from_tree` / `is_polytree` — circuit rank of the undirected skeleton,
  `0` ⟺ polytree ⟺ loopy-BP exact), and a `posterior` wrapper. The difficulty
  scalars (`posterior_gap`, `group_log_odds_deltas`, `concentration_gini`) and the
  manipulability range (`posterior_range` — cheap polynomial outer bound, the v32
  `apparent_posterior_range` methodology; `exact=True` over reveal subsets still to
  build — and `manipulability`) complete it. Serialization now fills all three
  metric fields (`input_groups_sizes`, `min_posterior`, `max_posterior`). See
  [metrics.md](metrics.md), `tests/test_metrics.py`, `tests/test_manipulability.py`.
  Heavier tree-likeness measures (treewidth, girth) and the exact prunings
  optimization remain deferred.
- **M6 — Generator. v1 DONE** (`aspic/generate.py`, see
  [generation.md](generation.md)). Typed branch-level builder
  (`ArgumentGenerator`, one d-separated group per branch) plus the screening
  `generate()` loop. Structural dials: `n_support` / `n_attack` (exact d-sep
  count in no-share mode), per-branch `depths`, in-branch fan-in, internal
  attacks, sub-argument undercutters/underminers (always disjoint), strict
  chains, `n_claims_range`, and all prior / LR ranges as parameters (attack LRs
  default to the reciprocal of the support range, so polarities are symmetric in
  log-odds). `share_prob` adds within-branch (correlated evidence, same group
  count) and cross-branch (group-collapsing, count then measured and screened)
  sharing — both leave the polytree regime, see Known issues. Difficulty
  targets: posterior side, **`target_posterior` ± `posterior_tol`** (hit by
  bisecting the root prior — monotone, exact on polytrees), `min_depth`,
  `min_manipulability`, `d_sep_groups`. `aspic/calibrate.py` (optional `[jax]`
  extra) re-expresses the polytree root posterior as a differentiable forward
  pass: `sensitivities(arg)` gives d p_root / d parameter for every prior and
  LR, `calibrate_posterior(arg, target)` does projected gradient descent over
  the root's prior and edge LRs with write-back. Remaining: full-graph
  calibration write-back across the splice/D lowering, and scaling `share_prob`
  safely (gated on the topology zoo below).

**Loopy BP robustness (first pass done; see [topology_zoo.md](topology_zoo.md)).**
The topology zoo — sweep the generator's topology knobs, compare `LoopySolver`
against the exact oracle on every node marginal, bucket by `circuit_rank` — is
built ([tools/topology_zoo.py](../tools/topology_zoo.py)) and pinned by
[tests/test_topology_zoo.py](../tests/test_topology_zoo.py). Findings on the graphs
the generator produces: loopy BP is **exact on polytrees** (≈ 1e-15), and on loops
it **always converges** (≤ 11 sweeps, zero non-convergence even under a wide-LR /
dense-sharing stress) and stays within **~4%** of exact on every node. `damping`
does not change the fixed point (the loopy over-counting bias is inherent), so it is
unneeded here. Non-convergence is now surfaced rather than silent: `metrics.posterior`
warns when an iterative solver is passed and does not settle. Zero-probability
evidence raises in both solvers. **Still open:** error at *larger* loop scale (long /
many loops, grids) than the `2**n` oracle can reach, and message-scheduling /
damping-schedule mitigations if such graphs ever bind. This first pass discharges
the gate on scaling `share_prob` for the small-to-moderate loops the generator emits.

**Done (this strand):** `NoisyOrCPD` and `NoisyAndCPD` implemented as structured
CPDs (see [noisy_and.md](noisy_and.md) for the noisy-AND definition) — `as_tabular()`
forms (the exact solver uses them; wet-sidewalk / explaining-away is in the
notebook + tests); exact O(k) messages land with M3. Authoring:
`node.noisy_or()/noisy_and()` + `add_input(..., activation=...)`. A diamond test
asserts the exact solver matches a hand-derived marginal, documenting that the
diamond "double counting" is a CPD-modeling property, not a solver bug.

M1–M3 are a standalone from-scratch BN library with zero ASPIC; everything
domain-specific is M4+.

## Closed questions

- **Cardinality** — binary first; general-discrete interface; categorical later.
- **Approximation policy** — loopy BP in production; exact solvers exist only to
  validate it, never to run in practice.
- **Storage** — log-space, `(*inputs, self)`, `logsumexp(last) = 0`.
- **Identity / terminology** — object identity; `Node` / `inputs` / `premise` /
  `target`. An edge `Y -> X` means *X is conditioned on Y* (X depends on Y), so a
  node's inputs are whatever its probability depends on: causes in a causal model
  (cause -> effect, e.g. the sidewalk), evidence in an argument graph
  (evidence -> conclusion, against causation).
- **Default CPD** — `IndependentEvidenceCPD`, auto-created from `add_input` LRs.
- **Build → compile** — mutable `Node` graph compiles to an immutable vectorized
  `BayesianNetwork`.
- **`as_tabular` scope** — reference / validation only; never on the production
  path. This is what bounds the combinatorial cost.
- **Package name** — `probability_flow`.
- **Fast `IndependentEvidence` message (M3)** — settled: a hybrid, exact dense
  below `MSG_EXACT_MAX = 12` inputs and a capped-bucket convolution
  (`MSG_BUCKETS = 256`) above, chosen over the Gaussian/CLT moment-match because
  the Gaussian fails systematically at small `k` or under a dominant weight (both
  common for argument nodes). Accuracy bar: within `1e-3` of the exact solver per
  node marginal; validated non-compounding across layers. See
  [fast_messages.md](fast_messages.md).
- **Per-group delta non-additivity** — intrinsic sigmoid nonlinearity, *not* a
  loopy-BP artifact; present under exact inference on a tree. (Metric design
  deferred to M5; if summation is wanted, use Shapley / leave-one-out.)
- **Edge parameters** — `add_input(other, **edge_kwargs)` forwards per-edge
  kwargs to the node's CPD builder's `add_term`: `lr` for `IndependentEvidence`,
  `activation` for the noisy gates. Kwargs broadcast (scalar) or align (list).
  Incremental-builder CPDs expose `add_term`; fully-specified CPDs (`TabularCPD`)
  reject `add_input`.
- **`set_cpd` behavior** — fully replaces the node's CPD; if it discards `lr`s
  that were added via `add_input`, it warns. (Revisit if a need appears.)
- **Does the production solver condition on observations?** YES. Evidence is a
  first-class production feature for the current use case. Because the goal is
  a general, flexible package, the forward-only (no-evidence) mode is still
  developed and tested as a supported general path, not assumed away.
- **Node ids** — every node gets a process-unique integer id at creation (a
  monotonic counter). Two current uses: a deterministic tiebreak for the
  topological sort at compile (reproducible compile order within a run) and
  disambiguating same-named nodes in `repr`. In-memory identity stays the
  object itself. The id is **not** stable across processes, so it is not a
  serialization key — durable save/load will need explicit named/UUID handles,
  deferred until serialization actually lands.

## Known issues

Small, known-but-unfixed defects live here (bigger design questions go under
Open questions; fixed items are deleted, not archived).

- **`group_log_odds_deltas` purity caveat.** It wires a synthetic neutral target
  to the *live* parent `Node` objects and compiles that, rather than reading the
  passed-in `BayesianNetwork` snapshot. If the argument is re-compiled between
  building the `bn` and calling the metric (lowering regenerates the hidden
  helper nodes), the parents' current CPDs can diverge from the snapshot and the
  deltas are computed against the newer structure. Harmless in the normal
  compile-then-measure flow; fix is to evaluate the group cones from the `bn`
  snapshot itself.
- ~~**Loopy-graph serialization / queries are exponential.**~~ **Fixed** by the
  tiered solver policy (`metrics/solver_policy.py`). `ExactSolver` was reached on
  *every* non-polytree, so `Argument.posterior` / `to_dict` — and, far worse,
  `generate()`'s calibration, which bisects up to 60× per candidate inside a
  200-attempt rejection loop — went `2**n`. At 21 nodes one solve is 11 s, so
  loopy generation was effectively unbounded (measured: ~76 s per candidate,
  hours per graph). Now exact only where exactness is cheap (polytrees, and loops
  ≤ `EXACT_MAX_NODES` = 16), loopy BP past that with `is_exact=False`, and
  generation screens cheaply then confirms the accepted candidate. 150 seeds of
  dense-sharing generation now take ~17 s. A junction-tree solver remains the
  route to *exact* answers on large loopy graphs, if we ever want them.
- **`posterior_range` is exponential in per-node fan-in.** The outer bound
  enumerates reveal configurations per node (`2^k` combinations in the
  IndependentEvidence case, `4^k` corners in the generic case). Harmless at
  argument-scale fan-ins; worth a cap or a warning if the generator's
  `max_fanin` is ever pushed high.

## Open questions

### Deferred (revisit at the relevant milestone)
- **Undercut strength (γ/τ generalization).** The connector model is built
  (M4: the `X = AND-NOT(E, U)` splice; the collider remains the exact reference
  in the undercut notes) with `tau = 1` (full neutralization) hard-coded.
  Partial undercutting (`tau < 1`) is undefined; design it when a case needs it.
- **Manipulability fidelity (M5 follow-on)** — tighten the cheap outer bound
  (`posterior_range(..., exact=True)` over actual reveal subsets is still
  unbuilt); are the type-default reveal LRs (2.0 / 0.5) right.
- **Hardness axes (benchmark)** — manipulability is one of several
  (also d-separation count, root posterior gap, depth / node count,
  concentration). Which the benchmark features as its primary dials drives the
  default `DifficultyTargets` and what the calibration pass optimizes.

### Still undecided
- **Exact inference at scale (the ICI decomposition).** Optionally rewrite a
  k-input structured node as a chain of k tiny helper nodes, so the 2^k table
  never forms and even exact inference stays linear in k. Adopt later, or just
  rely on the approximate messages?
- **Correlated-evidence CPD (future).** `IndependentEvidenceCPD` over inputs that
  share a common cause over-counts the shared evidence (naive-Bayes
  overconfidence; exact, but a modeling artifact). Explore a CPD that accounts
  for correlation between inputs — a correlation parameter, or inferred — so
  dependent evidence combines correctly. (Alex has prior work here.)
- **Graded / soft AND combiner (future).** Our `NoisyAndCPD` is the strict native
  conjunction: any absent condition forces the effect to 0. The graded
  alternative is the De Morgan dual of noisy-OR (form B in `noisy_and.md`):
  `P(Y=1) = (1 - leak) * product over absent j of (1 - c_j)`, so a missing
  condition damps the effect instead of zeroing it (the all-absent floor acts as
  a leak in the other direction). This is a separate, identifiable, one-parameter
  combiner; add it if a soft conjunction is wanted. Note the fully general
  two-parameter native AND (a per-link success `c_i` AND a substitute `s_i` for a
  missing condition, i.e. leaking both ways at once) is non-identifiable (Diez
  and Druzdzel), so it stays off the table.

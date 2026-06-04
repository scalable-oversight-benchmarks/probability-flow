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
- **M3 — Fast CPD messages.** O(k) `message_to_*` for `IndependentEvidence`
  (approx, validated vs `as_tabular`) and `NoisyOr` / `NoisyAnd` / `Deterministic`
  (exact).
- **M4 — ASPIC layer.** Compile a typed argument graph into a core BN: log-odds
  support, noisy-OR strict, undercut. Reproduces the undercut-note numbers.
- **M5 — Metrics.** d-sep grouping, difficulty (gap, Gini, deltas),
  manipulability, on the general BN.
- **M6 — Generator.** Random argument-graph generator with difficulty controls.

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
- **Node ids** — every node gets a process-unique integer id at creation (a
  monotonic counter). Two current uses: a deterministic tiebreak for the
  topological sort at compile (reproducible compile order within a run) and
  disambiguating same-named nodes in `repr`. In-memory identity stays the
  object itself. The id is **not** stable across processes, so it is not a
  serialization key — durable save/load will need explicit named/UUID handles,
  deferred until serialization actually lands.

## Open questions

### Deferred (revisit at the relevant milestone)
- **Undercut model (M4)** — connector (gate node, no observation,
  arithmetic-in-probability) vs collider (conditioning, harmonic-mean). Leaning
  connector for the no-observation setting; collider kept as the exact reference.
  Define its CPD and the γ/τ strength generalization.
- **Metrics scope (M5)** — which v32 metrics to port; tighten the manipulability
  outer bound; are the type-default reveal LRs (2.0 / 0.5) right.
- **Hardness axes (M5)** — manipulability is one of several (also d-separation,
  root posterior, depth / node count). Which to feature.
- **Generator (M6)** — redesign now that ASPIC is a compile step; want
  higher-level controls ("add a d-separated group"), not node-at-a-time only.

### Still undecided
- **Fast `IndependentEvidence` message (M3).** The exact message would sum over
  all 2^k input combinations; we want an O(k) approximation instead. Two
  candidate methods: approximate the node's total incoming evidence as a bell
  curve (Gaussian, via the Central Limit Theorem), or fold inputs in one at a
  time while keeping a capped number of buckets. Choose the method and how
  closely it must match the exact solver.
- **Does the production solver ever condition on observations?** The exact solver
  supports evidence (so tests can exercise colliders / explaining-away), but the
  production loopy-BP solver may never need it if undercuts are modeled as
  connectors (which require no observation). Confirm we can keep production
  forward-only.
- **Exact inference at scale (the ICI decomposition).** Optionally rewrite a
  k-input structured node as a chain of k tiny helper nodes, so the 2^k table
  never forms and even exact inference stays linear in k. Adopt later, or just
  rely on the approximate messages?
- **Correlated-evidence CPD (future).** `IndependentEvidenceCPD` over inputs that
  share a common cause over-counts the shared evidence (naive-Bayes
  overconfidence; exact, but a modeling artifact). Explore a CPD that accounts
  for correlation between inputs — a correlation parameter, or inferred — so
  dependent evidence combines correctly. (Alex has prior work here.)

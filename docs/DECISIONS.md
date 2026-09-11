# DECISIONS

Settled design decisions for `probability_flow` and the principles behind them.
The design itself is in [SPEC.md](SPEC.md); milestones and unresolved questions
are in [ROADMAP.md](ROADMAP.md).

## Principles (load-bearing)

1. **Build, then compile.** A mutable `Node` graph is the authoring layer; a
   `.compile()` step freezes it into an immutable, topologically-indexed,
   numpy-backed network that inference runs on. Construction is ergonomic;
   inference is vectorized. Validation happens once, at compile.

2. **Messages are the production interface; `as_tabular()` is reference-only.**
   The inference engine talks to CPDs through `message_to_*` methods, which
   structured CPDs implement *without* materializing a table. `as_tabular()`
   (the dense 2^k table) is used only by the exact solver and unit tests, on
   small graphs. Nothing on the production path depends on it. This is the rule
   that prevents combinatorial blow-up.

3. **Inference orientation (arrows against causation).** Arrows point in the
   direction of inference/support: premise → conclusion → target. A node's CPD
   is `P(node | its inputs)`. This is the argument orientation, not the causal
   one; the two differ by Bayes' rule.

4. **Log-space, vectorized numpy.** Distributions and messages are stored as
   log-probabilities; combine by adding, marginalize by `logsumexp`. Everything
   is written for numpy vectorization.

5. **Three decoupled seams.** Core BN (no argumentation), ASPIC layer (compiles
   argument graphs into BNs), metrics + viz. Domain assumptions live only in the
   ASPIC layer.

## Vocabulary

We avoid ambiguous tree/PGM words. Fixed terms:

| Use | Not | Meaning |
|---|---|---|
| **Node** | variable, vertex | a random variable in the graph |
| **inputs** | parents | the nodes a node is conditioned on (arrows into it) |
| **outputs** | children, successors | nodes a node points to |
| **premise** | leaf, root | a node with no inputs (a source; its CPD is a prior) |
| **conclusion** | — | a node with inputs |
| **target** | root | the node the argument is about; usually the sink, but it may feed effects |
| **upstream / downstream** | — | relative position along inference flow |

CPD classes: `IndependentEvidenceCPD` (default), `TabularCPD`, `NoisyOrCPD`,
`NoisyAndCPD` (`DeterministicCPD` is deferred, not built — see below). Compiled
network: `BayesianNetwork`, built via `target.compile()`. Solvers: `ExactSolver`
(reference), `LoopySolver` (production).

**combiner** = the combination *rule* (sum-of-log-LR, noisy-OR product, …); the
*object* implementing it is the **CPD**. `node.noisy_or()` sets the node's CPD to
a noisy-OR — there is no `Node.combiner` attribute.

## Decisions

### Authoring
- `Node(name, prior=0.5, cardinality=2)`. Identity is object identity (a node is
  itself; `name` is a non-unique display label).
- `node.add_input(other_or_list, **edge_kwargs)` returns the added node(s) for
  inline chaining and forwards the per-edge kwargs to the node's CPD builder's
  `add_term`. Edge args are scalar (broadcast) or list (aligned), and
  CPD-specific: `lr` for `IndependentEvidenceCPD`, `activation` for the noisy
  gates. Parameters default to unset; `compile()` raises if any term is unset.
- A node's CPD type is declared with a chainable method — `node.noisy_or(leak=)`
  / `node.noisy_and(leak=)` (thin one-line wrappers over `set_cpd`); the default
  is `IndependentEvidenceCPD`. `set_cpd(...)` attaches a fully-specified CPD
  (e.g. `TabularCPD`); `add_input` is rejected on CPDs that aren't incremental
  builders (no `add_term`).
- `prior` lives on the node (default `0.5`): the log-odds bias when all inputs
  are off. A premise is a node whose CPD is just that prior.

### Network / compile
- `bn = target.compile()` walks inputs transitively from the target, validates
  (acyclic, shapes, one CPD per node), assigns topological indices, materializes
  CPDs, and returns an immutable network. `BayesianNetwork.from_nodes([...])`
  handles multi-target / disconnected graphs.
- The `Node` graph stays mutable; recompile after edits.

### CPDs
- `IndependentEvidenceCPD` — the canonical "uncorrelated sources of evidence"
  model: `logit P(node=1 | inputs) = logit(prior) + Σ_{active i} log(LRᵢ)`.
  Adding weights of evidence is Bayes for independent likelihood ratios. Default.
- `CorrelatedEvidenceCPD` — its pairwise generalization: the same score plus
  couplings `+ Σ_{(i,j)} Jᵢⱼ sᵢsⱼ` (the full pairwise Ising energy on the input
  sites). A negative `Jᵢⱼ` discounts a redundant pair (sub-additive when both
  fire); positive is synergistic. The coupling lives *inside the one CPD factor*,
  so it adds no graph edge and no BP loop, and the sigmoid keeps the table valid
  for any real `J` (no coherence constraint). With no couplings it is its parent
  exactly. Messages are exact-dense below the fan-in threshold and a *cluster
  fold* above it — coupled inputs are partitioned into connected components, each
  enumerated exactly (`2^|C|`) and folded as an independent block, so the
  no-coupling case reduces to the parent's `_score_dist` and sparse couplings stay
  `O(k)`. Set with `node.correlate(a, b, coupling=J)`; at the ASPIC layer,
  `conclusion.correlate(source_a, source_b, coupling=J)`.
- `TabularCPD` — arbitrary dense table; inherently 2^k for k binary inputs. The
  fallback and the reference behind `as_tabular()`.
- `NoisyOrCPD` — `P(node=1|x) = 1 - (1-leak)·∏_{present}(1-activationᵢ)`; the
  effect fires if any present cause fires. `NoisyAndCPD` — native conjunction
  (all conditions required; per-condition `activation`; `leak` is an inhibitor;
  see [noisy_and.md](noisy_and.md)). Both are incremental builders (an `add_term`
  fed by `add_input`); `as_tabular()` and exact O(k) messages are both implemented
  (M3).
- `DeterministicCPD` — deferred, not built. Was intended for axioms / strict
  rules, but the ASPIC layer realizes those without it (strict → parent-divorcing
  noisy-OR, axiom → prior 1.0), so nothing consumes it. Add it only if a use
  appears.
- `IndependentEvidence`, `NoisyOr`, `NoisyAnd` are members of the
  **independent-influence** family; they differ only in the combiner (the rule).
- Every CPD exposes `message_to_output`, `message_to_input`, `as_tabular()`.

### Storage & numerics
- Tables and messages are log-probabilities, shape `(*input_cards, self_card)`,
  normalized so `logsumexp(last axis) = 0`. Binary log-odds is recoverable as
  `log_table[...,1] - log_table[...,0]`.
- Combine factors by adding log-arrays; marginalize by `logsumexp`. Convert to
  probability only at the boundary, transiently inside `logsumexp`.
- Constructors accept probabilities (ergonomic) and store log internally.

### Inference
- **Exact solver**: brute-force joint enumeration for now (obviously correct,
  small graphs). Supports `evidence`. Validation / ground-truth only.
- **Production engine**: loopy belief propagation (`LoopySolver`, built — M2,
  with O(k) structured messages from M3), via the CPD message methods. Exact
  solvers exist only to validate it, never to run in practice. On a polytree
  loopy BP is exact, so polytree-certified graphs may use it as ground truth.
- Evidence is a first-class production feature (resolved — see ROADMAP closed
  questions): both solvers condition on observations. The forward-only
  (no-evidence) mode remains a supported, tested general path.
- Zero-probability (contradictory) evidence raises
  `ValueError("evidence has zero probability")` in both solvers.

### Tooling
- Python 3.11+, numpy (maximally vectorized), pytest, ruff. Tests are seeded on
  the homework numbers (see `docs/homework_bn_fundamentals.md`).

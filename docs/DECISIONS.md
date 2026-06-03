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
   (the dense 2^k table) is used only by the exact oracle and unit tests, on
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
| **successors** | children | nodes a node points to |
| **premise** | leaf, root | a node with no inputs (a source; its CPD is a prior) |
| **conclusion** | — | a node with inputs |
| **target** | root | the final downstream node (sink) |
| **upstream / downstream** | — | relative position along inference flow |

CPD classes: `IndependentEvidenceCPD` (default), `TabularCPD`, `NoisyOrCPD`,
`DeterministicCPD`. Compiled network: `BayesianNetwork`, built via
`target.compile()`. Exact solver: `ExactOracle`.

## Decisions

### Authoring
- `Node(name, prior=0.5, cardinality=2)`. Identity is object identity (a node is
  itself; `name` is a non-unique display label).
- `node.add_input(other_or_list, lr=..., **edge_kwargs)` returns the added
  node(s) for inline chaining. Edge args are scalar (broadcast) or list (aligned).
  Edge args are CPD-specific; `lr` is what `IndependentEvidenceCPD` consumes.
- The default CPD is `IndependentEvidenceCPD`, created automatically as inputs
  are added. `node.set_cpd(...)` overrides with an explicit CPD.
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
- `TabularCPD` — arbitrary dense table; inherently 2^k for k binary inputs. The
  fallback and the reference behind `as_tabular()`.
- `NoisyOrCPD`, `DeterministicCPD` — other structured CPDs (later milestones).
- `IndependentEvidence`, `NoisyOr`, … are members of the **independent-influence**
  family; they differ only in the combiner.
- Every CPD exposes `message_to_child`, `message_to_parent`, `as_tabular()`.

### Storage & numerics
- Tables and messages are log-probabilities, shape `(*input_cards, self_card)`,
  normalized so `logsumexp(last axis) = 0`. Binary log-odds is recoverable as
  `log_table[...,1] - log_table[...,0]`.
- Combine factors by adding log-arrays; marginalize by `logsumexp`. Convert to
  probability only at the boundary, transiently inside `logsumexp`.
- Constructors accept probabilities (ergonomic) and store log internally.

### Inference
- **Exact oracle**: brute-force joint enumeration for now (obviously correct,
  small graphs). Supports `evidence`. Validation / ground-truth only.
- **Production engine**: loopy belief propagation (later), via CPD message
  methods. Exact solvers exist only to validate it, never to run in practice.
- Production inference is forward / no-evidence; the oracle supports evidence so
  tests can exercise colliders and explaining-away.

### Tooling
- Python 3.11+, numpy (maximally vectorized), pytest, ruff. Tests are seeded on
  the homework numbers (see `docs/homework_bn_fundamentals.md`).

# SPEC: probability_flow

A from-scratch, modular discrete Bayesian-network library, with ASPIC
argumentation semantics as a compilation layer on top. Settled choices and
rationale are in [DECISIONS.md](DECISIONS.md); milestones and open questions in
[ROADMAP.md](ROADMAP.md).

## Architecture (three seams)

1. **`core/`** — the general BN library: nodes, CPDs, compile, inference. Knows
   nothing about arguments.
2. **`aspic/`** — compiles a typed argument graph into a core BN (log-odds
   support, noisy-OR strict, undercut). All domain assumptions live here.
3. **`metrics/`, `viz/`** — operate on the core BN; validated against the exact
   solver.

## Authoring: the Node builder

Build a graph by wiring `Node`s with `add_input`, then `compile()`:

```python
guilty = Node('Guilty')                                  # target; prior 0.5
lineup = guilty.add_input(Node('Pointed out in lineup'), lr=9)
motive = guilty.add_input(Node('Motive'), lr=4)
motive.add_input(Node('Owed money', prior=0.7), lr=3)    # keep building upstream

bn = guilty.compile()                # immutable, indexed, vectorized
ExactSolver(bn).marginal(guilty)
```

- `add_input` returns the added node(s), so you build upstream without extra
  lines. It accepts a single node or a list, and forwards per-edge kwargs to the
  node's CPD builder (scalar broadcast, or list aligned per input).
- The default CPD is `IndependentEvidenceCPD`, fed `add_input(..., lr=L)`.
  Declare a different combiner with a chainable method and feed it its own
  per-edge parameter:

  ```python
  wet = Node('Wet ground').noisy_or(leak=0.05)   # cause -> effect
  wet.add_input(rain, activation=0.9)
  wet.add_input(sprinkler, activation=0.9)
  ```

  `node.noisy_and(leak=)` likewise; both are one-line wrappers over `set_cpd`,
  which also attaches fully-specified CPDs like `TabularCPD`.
- `prior` is the node's log-odds bias (default 0.5) for `IndependentEvidence`;
  it is ignored by `TabularCPD` and the noisy gates. A premise (no inputs) is a
  node whose CPD is just that prior.

## The CPD contract

A node's conditional distribution is a polymorphic object. The engine never
inspects its type; it asks for messages.

```python
class CPD:
    node:   Node                  # the node this CPD is for
    inputs: tuple[Node, ...]      # ordered; table axis i <-> inputs[i]
    def message_to_output(self, input_msgs) -> Message: ...
    def message_to_input(self, target_input, other_msgs, output_msg) -> Message: ...
    def as_tabular(self) -> "TabularCPD": ...   # REFERENCE ONLY (2^k, small graphs)
```

**The rule that keeps this scalable:** the production engine (loopy BP) only
calls `message_to_*`. `as_tabular()` is used solely by the exact solver and unit
tests. Nothing on the hot path materializes a dense table.

### CPD families

- **`IndependentEvidenceCPD`** (default) — `logit P(node=1 | inputs) =
  logit(prior) + Σ_{active i} log(LRᵢ)`. The canonical "uncorrelated sources of
  evidence" combiner. Messages are O(k): no closed-form exact for arbitrary
  weights, so a principled approximation (moment-matching / convolution on the
  score), validated against `as_tabular`.
- **`NoisyOrCPD`** — "any one cause suffices": `1 - (1-leak)·∏_{present}(1-aᵢ)`.
  **`NoisyAndCPD`** — native conjunction (all conditions required; see
  [noisy_and.md](noisy_and.md)). Both: `as_tabular()` now, exact O(k) messages
  in M3.
- **`DeterministicCPD`** — certainty (axioms, strict rules); later.
- **`TabularCPD`** — arbitrary dense table; inherently 2^k. The fallback and the
  reference used by `as_tabular`.

`IndependentEvidence`, `NoisyOr`, `NoisyAnd` belong to the
**independent-influence** family (each input contributes independently; they
differ only in the combiner — the combination rule).

## Storage & numerics

- Tables and messages are **log-probabilities**, shape `(*input_cards,
  self_card)`, normalized so `logsumexp(last axis) = 0`. Binary log-odds is
  `log_table[...,1] - log_table[...,0]`.
- Combine factors by **adding** log-arrays; marginalize by **`logsumexp`** over
  the eliminated axis. Stable for saturated / tiny values; generalizes past
  binary.
- Constructors accept probabilities and convert to log internally.

## Compiled network

`compile()` turns the mutable `Node` graph into an immutable `BayesianNetwork`:
walk inputs from the target, validate (acyclic, one CPD per node, shapes match
input cardinalities), assign topological integer indices, materialize each CPD.
Engines use the index map for vectorized array storage. Edit the `Node` graph
and recompile.

## Inference

- **`ExactSolver`** — brute-force joint enumeration (later: variable
  elimination). Supports `evidence`. Obviously correct, small graphs only. The
  ground truth: structured CPDs and loopy BP are tested against it.
- **Loopy BP** (production, later milestone) — message passing via the CPD
  contract. Exact on polytrees in one sweep; iterates on loops. Structured CPDs
  give O(k) messages, so high fan-in does not blow up.
- Production inference is forward / no-evidence; the solver's `evidence` support
  exists for testing colliders and explaining-away.

## Why it doesn't blow up (the `as_tabular` guarantee)

A node with k binary inputs has a 2^k table, but that cost is confined:
- **Structured CPDs** (default `IndependentEvidence`, plus `NoisyOr`,
  `Deterministic`) compute messages in **O(k)** without building the table.
- **`as_tabular()`** (the 2^k object) is only ever called by the exact solver
  and tests, on deliberately small graphs.
- Only a **genuinely arbitrary `TabularCPD`** pays 2^k at runtime, which is
  fundamental (an arbitrary conditional over k inputs *is* 2^k numbers) and rare.

So nothing rests on `as_tabular` except validation. If exactness at scale is ever
needed, the deeper escape is the **independence-of-causal-influence
decomposition**: rewrite a k-input structured CPD as a chain of k small
accumulator factors, keeping even exact inference linear in k.

## Module layout

```
probability_flow/
  __init__.py          # re-exports the public API
  core/
    node.py            # Node (authoring), add_input, compile()
    network.py         # BayesianNetwork (compiled, indexed)
    exact.py           # ExactSolver (brute-force; VE later)
    cpd/
      base.py                    # CPD ABC
      independent_evidence.py    # default
      tabular.py
      noisy_or.py  noisy_and.py  # noisy gates
      deterministic.py           # later
    bp/                # belief propagation (M2)
      message.py  engine.py
  aspic/               # M4
  metrics/             # M5
  generate/            # M6
  viz/                 # later
  docs/                # SPEC/DECISIONS/ROADMAP, homework_bn_fundamentals.md, noisy_and.md
  tests/
```

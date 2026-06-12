# probability_flow

A small discrete Bayesian-network library written from scratch in NumPy, with no
external inference dependency. The goal is full control over and understanding of
the inference stack rather than a black box: every distribution and every solver
is plain, readable code that can be checked against a brute-force reference.

It is the substrate for an argumentation layer (ASPIC) that compiles argument
graphs into networks; that layer now exists in `probability_flow/aspic/`, on top
of a complete, standalone Bayesian-network core.

## Installing and running

Python 3.11 or newer; depends on NumPy and matplotlib. The package builds with
hatchling (dist name `probability-flow`, import name `probability_flow`):

```
pip install probability-flow          # once published; until then, from a checkout:
pip install -e .                      # or: uv pip install -e .
```

Optional extras: `[jax]` for the differentiable posterior-calibration and
sensitivity module (`aspic/calibrate.py`), `[dev]` for pytest and ruff.

A checkout also works with no install step: the importable package is the inner
`probability_flow/` directory, so working from the repository root (which pytest
puts on the path) makes `import probability_flow` resolve. To run the tests,
from this directory:

```
pytest
```

The example notebooks add the path themselves, so they run as-is. CI runs ruff
and the test suite on Python 3.11–3.13 on every push.

## Quickstart

```python
from probability_flow import Node, ExactSolver, LoopySolver

guilty = Node("Guilty")                        # the target; prior 0.5 by default
guilty.add_input(Node("Seen at scene"), lr=9)  # supporting evidence
guilty.add_input(Node("Alibi"), lr=0.25)       # evidence against (lr < 1)

bn = guilty.compile()
ExactSolver(bn).prob(guilty, 1)   # 0.5731, by enumerating the joint
LoopySolver(bn).prob(guilty, 1)   # 0.5731, by message passing
```

## Build, compile, solve

Inference happens in three stages.

1. **Build.** You assemble a mutable graph of `Node` objects. `add_input` wires
   one node as an input of another and returns the input, so upstream structure
   can be built inline. It takes a single node or a list, and a per-edge weight
   that is forwarded to the node's distribution.
2. **Compile.** `target.compile()` walks the graph from the target, checks it
   (acyclic, consistent shapes, one distribution per node), assigns a
   topological order, and freezes everything into an immutable
   `BayesianNetwork`. Authoring is ergonomic; the compiled form is vectorized.
3. **Solve.** A solver answers `marginal(node)` and `prob(node, state)` queries
   on the compiled network, optionally conditioned on `evidence`.

An edge `Y -> X` declares only that X's distribution is `P(X | Y)`. It is a
conditioning relationship, not a claim about causation. A causal model points its
edges with causation (cause to effect); an argument graph points them against it
(evidence to claim, since the claim is what produces the evidence). The library
does not care which: it only ever works with `P(node | inputs)`.

## Distributions

Each node carries a conditional probability distribution (CPD) describing
`P(node | its inputs)`. The library distinguishes the combination *rule* (the
combiner) from the *object* that implements it (the CPD).

- **IndependentEvidenceCPD** (the default). Treats inputs as uncorrelated
  sources of evidence: `logit P(node=1) = logit(prior) + sum of log(lr)` over the
  active inputs. Adding weights of evidence is Bayes' rule for independent
  likelihood ratios. Set per edge with `add_input(x, lr=...)`.
- **NoisyOrCPD**. "Any one cause can fire the effect":
  `P(node=0) = (1 - leak) * product of (1 - activation)` over present causes.
  Declared with `node.noisy_or(leak=...)` and `add_input(cause, activation=...)`.
- **NoisyAndCPD**. A native conjunction: the effect needs every condition
  present, each succeeding with its own `activation`, with `leak` acting as a
  global inhibitor. Declared with `node.noisy_and(leak=...)`.
- **TabularCPD**. An arbitrary dense table, the fallback and the reference behind
  every other distribution. Set with `node.set_cpd(TabularCPD(...))`. Its `repr`
  prints the full table as a readable bordered grid.

`IndependentEvidence`, `NoisyOr`, and `NoisyAnd` all belong to the same family:
each input contributes independently, and they differ only in how the
contributions combine.

## Inference

- **ExactSolver**. Brute-force enumeration of the joint distribution. Obviously
  correct, exponential in the number of nodes, and intended for small graphs and
  as the ground truth that everything else is tested against. Supports evidence,
  so colliders and explaining-away can be exercised.
- **LoopySolver**. Loopy belief propagation. It treats each distribution as a
  factor and passes messages on the factor graph. It is exact on loop-free graphs
  (it converges to the true marginals) and approximate on graphs with loops,
  where it iterates to a fixed point. It has the same query surface as the exact
  solver, plus a bulk `marginals()`, optional `damping` to settle oscillation,
  and per-evidence caching.

## Why it stays small

A node with k binary inputs has a table of size 2^k. The design keeps that cost
off the production path:

- `as_tabular()` materializes a distribution's full table. It is used only by the
  exact solver and the tests, on deliberately small graphs, never during normal
  inference.
- `LoopySolver` talks to a distribution only through two message methods
  (`message_to_output` and `message_to_input`). The engine never inspects a
  distribution's type.

This means a structured distribution computes its messages in time linear in the
number of inputs, without ever building the 2^k table, and the engine does not
change. These linear-time messages are implemented: exact for the gates
(`NoisyOr` / `NoisyAnd`), and a hybrid for the default `IndependentEvidence` —
exact below a fan-in threshold, a capped-bucket approximation above it (within
1e-3 of the exact solver). An arbitrary
`TabularCPD` still falls back to the dense default, which is correct and
unavoidable. See `docs/fast_messages.md`.

## Layout

```
probability_flow/     the importable package
  core/
    node.py          authoring layer (Node, add_input, compile)
    network.py       the compiled, immutable network
    exact.py         ExactSolver
    cpd/             the distributions (base contract + the four CPDs)
    bp/              loopy belief propagation (LoopySolver)
    _logmath.py      log-space numerics
  aspic/             the ASPIC argument layer: authoring + compilation,
                     serialization, a random argument generator, and optional
                     JAX posterior calibration
  metrics/           graph metrics (d-separation, depth/size, loopiness,
                     difficulty, manipulability)
  visualization/     matplotlib renderers (arg.render() / bn.render())
docs/                design notes (SPEC, DECISIONS, ROADMAP, and more)
tests/               checked against the exact solver
demos/               walkthrough notebooks
```

## Status and next steps

Working today: the build/compile flow, all four distributions, both solvers with
linear-time structured messages, evidence, the ASPIC argument-compilation layer,
argument serialization, the metrics seam (d-separation grouping, depth/size,
loopiness, difficulty, manipulability; see `docs/metrics.md`), a random argument
generator with structural and difficulty controls (`docs/generation.md`), and
optional JAX-based posterior calibration and parameter sensitivities. Planned
(see `docs/ROADMAP.md`): a core-network serializer, the loopy-BP "topology zoo"
robustness harness, and the exact manipulability range.

## Learning more

The notebooks in `demos/` walk through the library end to end:
`walkthrough.ipynb` for the core, `noisy_gates_walkthrough.ipynb` for the gate
distributions, `loopy_bp_walkthrough.ipynb` for belief propagation,
`visualization_demo.ipynb` for the renderers, `metrics_walkthrough.ipynb` for
the metrics seam, and `generation_demo.ipynb` for the argument generator. The
`docs/` directory holds the design rationale, the settled decisions, and the
roadmap.
```

# Fast CPD messages (M3 — implemented)

> **Status: done.** Everything below is implemented and tested
> (`tests/test_bp.py`). The prerequisite refactor landed (`CompiledCPD.cpd`,
> `LoopySolver` calling the contract), the gate messages are exact, and the
> independent-evidence message is the hybrid (exact / bucketed) described here.
> This doc is kept as the design rationale, not as outstanding work.

The loopy solver speaks to every distribution through two methods,
`message_to_output` and `message_to_input`. The base class has correct but dense
defaults: they marginalize the `2^k` table from `as_tabular`, so a node with `k`
inputs costs `O(2^k)` per sweep. This document specifies how the structured
distributions compute their messages in `O(k)` instead, without ever building the
table, and the engine change that lets the solver actually call them.

## The prerequisite refactor

The solver currently cannot use a structured message even if it existed.
`LoopySolver.__init__` rebuilds every factor as a `TabularCPD` from the compiled
log-table, so it only ever sees dense tables. The fix has two parts.

1. **`compile` preserves the source distribution.** `CompiledCPD` currently holds
   `inputs` and `log_table`. It gains a third field, `cpd`, a reference to the
   structured distribution object the node was compiled from. `log_table` stays:
   the `ExactSolver` still uses it, and it remains the validation reference. The
   `cpd` is what the loopy solver talks to.

   The compiled network is meant to be decoupled from the mutable `Node` graph.
   It already holds `Node` references (in `inputs`), and a distribution holds the
   same references, so this adds no new coupling. The contract is unchanged:
   edit the `Node` graph, recompile. A distribution's message methods never
   mutate.

2. **`LoopySolver` calls the contract, not a rebuilt table.** Replace the
   per-node `TabularCPD` reconstruction with `compiled_cpd(node).cpd`, and call
   `cpd.message_to_output` / `cpd.message_to_input` directly. A distribution that
   has not overridden them falls back to the dense base implementation (which for
   an arbitrary `TabularCPD` is correct and unavoidable). A distribution that has
   overridden them runs in `O(k)`. The engine code does not branch on type.

After this, adding a fast message to a distribution is a local change to that
class, validated in isolation, with no engine edit.

## Exact O(k) messages: the gates

A message is a probability vector over one node's states; write `m_i` for the
incoming message about input `i` (so `m_i(0) + m_i(1) = 1`), and `out` for the
message from the node to its own factor. These are derived by pushing the
distributive law through the marginalizing sum; each is exact.

### Noisy-OR (leak `c`, activations `a_i`)

`message_to_output`:

```
nu(node=0) = (1 - c) * prod_i [ m_i(0) + (1 - a_i) * m_i(1) ]
nu(node=1) = 1 - nu(node=0)
```

`message_to_input(t)`, with `P_excl_t = prod_{i != t} [ m_i(0) + (1 - a_i) m_i(1) ]`:

```
nu(t=0) proportional to  out(1) + (out(0) - out(1)) * (1 - c) * P_excl_t
nu(t=1) proportional to  out(1) + (out(0) - out(1)) * (1 - c) * (1 - a_t) * P_excl_t
```

The all-but-`t` products are computed once for all `t` with a prefix/suffix pass,
so the full set of input messages is `O(k)`.

### Noisy-AND (inhibitor leak `c`, activations `a_i`)

The effect is nonzero only when every input is present, so:

`message_to_output`:

```
nu(node=1) = (1 - c) * prod_i [ a_i * m_i(1) ]
nu(node=0) = 1 - nu(node=1)
```

`message_to_input(t)`, with `Q_excl_t = prod_{i != t} [ a_i * m_i(1) ]`:

```
nu(t=0) proportional to  out(0)
nu(t=1) proportional to  out(0) + (out(1) - out(0)) * (1 - c) * a_t * Q_excl_t
```

### Deterministic

A deterministic table (later, for strict rules and axioms) sends delta messages;
the marginalizing sum collapses to a single term, trivially `O(k)`.

Each of these is validated against the dense base message (which marginalizes
`as_tabular`) to machine precision in unit tests.

## Approximate O(k): independent evidence

The default distribution is the hard one, because its output is a sigmoid of a
sum,

```
P(node=1 | x) = sigmoid( beta + sum_i x_i * w_i ),   w_i = log(lr_i),
```

and the sigmoid does not factor through the marginalizing sum. The outgoing
message is the expectation

```
message_to_output(node=1) = E[ sigmoid(S) ],   S = beta + sum_i X_i w_i,  X_i ~ Bernoulli(m_i(1)).
```

`S` is a sum of independent terms, so its mean and variance are each an `O(k)`
sum:

```
mu = beta + sum_i m_i(1) w_i
v  = sum_i m_i(1) (1 - m_i(1)) w_i^2
```

`message_to_input(t)` uses the leave-one-out moments `mu_{-t}`, `v_{-t}` (subtract
`t`'s contribution from `mu`, `v`) and compares the node-on and node-off scores:

```
nu(t=0) proportional to  out(0) + (out(1) - out(0)) * g(mu_{-t},        v_{-t})
nu(t=1) proportional to  out(0) + (out(1) - out(0)) * g(mu_{-t} + w_t,  v_{-t})
```

where `g(m, v) = E[ sigmoid(m + N(0, v)) ]` is the one-dimensional integral that
the approximation evaluates.

### The method: hybrid (decided)

Independent-evidence messages are **exact below a fan-in threshold and bucketed
above it**. For `k` inputs at or below the threshold (default `k <= 12`, where a
`2^k` sum is cheap and argument nodes almost always sit) the message is the exact
dense marginal, so small nodes pay nothing in accuracy. Above the threshold the
score `S` is folded in one input at a time into a histogram capped at `B` buckets
and `sigmoid` is summed over it. `B` is chosen so a node marginal stays within
`1e-3` of the exact solver; this avoids the Gaussian's systematic failure at
small `k` or under a dominant weight while keeping the high-`k` cost linear.

For reference, the two methods that were weighed:

- **Gaussian (CLT).** Treat `S` as Gaussian and use the closed form
  `g(m, v) ~= sigmoid( m / sqrt(1 + pi*v/8) )`. Cheapest, no parameters. It is
  accurate when many comparably weighted inputs add up, and it degrades, in a
  systematic direction, when `k` is small or one weight dominates, which are
  common shapes for argument nodes (few premises, one strong one).
- **Bucketed convolution.** Fold inputs in one at a time, keep an explicit
  histogram of `S` capped at `B` buckets, and sum `sigmoid` over it. Exact when
  `B` is large enough, otherwise a controllable error with `B` as the knob.
  `O(k*B)`. Robust where the Gaussian fails.

A third lever matters because argument fan-in is usually small: keep the
**exact dense** message for `k` below a threshold (a `2^k` sum is cheap at
`k <= 12`) and only switch to the bucketed approximation above it. So the
approximation rarely runs at all on real argument graphs, and where it does the
bucket method gives a single code path with a controllable guarantee.

**Settled values.** `MSG_EXACT_MAX = 12` (exact below), `MSG_BUCKETS = 256`
(above). Accuracy bar: a node marginal within `1e-3` of the exact solver,
validated for both message directions over random incoming messages and including
the dominant-weight case where a Gaussian would be worst. Because this is the
default distribution, the bar also has to hold under composition: stacking the
approximation across layers does **not** amplify it — measured at ~`1.6e-3` over
two layers even with the buckets cranked down to 4
(`test_independent_evidence_approx_compounds_bounded`).

## Order of work

1. The refactor (above): `CompiledCPD.cpd`, and `LoopySolver` calling the
   contract. No behavior change; the existing tests must stay green.
2. Exact gate messages (noisy-OR, noisy-AND), each validated against the dense
   base message and then through the full solver against `ExactSolver`. These are
   pure wins, no approximation.
3. Independent-evidence messages, after the method decision. Validated against
   the exact solver within the agreed accuracy bar (exact for the gates, near for
   this one).

## Validation

- Per distribution: the overridden messages must match the dense base messages
  (which marginalize `as_tabular`) to a tight tolerance on small graphs, for both
  directions and across random incoming messages.
- End to end: `LoopySolver` with the fast messages must still match `ExactSolver`
  on the polytree suite (exact for the gates; within the accuracy bar where an
  independent-evidence node is present).

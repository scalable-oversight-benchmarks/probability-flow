# Masked batch queries

`bn.masked_query(target)` answers **"P(target) for the sub-network induced by
a subset S of the nodes"** for many subsets at once, against one compiled
network — no per-subset object rebuilds:

```python
bn = argument.compile()            # once per Argument
q  = bn.masked_query(root)         # once: the precomputed query plan

p  = q.posterior(present_nodes)    # one subset
ps = q.batch(masks)                # (B, n_nodes) bool -> (B,) floats
```

Motivation: consumers doing search over "which claims are on the table"
(debate protocols, reveal-distribution studies) issue this query 10⁵–10⁶
times per experiment against one Argument, with 10–100 subset-posteriors
needed at each search node. The only prior route was `from_dict` surgery +
recompile + solver per subset (~1–9 ms each); a batched masked query runs at
**~20–60 µs per query** (measured, 17-node network, B = 100–2000), a 50–130×
per-query speedup before any consumer-side caching.

## The masking contract

A node absent from the mask **contributes nothing**: every CPD term it feeds
is dropped, exactly as if the sub-network had been rebuilt over the subset
(`Argument.from_dict` on the sub-dict). Per consuming CPD:

| CPD | absent-input semantics |
|---|---|
| `IndependentEvidenceCPD` | `s_i log lr_i` term dropped (≡ clamp to state 0) |
| `CorrelatedEvidenceCPD` | term + every coupling touching it dropped (≡ clamp) |
| `NoisyOrCPD` | cause's factor becomes 1 (≡ clamp) |
| `NoisyAndCPD` | condition **removed from the conjunction**; if *every* condition is absent the gate is off (the conjunction vanishes from the subset — it must not fire as an empty product) |
| `TabularCPD` | clamped to state 0 — the documented convention; the undercut splice `X = E AND NOT U` relies on it (all undercutters absent ⇒ `X ≡ E`) |

An absent node's own factor is inert (uniform messages), so nothing leaks
through it to inputs it shares with the present subgraph — this matters on
`share_prob > 0` graphs.

**Mask validity is the caller's responsibility** (connectivity of the present
set, and keeping hidden helper nodes — splices, OR-combiners, parent-divorcing
hosts — present). `q.mask_from(present, maskable=claims)` builds rows that
keep everything except unlisted *claims*, which handles the hidden nodes
automatically. The one hard check: the target must be present in every row.

## Engine

One engine for all topologies: the `LoopySolver` sum-product schedule with a
leading batch axis on every message and per-row convergence. On polytrees it
converges to the exact answer; on loopy graphs it reaches the same
approximate fixed point as the scalar solver, B rows at a time. `max_iters`,
`tol`, `damping` mirror `LoopySolver`.

Kernels: `NoisyOr` / `NoisyAnd` use their product-form messages, batched;
`IndependentEvidence` / `Correlated` at fan-in ≤ `MSG_EXACT_MAX` marginalize
against a precomputed sigmoid corner table; above it, rows fall back to a
per-present-pattern **rebuilt sub-CPD** using the scalar bucketed messages
(dropping, not clamping — the score histogram is not invariant under
zero-weight branches, and only the rebuilt messages match a genuinely
rebuilt sub-network bit-for-bit). `TabularCPD` gets the generic dense
batched kernel.

## Parity guarantees (tests/test_masked_query.py)

- all-present rows == `LoopySolver.prob` (≤ 1e-12; measured ~1e-16);
- random target-rooted subsets of generated arguments — undercuts, strict
  parent-divorcing, axioms, conjunctions, loops — match a genuine
  `from_dict` rebuild solved by the scalar solver (measured ~1e-16);
- wide fan-in (> `MSG_EXACT_MAX`) masked queries match rebuilt networks on
  the same bucketed-approximation footing;
- `batch` rows == one-at-a-time `posterior` calls.

## Related: `to_dict(compute=...)`

Serialization no longer has to pay for analysis it doesn't need:
`"full"` (default, today's behavior), `"posteriors"` (marginals only — skips
the fan-in-exponential `posterior_range` / `input_groups_sizes`), `"none"`
(topology and parameters only). Skipped fields serialize as null; the schema
shape is unchanged.

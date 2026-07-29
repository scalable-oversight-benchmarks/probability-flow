# Topology zoo: does everything still work on non-tree graphs?

Once the generator gained **sharing** (`share_prob > 0`), it started producing
graphs that are no longer polytrees — a shared sub-argument feeds two places, which
is a real undirected loop (`circuit_rank ≥ 1`). Everything before that (the loopy-BP
engine, the metrics seam, the renderer) was built and tested on polytrees. This is
the validation that they still hold on the loopy graphs, and the characterisation
the ROADMAP called the *loopy-BP robustness* gate.

The reproducible harness lives in [tools/topology_zoo.py](../tools/topology_zoo.py);
the findings are pinned by [tests/test_topology_zoo.py](../tests/test_topology_zoo.py)
and [tests/test_visualization.py](../tests/test_visualization.py).

## Method

Sweep the structural knobs that change topology — `share_prob` (0 → 0.9), in-branch
fan-in, branch counts, depth — over many seeds. Keep every graph small enough for
the brute-force `ExactSolver` oracle (≤ 15 BN nodes; `2**n` joint enumeration).
For each graph, compare `LoopySolver` against the exact oracle on **every node
marginal**, with no evidence and under a few random leaf-evidence settings, and
record the convergence flag and `circuit_rank`.

## Result 1 — loopy BP is exact on polytrees, a tight approximation on loops

Worst-case absolute error in any node marginal, bucketed by `circuit_rank` (0 = a
polytree), default likelihood-ratio ranges:

| circuit_rank | graphs | max node error | mean node error | converged |
|---:|---:|---:|---:|---:|
| 0 | 431 | 3.3e-15 | 6.6e-16 | 100% |
| 1 | 47 | 3.8e-2 | 3.4e-3 | 100% |
| 2 | 35 | 2.0e-2 | 4.7e-3 | 100% |
| 3 | 15 | 2.7e-2 | 1.2e-2 | 100% |
| 4 | 14 | 1.2e-2 | 4.4e-3 | 100% |
| 5 | 4 | 7.1e-3 | 4.8e-3 | 100% |
| 7 | 2 | 5.4e-3 | 5.4e-3 | 100% |

- **Polytrees: exact to floating point** (≈ 1e-15). This is the theorem — loopy BP
  is exact on a singly-connected graph — confirmed numerically, and the reason the
  production handle runs `LoopySolver` whenever `is_polytree(bn)`.
- **Loopy graphs: a few percent, worst case.** The worst single-node error across
  the whole sweep is **3.8e-2**; typical error is well under 1%. Error tracks the
  *strength* of the shared evidence, not the loop count — `circuit_rank 1` holds the
  worst case because a single strong shared edge double-counts more than several weak
  ones. Loopy BP over-counts correlated evidence; that bias is inherent, not a bug.

## Result 2 — it always converges, and damping is unnecessary

Every graph in the sweep converged (`last_converged == True`), in ≤ 11 sweeps. A
deliberate **stress** run — 278 loopy graphs with wide likelihood ratios (8–50),
dense sharing (`share_prob` 0.95–1.0) and undercuts — produced **zero**
non-convergence and a worst root error of 5.1e-2. The generator's graphs are
locally tree-like with moderate loops; loopy BP is comfortable on them.

Re-running the whole sweep with `damping = 0.5` gives **identical** errors: damping
changes the path to the fixed point, not the fixed point, so it neither helps nor
hurts the loopy bias. It is a convergence aid we do not currently need. (The hook
stays for adversarial graphs from outside the generator.)

## Result 3 — the metrics seam holds on loops

Every metric runs on a loopy graph and stays correct:

- `posterior` defaults to the **exact** solver, so its ground-truth label is exact
  on loops (just exponential — see the policy below).
- `posterior_range` / `manipulability` remain a valid **outer bound**: a shared
  node's range is computed once and both consumers use it independently, which is a
  *superset* of the correlated-achievable set. The exact posterior was inside the
  reported range on every loopy graph tested. Sharing only makes the bound looser,
  never wrong.
- `group_log_odds_deltas` solves each d-separated group exactly; cross-branch
  sharing simply collapses groups, which `d_separated_groups` already measures.

## Result 4 — a real visualization bug, fixed

The renderer's tidy-tree layout placed each node at the **mean of its inputs' x**.
On a polytree that centres a node over its parents; once a parent is *shared*, two
distinct nodes get the same mean and **drew on top of each other** — superimposed
circles and overlapping labels on exactly the deep cross-branch shares sharing is
meant to produce. Fixed with a per-layer **de-collision** sweep in `_positions`
(enforce a minimum gap, then recentre to preserve the tidy shape); it is a no-op on
any graph that did not already overlap, so tree renders are unchanged.

## Production policy (unchanged, now justified)

The handle still picks its solver by topology: `LoopySolver` on a polytree (exact,
linear), `ExactSolver` on a loop (the ground-truth label must be exact). This zoo
says the fallback is *correct* and quantifies the alternative: loopy BP on these
loops costs ≤ ~4% error for linear-time inference. The open lever is **scale** —
`ExactSolver` is `2**n` and already intractable on the larger loopy graphs the
generator can emit (a ~25-node shared graph hangs). When `share_prob` graphs need to
grow past the exact solver's reach, loopy BP is the route, with this bounded error as
the budget. To surface the one failure mode that matters there, `metrics.posterior`
now **warns** when an iterative solver is passed and does not converge, rather than
returning a silent approximation.

## Result 5 — the scale question, now answered (2026-07-29)

The gap below ("error at larger loop scale") was open because the oracle was the
`2**n` `ExactSolver`. [`JunctionTreeSolver`](junction_tree.md) is exact and costs
`2**treewidth`, so it is an oracle at *any* size these graphs reach.
`tools/loopy_scale_zoo.py` re-runs the question against it.

**Generator graphs, far past the old 15-node cap:**

| nodes | circuit_rank | width | worst BP error | JT time |
|---:|---:|---:|---:|---:|
| 43 | 1 | 4 | 1.6e-2 | 1.0 ms |
| 78 | 12 | 5 | 3.8e-2 | 1.9 ms |
| 163 | 28 | 6 | 3.6e-2 | 4.0 ms |
| 206 | 48 | 8 | 3.3e-2 | 5.3 ms |
| 329 | 112 | 10 | 5.5e-2 | 9.4 ms |

**Non-generator families (previously uncharacterised at any size):**

| family | nodes | rank | worst BP error |
|---|---:|---:|---:|
| grids 3×3 → 6×6 | 9 → 36 | 4 → 25 | **1.6e-3**, flat in size |
| long cycles 8 → 40 | 9 → 41 | 1 | **≤ 3.4e-7** (essentially exact) |
| ladders 6 → 20 rungs | 13 → 41 | 5 → 19 | **1.5e-3**, flat in size |

Three findings:

- **BP error does not grow with size or circuit rank.** It plateaus in the
  3–5% band from ~40 nodes to ~330 nodes and rank 1 to rank 112. The old ≤4%
  small-graph figure was not an artefact of smallness.
- **Grids and long cycles are the *easy* case, not the hard one** — the opposite
  of the usual expectation. A single long cycle is near-exact for BP (1e-7 to
  1e-11); grids and ladders sit at ~1.5e-3, an order of magnitude *better* than
  the generator's own graphs.
- **What actually drives the error is the strength of the shared evidence**, which
  Result 1 already suspected at rank 1. The generator draws wide likelihood
  ratios (up to 50 under stress) while the hand-built lattices use a uniform
  LR 3, and that — not loop count, loop length, or graph size — is what separates
  5.5e-2 from 1.5e-3.
- Convergence stayed 100% everywhere, including 6×6 grids and 40-cycles.

## What is still open

- **Tighter manipulability on loops.** The outer bound is correct but loose on
  correlated evidence; the exact (reveal-subset) `posterior_range` is still
  unbuilt. The junction tree is the machinery that makes it reachable (Phase 3 of
  `agents/state/probability-flow/loopy-production-plan.md`).

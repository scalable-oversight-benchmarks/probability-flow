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

## What is still open

- **Error at larger loop scale.** The oracle caps at 15 nodes, so the ≤ 4% bound is
  established only for small loops. Graphs with many or long loops (grids, long
  cycles) are not reachable from the current generator and are not characterised
  here; that is the part of the ROADMAP zoo that remains.
- **Tighter manipulability on loops.** The outer bound is correct but loose on
  correlated evidence; the exact (reveal-subset) `posterior_range` is still unbuilt.

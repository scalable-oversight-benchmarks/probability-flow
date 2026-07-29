# Exact inference on loops: the junction tree

`ExactSolver` enumerates the joint (`2**n`) and hangs past ~22–25 nodes. Every
loopy path in the package therefore had to pick between an **exact** answer and
a **tractable** one: production used `ExactSolver` on non-polytrees so the
ground-truth label stayed exact, and simply could not go bigger.

That trade was false. `JunctionTreeSolver` is exact and costs
`O(n · 2**treewidth)`, and argument graphs are *locally* tangled but *globally*
thin, so it is exact **at every size the generator reaches**.

## Why it works here: these graphs are treewidth-tiny

Measured over the generator's output (`share_prob` 0.3 → 1.0, depths 3–6, up to
~800 BN nodes, `circuit_rank` up to ~70):

| what | value |
|---|---|
| global induced width | **= the root's branch count (5–10)** — flat in sharing, depth and size |
| per-branch induced width | **≤ 6, mean ~4**, even at `share_prob = 1.0` on 100+-node cones |

Moralising marries the root's parents, so the root clique is the widest thing in
the graph and nothing else comes close. The 2026-06-26 within-branch-sharing fix
is what keeps it that way: a shared node reconverges *inside* one branch and
never merges two branches, so loops stay local however dense sharing gets.

`2**10 = 1024`-entry clique tables are free, which is why a 329-node,
`circuit_rank` 112 graph solves **exactly in 9 ms**.

## The algorithm

Standard Lauritzen–Spiegelhalter / Shafer–Shenoy:

1. **Moralise** — drop directions, marry each node's parents, so every CPD
   family is a clique.
2. **Triangulate** by eliminating vertices **min-fill** first, recording each
   elimination clique. Deterministic tie-break (fill, degree, node id) so the
   same network always yields the same tree.
3. Keep the **maximal** cliques; join them by a **maximum spanning tree**
   weighted by separator size (this is what gives the running-intersection
   property).
4. **Assign** each CPD to a clique containing its family; multiply the factors
   into that clique's log potential.
5. **Propagate**: one collect pass to a root clique, one distribute pass back.
   A clique's belief is its potential plus all incoming messages; a node's
   marginal is any containing clique's belief summed down to it.

**Shafer–Shenoy, not Hugin**, deliberately: it never divides, so a
zero-probability configuration (an axiom, impossible evidence) stays a clean
`-inf` instead of turning into `nan`.

`max_width` (default 20) is the guard. Past it the solver **raises
`TreewidthError`** rather than silently building an unusable table, and the
caller falls back to loopy BP *with `is_exact=False`*.

## Validation

`tests/test_junction_tree.py`, against `ExactSolver` wherever it is affordable:

- the **topology-zoo knob sweep** (sharing, fan-in, branch counts, undercuts,
  strict edges, conjunctions), with and without evidence — agreement **< 1e-9**;
- **grids** (3×3 … 4×4), **long cycles** (length 12), **dense random
  reconvergent DAGs**, and **ladders** — the shapes the generator *cannot*
  produce, previously uncharacterised — agreement **< 1e-9**;
- normalisation, evidence handling, axioms staying finite, and the width guard
  firing instead of hanging.

## What it changed downstream

`metrics.solver_policy.select_solver` is now the single place that picks a
solver, and the policy is:

| topology | solver | `is_exact` |
|---|---|---|
| polytree | `LoopySolver` (exact there, linear) | `True` |
| loop | **`JunctionTreeSolver`** | `True` |
| loop too dense to triangulate | `LoopySolver` | **`False`** |

Two consequences:

- **Loopy ground-truth labels are exact again, without the `2**n` wall.** The
  only approximate path left is a graph too dense to triangulate, which the
  generator cannot produce, and it is flagged rather than merely warned about.
- **The generator screens on the value it reports.** `generate()`'s accept
  filter and `_calibrate_root_prior` both go through `select_solver`, so an
  accepted graph can no longer advertise a posterior it was never screened
  against. (Before the fix, under a stress config, 5/47 accepted loopy graphs
  shipped outside their own ±0.02 `target_posterior` band, worst 0.0506.)

## Bonus: loopy-BP error at scale, finally measurable

An exact oracle that scales is also the oracle the old zoo lacked, so
`tools/loopy_scale_zoo.py` can now answer the question that was open in
`docs/topology_zoo.md` — see that file's updated section.

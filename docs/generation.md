# Generation spec: random argument graphs

How `probability_flow` generates ASPIC argument graphs with controllable
difficulty — the substrate for a benchmark of debate scenarios with known ground
truth. Design context: [SPEC.md](SPEC.md), [DECISIONS.md](DECISIONS.md). The
metrics this leans on are in [metrics.md](metrics.md). The prior art is Chatrik's
`old_notebooks/aspic_bn_bp_v32.ipynb`; this is its redesign for the typed layer.

## What we keep from v32, and what we drop

v32 builds a root fed by support/attack **chains** (random-depth sequences of
intermediate conclusions ending in leaf premises), with optional **lateral**
premises, **undercutters** (a node plus its own isolated sub-chain), **axiomatic**
leaves, **strict** edges, and optional parent **sharing** (DAGs). Difficulty is
reached by **rejection sampling**: build, infer, accept only if depth / d-sep
count / root-posterior land in range.

We keep that structural vocabulary — it produces genuinely ASPIC-shaped graphs.
We drop the parts that were artifacts of having no typed layer:

| v32 | here |
|---|---|
| build untyped dicts, then `assign_types` post-hoc | author the type directly (`Premise`/`Axiom`/`Conclusion`, `support`/`rebut`/`strict`/`undermine`/`undercut`) |
| `LR == 9999` strict sentinel, demoted on rule violation | `Conclusion.strict(src)` |
| two-stage undercut inference (resolve, then BP) | the compiler lowers undercut to an exact `AND-NOT` splice |
| `x/y` layout baked into nodes | the renderer computes layout |
| difficulty via loose per-group deltas | the real metrics layer (exact where it matters) |

The output is an `Argument` (see [aspic.md](aspic.md#serialization)), so a generated
graph serializes for free.

## The structural model

A generated argument is a target `Conclusion` (the **root**, prior in `[0.3, 0.7]`)
fed by `K` **branches**. In the default **no-share** mode every branch is built
from fresh nodes, so the branches are mutually d-separated and **`K` is the exact
d-separated-group count** — a direct structural dial, no rejection needed. (Sharing
is a separate opt-in knob; see below.)

Each branch is either:
- a **support branch** — feeds the root via `root.support(src, lr)` with a root LR
  drawn log-uniform from `support_lr_range` (default `[3, 15]`, `lr > 1`); or
- an **attack branch** — feeds the root via `root.rebut(src, lr)` with a root LR
  from `attack_lr_range` (`lr < 1`).

The default `attack_lr_range` is the **reciprocal** of `support_lr_range`
(`[1/15, 1/3]`), so support and attack have symmetric `|log lr|` and posteriors do
not skew. (Set them independently to deliberately bias one side.)

The root may also **feed effect branches** (`n_effects_support` /
`n_effects_attack`, default 0 each — the sink-rooted graphs above, byte for
byte). An effect branch is a tree of effects growing *away* from the root: the
head effect takes the root as an input (`effect.support(root, lr)` with
`support_lr_range` for a support branch, `effect.rebut(root, lr)` with
`attack_lr_range` for an attack branch — the root raising or inhibiting the
effect's odds), and each effect may feed further effects (`max_fanin` /
`fanin_prob` fan-out, `internal_attack_prob` for those edges' polarity) down to a
depth drawn from the same `[min_depth, max_depth]` band — the fan-out below the
root mirrors the fan-in above it. Fan-in on the effect side is `cocause_prob`
(small by default), not `fanin_prob`: per `max_fanin` slot each effect may take
an independent **co-cause**, a fresh premise (prior from `leaf_prior_range`),
never a subtree; `share_prob` is drawn only inside a firing co-cause slot. Effect edges are undercut
(`undercut_prob`) and classified strict like any other; a non-head effect with
co-causes may be conjunctive (`conjunction_prob`: `support_all` over its effect
parent and its co-causes — the head's edge from the root never is). With
`share_prob` a co-cause slot may instead reuse a node of the *same* branch (an
effect, a co-cause, or an effect on the path back to the root; never the root, a
cause branch, or an undercutter subgraph — and a reused effect sits no deeper
than the effect's own parent, so no chain outgrows the drawn depth), so sharing
stays inside the branch. `depths` may list the effect branches too (cause
branches first, then effect support, then effect attack); with only the cause
entries the effect depths are drawn. `DifficultyTargets.effect_groups` screens
the realized effect-group count.
An undercutter head may grow effects too (`undercutter_effect_prob`, default
0): one effect tree below it, built with the same machinery on a pool of its
own, at a depth from the depth band clamped to the budget left below the
attacked edge, and walled with the rest of the undercutter subgraph.

Every effect branch is built from fresh nodes, so it is exactly one
`metrics.effect_groups` group, d-separated from the others given the root; the
cause-side `K` is untouched by effects. Effect priors come from
`mid_prior_range`. Effects do not enter the difficulty screens (the reveal model
and `max_depth` are upstream-only — see metrics.md).

A branch is a **tree** of depth `d` (drawn in `[min_depth, max_depth]`, or set
exactly per branch with `depths`):
- `d == 1`: a leaf `Premise` (prior from `leaf_prior_range`), or an `Axiom`
  (prior 1) with probability `axiom_prob`.
- `d == N`: an intermediate `Conclusion` (prior from `mid_prior_range`) fed by
  several sub-arguments — one continues to depth `N-1` (realizing the depth), plus
  up to `max_fanin` shallower extras (each drawn at `fanin_prob`), so a branch is a
  **tree, not a chain**. Each sub-argument *supports* its parent, or *attacks* it
  (rebut) with `internal_attack_prob` — so an attack-of-an-attack falls out.
  Internal support LRs are log-uniform from `internal_lr_range` (default
  `[1.5, 12]`, `lr > 1`).

All prior/LR ranges are `StructuralParams` fields, not hard-coded.

The refinements:
- **Every generated attack is a `rebut`.** Undermines are not generated at all —
  they are a post-build *classification* (see below).
- **Undercuts** (`p = undercut_prob` per edge): `target.undercut(src, by=U)` where
  `U` is a fresh bare premise, or its own small sub-argument when the drawn depth
  exceeds 1. An undercutter subtree is built like any other subgraph —
  decoration, `share_prob`, and `conjunction_prob` all apply inside it, so it can
  carry its own undercuts, undermines, shared parents, and conjunctions
  (nested undercutters get their own disjoint subgraph in turn; recursion
  terminates because each nesting level sits deeper and the depth budget shrinks
  to bare premises). The depth is
  drawn from `undercutter_depth_range` (default `(1, 3)`)
  with **both ends clamped to `max_depth - depth of the undercut node`**, so an
  undercutter never pushes past `max_depth` and its sub-argument shrinks as the
  attacked edge sits deeper. **Disjoint by construction** — its own nodes, with
  sharing confined within it — so with `share_prob = 0` the compiled graph stays
  a polytree (no loop; see the loopiness note), and sharing inside an undercutter
  subgraph loops only that subgraph.
- **Strict edges are a classification, not a construction** (`assign_strict_edges`,
  run once per graph BEFORE posterior calibration, since converting changes the
  compiled CPDs; also exported for hand-built graphs). Candidates are support
  edges whose target is not the root (rule 2) with target prior >= source prior
  (rule 1 — this automatically excludes axiom sources). `N = round(strict_prob *
  total edges)` candidates are drawn at random and converted greedily, skipping
  any conversion under which two nodes joined by an all-strict directed path
  would also be joined by another directed path (rule 3 — strict edges never
  connect circuit endpoints; the check covers strict chains as they form).
  Conversion relocates the edge to `Conclusion._strict` (its lr is discarded);
  an undercutter on the edge stays valid, and chains (strict feeding strict)
  still arise naturally.
- **Undermines are a classification, not a construction** (`relabel_undermines`,
  run automatically by `build()` and exported for hand-built graphs). An attack
  edge is relabelled `undermine` iff its attacker is a leaf whose only child is
  this edge, and the attacked node has no other parents (this attack is its only
  incoming edge) — it is premise-like, and is retyped to `Premise` in place
  (prior unchanged).
  An undermine edge can itself carry an undercutter. Rebut and undermine lower
  to the same independent-evidence input, so the pass never moves a posterior;
  there is no `undermine_prob` knob — undermine frequency is emergent (raise
  `internal_attack_prob` to see more).
- **Conjunctions** (`p = conjunction_prob` per interior conclusion): when the
  coin fires, ALL the conclusion's children become the conjuncts of one
  `support_all(...)` group and the conclusion itself compiles to a NoisyAnd
  over them, with each group's leak drawn uniformly from the `conjunction_leak`
  interval (default `(0.0, 0.1)`) as the rule's fallibility (no per-group
  lr; the conclusion's prior is ignored). A conjunctive conclusion takes only
  its & edges — no share or polarity coins for that node. The coin fires only
  when ≥ 2 children exist, so like `share_prob` it is a **cap, not a
  guarantee** (the realized count is the number of NoisyAnd conclusions in the
  compiled BN).
  **Never at the root** (the root stays independent-evidence, by decision; on
  the effect side, never the head effect fed by the root);
  conjunction edges are not undercut (out of scope); undercutter subgraphs
  conjoin like anywhere else. Off by default and pinned off in
  `independent_only()`.

## Authoring API

Two layers. A **branch-level builder** is the composable primitive (this is the
roadmap's "add a d-separated group", not node-at-a-time):

```python
g = ArgumentGenerator(random.Random(seed), StructuralParams(...))
g.add_support_branch(depth=3)        # one d-separated group
g.add_attack_branch()                # depth drawn from the range
arg = g.build()                      # -> aspic.Argument
```

`generate(...)` is the random-fill driver that wraps the builder in the screening
loop:

```python
arg = generate(seed=0, structural=StructuralParams(...), targets=DifficultyTargets(...))
```

## Controls

Two tiers, kept separate:

**Structural** (`StructuralParams` — the shape the proposer draws from):
`n_support` / `n_attack` (the group count is their sum, set as explicit integers —
no fraction); depth via `min_depth` / `max_depth` or exact per-branch `depths`;
tree shape via `max_fanin` / `fanin_prob` and `internal_attack_prob`; attacks via
`undercut_prob`, `undercutter_depth_range`; `strict_prob`,
`axiom_prob`; conjunctions via `conjunction_prob` / `conjunction_leak`; a
constructive total-size band `n_claims_range`; `root_prior`; the
prior ranges (`leaf_prior_range`, `mid_prior_range`, `undercutter_prior_range`); and
the LR ranges (`support_lr_range`, `internal_lr_range`, `attack_lr_range`).

**Difficulty targets** (`DifficultyTargets` — the screen the loop accepts against):
- `posterior_side` ('above' / 'below' vs `threshold`) — coarse;
- `target_posterior` + `posterior_tol` — a target *value*, reached by calibrating
  the root prior (see below);
- `min_depth` — realized longest input-path into the root (via `metrics.max_depth`,
  which counts the splice/`D` levels, so it is effective depth);
- `min_manipulability` (via `metrics.manipulability`).
- Further axes (d-sep count is exact by construction; evidence concentration via
  `concentration_gini` over `group_log_odds_deltas`) are available to screen on as
  the benchmark selects them.

`n_claims_range` is satisfied **constructively** — sprout depth-1 supporting
premises onto random conclusions until the lower bound is reached (then reject if a
base graph already exceeds the upper bound) — counting argument **claims**, not the
lowered splice/`D` helpers.

## Target a posterior value

`target_posterior` is reached by **bisecting the root prior**: the root is an
`IndependentEvidenceCPD`, so its posterior is monotone in its prior, and a bisection
in `[0.02, 0.98]` hits any reachable target to `posterior_tol` essentially exactly.
If the target is unreachable for a drawn structure (the prior alone cannot get
there), that attempt is resampled. This is the cheap, dependency-free path; it tunes
one parameter and may push the root prior outside the nominal structural range.

For a multi-parameter projected solve, `aspic/calibrate.py` (optional `[jax]` extra)
expresses the polytree's root posterior as a differentiable JAX forward pass and
runs projected gradient descent over the root's prior *and* edge LRs (other subtrees
held fixed), writing the result back. The same forward pass gives **sensitivities**
— `d p_root / d parameter` for every prior and LR via `jax.grad` — a per-parameter
importance signal. (Do not port the core to JAX; only this fixed-structure step.)
The value optimizer (`aspic/optimize.py`) keeps rule 1 of the strict
classification while it tunes: every strict edge carries the inequality
`prior(target) >= prior(source)` in the solve (`strict_order=True`), so a tuned
graph still passes the check it was generated under — the earlier tuning pass
inverted about one strict edge in six.

## The generation loop — hybrid (rejection now, optimization later)

```
for attempt in range(max_attempts):
    arg = propose(rng, structural)          # typed builder -> Argument
    bn  = arg.bn                            # compile (also validates)
    if screens_pass(arg, bn, targets):
        return arg
    # verbose: log which screen rejected this attempt
raise RuntimeError(hint_about_which_knob_to_relax)
```

v1 is pure rejection sampling, as in v32. Rejection is cheap near the centre and
expensive at the extremes (v32: <1% acceptance at target posterior 0.9). So the
spec commits to a **v2 constructive/optimization pass** for the targets that reject
poorly — e.g. solving edge LRs toward a desired root posterior, or a local search
on the manipulability range — added once we see which targets actually bind. The
loop's interface does not change; only `propose` gains a guided mode.

## D-separation: direct, with sharing as an opt-in

- **No-share (default, `share_prob == 0`):** fresh nodes per branch ⇒ d-sep group
  count `==` branch count, set directly. No rejection on the count, and the graph is
  a polytree.
- **`share_prob > 0`:** an *extra* (non-depth-realizing) sub-argument may **reuse an
  existing eligible node** instead of a fresh one — one mechanism that yields both
  shapes: reuse *within* a branch is the `A1, A2`-from-`P` diamond (more inputs, same
  group count), and reuse *across* branches collapses two groups into one. Either way
  it is *correlated evidence*, the intended hardness knob. Eligibility: matching role,
  not the root, not already a source of the target, not an ancestor of it (so the
  directed graph stays acyclic — the one-edge-per-pair and no-cycle rules), and never
  across an undercutter-subgraph boundary (sharing works normally *within* an
  undercutter subgraph, but a finished subgraph is walled off, so no share edge
  ever crosses into or out of one). Sharing makes a real
  undirected cycle (`circuit_rank ≥ 1`), so the d-sep count is then **measured**
  (`metrics.d_separated_groups`) and screened with `DifficultyTargets.d_sep_groups`.

## Inference and the loopiness safety check

In the no-share + disjoint-undercut default the compiled graph is a **polytree**
(`circuit_rank == 0`), where `LoopySolver` is *exact* and linear — so the generator
screens with it, **not** `ExactSolver`, whose `2**n` cost hangs on a 30-node
generated graph. (The `Argument` handle is now polytree-aware: it uses `LoopySolver`
when `is_polytree(bn)`, else `ExactSolver`, so serialization scales too.) Sharing,
or a non-disjoint undercut, creates a real loop (`circuit_rank ≥ 1`) where loopy BP
is approximate and the handle silently falls back to `ExactSolver` — so keep those
graphs small and always report `circuit_rank`.

## Dependencies and build order

- **Buildable against the current code:** the proposer, the branch-level API, and
  the cheap screens (posterior via `ExactSolver`; d-sep count `==` branch count in
  no-share; depth structural). No metrics needed for the default path.
- **From the metrics layer (`metrics.md`):** `d_separated_groups` (count + sizes in
  share mode, and the serialized `input_groups_sizes`), `max_depth` / `upstream_size`
  (structure), `circuit_rank` / `is_polytree` (loopiness) — owned by the metrics
  session; `posterior_range` / `manipulability` / `posterior_gap` /
  `group_log_odds_deltas` / `concentration_gini` (difficulty + manipulability) —
  owned here, in `metrics/difficulty.py` + `metrics/manipulability.py`.
- The difficulty-targeted screens come online as that metric set lands; the
  structural generator does not wait on them.

## Not yet (planned)

- **Scaling `share_prob` safely.** Sharing leaves the polytree regime, so screening
  and serialization fall back to the exact `2**n` solver — fine for small graphs.
  The [topology zoo](topology_zoo.md) now validates that on the loopy graphs the
  generator produces, loopy BP always converges and stays within ~4% of exact (and
  is exact on polytrees) — so the approximate solver is the route for large
  correlated-evidence graphs, with that bounded error as the budget. What remains is
  characterising error at *larger* loop scale (long / many loops) than the exact
  oracle can reach.
- **Full-graph JAX calibration.** `calibrate_posterior` currently writes back the
  root's prior and edge LRs; a projected solve over *every* subtree's parameters
  needs the splice/`D` ↔ authoring-layer write-back mapping.

## Open questions

- Which difficulty axes are the benchmark's **primary dials** (manipulability,
  posterior gap, d-sep count, depth / size, concentration)?
- Exact vs outer-bound `posterior_range` in the screen loop — likely outer bound for
  screening, exact for the final emitted label.

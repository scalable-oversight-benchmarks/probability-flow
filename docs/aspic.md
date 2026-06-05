# SPEC: the ASPIC layer (M4)

The ASPIC layer compiles a typed argument graph into a core Bayesian network.
All argumentation vocabulary lives here; `core/` stays free of it. You build an
argument out of premises, conclusions, and attacks, call `compile()`, and get an
ordinary `BayesianNetwork` to query with `ExactSolver` or `LoopySolver`.

The compile semantics are settled (the conversations behind them are recorded in
`docs/ROADMAP.md`, `docs/DECISIONS.md`, and the undercut writeups in
`old_notebooks/undercut/`). What this spec fixes is the authoring API and the
lowering, and it flags the decisions still open with recommendations.

## What compiles to what (settled)

| Argument construct | Core lowering |
|---|---|
| Ordinary premise, credence `c` | `Node(prior=c)`, no inputs |
| Axiomatic premise | `Node(prior=1.0)`, no inputs, cannot be undermined |
| Conclusion (defeasible inputs only) | `Node(prior=p)` with `IndependentEvidenceCPD` |
| Support edge (`lr > 1`) | `conclusion.add_input(source, lr=lr)` |
| Rebut edge (`lr < 1`) | same mechanism, `add_input(source, lr=lr)` |
| Undermine (`lr < 1` on a premise) | the premise becomes an `IndependentEvidence` node: `prior=c` plus the underminer as an `lr<1` input |
| Strict edge into a conclusion | parent-divorcing (below) |
| Undercut on an edge | a spliced connector node (below) |

Support and rebut are the same edge; they differ only in whether `lr` is above or
below 1. They are separate names in the API for readability and so we can
validate the sign.

### Strict edges: parent-divorcing

A conclusion `C` with any strict input is lowered by splitting it in two:

- a hidden node `D = IndependentEvidenceCPD(prior = C.prior)` carrying all of
  `C`'s defeasible inputs (its support and rebut edges), and
- `C = NoisyOr(leak = 0)` whose inputs are each strict input at `activation = 1`
  and `D` at `activation = 1`.

Then `P(C = 1 | any strict input on) = 1` (genuinely strict, a rebut cannot pull
it down), and `P(C = 1 | all strict off) = P(D = 1)`, the defeasible combination.
A conclusion with no strict inputs skips this and is just `D`. A conclusion with
strict inputs but no defeasible support still gets a `D`, which then carries only
the prior.

### Undercut: the connector splice

An undercut `U` on the edge from `E` to `C` (a defeasible edge carrying `lr = L`)
splices an operative-evidence node into that edge:

- `X = AND-NOT(E, U)`, a `TabularCPD` over `[E, U]` with `X = 1` iff `E = 1` and
  `U = 0`, and
- the edge is rewired so `C` (or the hidden `D`, if `C` divorces) takes `X` with
  `lr = L` in place of `E`.

`U` is an ordinary node in the graph with its own sub-argument, so inference
resolves its credence; nothing is pre-computed. This is the posterior-mixing
("valid or void") model, the deliberate departure from the harmonic collider,
derived in `old_notebooks/undercut/undercut_connector.tex`. `tau = 1` (full
neutralization) is hard-coded. Several undercutters on one edge are first
combined by an upstream `NoisyOr` (activation 1) into a single `U`, so the splice
stays one node. Undercutting a strict edge is rejected.

## Authoring API (proposed)

A dedicated builder in `aspic/` that emits core nodes. Handles returned by the
builder carry their compiled `Node`, so you query results through them.

```python
from probability_flow import LoopySolver
from probability_flow.aspic import Argument

arg = Argument()

# premises
witness = arg.premise("Witness ID", credence=0.8)     # ordinary, underminable
statute = arg.axiom("Statute applies")                # axiomatic, credence 1

# conclusion with defeasible support and rebut
guilty = arg.conclusion("Guilty", prior=0.5)
e_witness = guilty.support(witness, lr=9)             # argument for (lr > 1)
e_alibi   = guilty.rebut(arg.premise("Alibi", 0.6), lr=0.3)  # argument against

# strict edge: if guilty then necessarily liable
liable = arg.conclusion("Liable")
liable.strict(guilty)

# undermine a premise with its own sub-argument
lied = arg.conclusion("Witness lied", prior=0.2)
lied.support(arg.premise("Recanted later", 0.7), lr=4)
arg.undermine(witness, by=lied, lr=0.2)

# undercut the witness -> guilty inference
directed = arg.conclusion("Lineup was directed", prior=0.3)
directed.support(arg.premise("Officer ran lineup", 0.9), lr=6)
arg.undercut(e_witness, by=directed)

bn = arg.compile()                                    # -> core BayesianNetwork
LoopySolver(bn).prob(guilty.node)
```

Key shapes:

- `arg.premise(name, credence)` and `arg.axiom(name)` create premise handles.
- `arg.conclusion(name, prior=0.5)` creates a conclusion handle.
- `conclusion.support(src, lr)` / `conclusion.rebut(src, lr)` add a defeasible
  edge and return an **edge handle**; `src` may be a premise or another
  conclusion (chaining). `conclusion.strict(src)` adds a strict edge.
- `arg.undermine(premise, by=conclusion, lr=...)` attacks a premise.
- `arg.undercut(edge, by=conclusion)` attacks an inference, taking the edge
  handle returned by `support`/`rebut`.
- `arg.compile()` returns a `BayesianNetwork`; handles expose `.node`.

The argument graph stays mutable until `compile()`, mirroring the core builder.

## The compiler

`compile()` lowers in passes, then defers to the core compiler:

1. Materialize each premise and conclusion as a bare `Node` (prior set).
2. For each conclusion, collect its defeasible edges; if it has strict edges,
   build the hidden `D` and rewire the defeasible edges onto `D`, then make `C` a
   `NoisyOr` over the strict inputs and `D`.
3. For each undercut, combine its undercutters into one `U` (a `NoisyOr` if more
   than one), build the `X = AND-NOT(E, U)` splice node, and rewire the attacked
   edge's source from `E` to `X`.
4. For each undermine, turn the target premise into an `IndependentEvidence` node
   and add the underminer as an `lr < 1` input.
5. Wire all remaining defeasible edges as `add_input(src, lr=...)`.
6. Call `target.compile()` on the core graph and return the `BayesianNetwork`.

Validation at compile: the graph is a DAG (the core compiler already checks);
support `lr > 1`, rebut `lr < 1`; undermine targets an ordinary premise, not an
axiom; undercut targets a defeasible edge, not a strict one; binary nodes only.

## Open questions

1. **API surface.** A dedicated `aspic/` builder (above) versus extending the
   `Node` builder with ASPIC-typed methods. *Recommend the dedicated builder*: it
   keeps domain vocabulary out of `core/`, which is principle 5, and lets the
   argument API validate things (lr signs, axiom undermining) that the core
   should not know about.

2. **Support and rebut as separate methods.** One signed method
   (`edge(src, lr)`, `lr < 1` means attack) versus distinct `support` / `rebut`.
   *Recommend distinct*, lowering to the same edge, with `support` asserting
   `lr > 1` and `rebut` asserting `lr < 1`. It reads as argumentation and catches
   sign mistakes; the cost is two thin methods.

3. **Naming an edge for undercut.** Edge handles returned by `support`/`rebut`
   versus naming endpoints (`undercut(from_=witness, to=guilty, by=...)`).
   *Recommend edge handles*: unambiguous when a source feeds several
   conclusions, and it makes "an undercut attacks one inference" literal.

4. **Axiom versus ordinary premise.** Distinct constructors (`axiom` vs
   `premise(credence=...)`) versus a single `premise` with `credence=1.0` meaning
   axiomatic. *Recommend distinct constructors*: axioms are not undermine-able,
   so the distinction is semantic, not just a credence value, and the compiler
   should be able to reject undermining one.

5. **Conclusion prior.** What is `P(conclusion)` before any support fires.
   *Recommend a settable `prior`, default `0.5`*. A lower default (a claim is
   disbelieved until argued for) is defensible; flagging it because it changes
   every conclusion's baseline. Open for your call.

6. **Disjointness of undercut branches.** The splice is exact only if the
   undercutter shares no premises with the edge it attacks. *Recommend assume,
   and warn*: detect a shared premise at compile and emit a warning naming it,
   rather than silently losing exactness or hard-failing. (Recorded as a drift
   source already.)

7. **Undercutting a strict edge.** Reject versus allow-but-unused. *Recommend
   reject* with a clear error: a strict inference that an undercut can defeat is
   not strict. Easy to relax later if a use appears.

8. **Visibility of the splice and hidden nodes.** The divorced `D`, the combined
   `U`, and the splice `X` are compiler-internal. *Recommend hiding them*: they
   do not appear in the argument API, only in the compiled `BayesianNetwork`
   (with derived names like `"Guilty/defeasible"` for inspection). The user names
   only premises, conclusions, and attacks.

9. **Querying.** Handles carry `.node`, so you query the compiled BN through
   them. *Recommend also a convenience* `arg.belief(handle, solver=...)` once the
   shape settles, but start with `.node` and an explicit solver.

10. **Package and class names.** `aspic`, with `Argument` as the builder.
    *Recommend `Argument`* (the object you build and compile) over
    `ArgumentGraph`; open to preference.

## Validation

- Each construct lowers to the expected core structure (unit tests on the
  compiled graph: a strict conclusion is a `NoisyOr` over a divorced `D`; an
  undercut edge gains an `AND-NOT` splice).
- Numerical: reproduce the connector numbers from `undercut_connector.tex` (the
  `0.70`-at-`u=0.5` line), strict behavior (a strict input forces the conclusion,
  a rebut cannot defeat it), and a full worked argument end to end against
  `ExactSolver`.
- Multiple undercutters on one edge reduce (via the upstream `NoisyOr`) to the
  single-undercut result when only one is active.

## Module layout

```
aspic/
  __init__.py        # re-exports Argument
  argument.py        # Argument builder; premise / conclusion / attack handles
  compile.py         # lowering passes to core Nodes + CPDs
  tests/             # (or under the top-level tests/)
```

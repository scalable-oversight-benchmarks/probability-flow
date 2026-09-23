# Causal-graph JSON format, v1.0

*Named `causal-graph-format`, not `graph-schema`: this document says plainly
that there is no machine-checkable schema and that validation is prose, so a
file called `schema` would promise something it opens by disclaiming.
`serialization` was rejected too — it names the mechanism rather than the
artifact.*

Implemented. `graph.to_json()` and `CausalGraph.from_json(text)`.
Two worked documents:

- [`examples/spare-key-example.json`](../examples/spare-key-example.json) —
  *Did someone take the spare key?* Exercises every feature of the format.
- [`examples/speeding-camera.json`](../examples/speeding-camera.json) — the
  speeding-camera graph from Gabriel's validated figures. **Externally
  validated**: the same model exists independently of this library, and
  `tests/test_speeding_camera.py` enumerates that original specification
  directly and checks every posterior against it, before and after a round-trip.

---

## Two things that break a 0.x reader

Everything else is additive. These two are not.

**1. There is no `prior` field.** A prior is the zero-parent CPD. Every variable
has exactly one CPD whose conditioning set is exactly its parents; a parentless
variable's CPD has no parents and one row. In 0.x an interior node's `prior` held
`P(node | all parents false)` — a table entry under a misleading name.

**2. There are no node types.** Nothing marks a variable as the hypothesis, the
target or the root. Which variable you ask about is an argument to the query, so
**the hypothesis is never serialised**. `root` means parentless and nothing
competes for the word. 0.x wrote `type: "root"` for the *debated* node.

---

## Document

```json
{
  "format": "probability-flow/causal-graph",
  "version": "1.0",
  "name": "Did someone take the spare key?",
  "produced_by": {
    "library": "probability-flow 1.0.0.dev0",
    "generator": "examples/build_example.py",
    "seed": 20260923
  },
  "variables": [ ... ],
  "edges":     [ ... ],
  "cpds":      [ ... ]
}
```

`produced_by` is free-form provenance: library version, generator identity, and
**the seed where one exists**. The seed is what makes *"regenerate the affected
twelve"* possible instead of *"regenerate everything"*.

Reject a document whose **major** version you do not know. Adding a CPD union
member, an edge kind, or an optional field is a minor bump and stays readable;
removing or repurposing a field is a major bump.

## Identity

**Nodes carry a stable opaque `id`, and every reference uses it.** `name` and
`description` are *content*, never identity.

That split exists for one reason: **the decorator writes both of those fields.**
The NL wrapper writes the proposition as the `name` and a story giving additional
context as the `description`. Identity is untouched by decoration, so
**decoration is non-destructive by construction** rather than loudly-failing.
Renaming every node in a document breaks nothing — there is a test for exactly
that.

**Edges are never referenced at all.** Nothing points at an edge: a gate names
the *parent* whose weight it selects, and the edge is implicit in (that parent →
this child). Pairs identify edges uniquely because a node cannot be both an
ordinary parent and a gate for another parent of the same child — that is not
allowed, and it is the condition that would force edge ids later if it ever
changed.

## Variables

```json
{"id": "v2",
 "name": "Weather that afternoon",
 "description": "Recorded by the station two streets away. Heavy rain keeps people indoors and makes the side door swell shut.",
 "states": ["clear", "rain", "storm"]}
```

- `id` is stable and opaque. Never rewrite it; never derive meaning from it.
- `name` and `description` are decorator-written content. `description` is
  optional.

- `states` is an **ordered array of literals** — booleans, strings or numbers.
  Order is meaningful: it indexes CPD rows and orders every distribution.
- Binary variables use JSON `true`/`false`. Those *are* the states, not labels
  for them.
- **`null` is reserved and is not a legal state.** That is what makes the
  observation encoding total.
- At least two states, no duplicates. Note `true` and `1` collide as states.
- **States are referenced by value, never by position.** A key of `1` on
  `[10, 20, 30]` means the state `1`, which does not exist — an error, not "the
  second state".

### Observation

```json
{"id": "v2", "name": "Weather that afternoon",
 "states": ["clear", "rain", "storm"], "observed": "rain"}
```

`observed` is **one of the variable's own states, or `null`** for "nobody
looked". There is no third case; omitting the field means `null`.

**Two observation models, and you will want both.** The `observed` field above is
*stateful* — it belongs to the document and is what most basic applications want.
Separately, a consumer may carry an **overlay**, a plain `{id: outcome}` mapping
applied at query time without mutating anything. `posterior(observations=...)`
already does exactly this, and `{id: null}` in an overlay means "treat this one
as unobserved for this query".

That matters for the reveal game: **a reveal sequence is one graph document plus
N overlays, not N documents.** Do not serialise a document per reveal step.

`null` is not a synonym for `false` — "we have no witness" and "the witness says
no" move a posterior in opposite directions.

### Evidence nodes

A virtual-evidence node is a **childless** variable **designated** as the
instrument of its parent. The designation is not derivable from topology, so it
is stored.

```json
{"id": "v13",
 "name": "The key was taken from the drawer:locksmith",
 "states": ["no marks", "inconclusive", "fresh scratches"],
 "evidence_for": "v6", "label": "locksmith",
 "observed": "fresh scratches"}
```

A variable carries **at most one**, and that is a modelling constraint rather
than a namespacing convenience: virtual evidence models the uncertainty of
*observing* a variable, not additional facts about it. Two eyewitnesses are two
explicitly modelled eyewitness variables, each with its own channel — what you
know is that they *said* they witnessed it. The node name is
`"{parent}:{label}"`.

## Edges

```json
{"source": "v6", "target": "v13", "kind": "causal"}
{"source": "v0", "target": "v5", "kind": "constitutive"}
```

Note both endpoints are **ids**, never names.

`kind` is `"causal"` or `"constitutive"`. The set is open by design — **reject an
unknown kind rather than assuming it is causal.**

### The constitutive invariant

A node's incoming edges are **either all constitutive or none are**. A
**definitional** node is one whose incoming edges are constitutive; it carries no
prior, needs at least one constituent, may have outgoing causal edges and may
carry an evidence node. What it may not have is an incoming *causal* edge.

**Zeros in a definitional node's CPD are exactly `0.0`.** The emitter enforces
this, so a document cannot violate it. Non-zero entries are unconstrained and may
be fractional — `2/3` is legitimate, and a constitutive CPD is *not* required to
be all-integer. Why the zeros matter and the fractions do not: perturbing a
fractional entry by `0.01` moves a deductive answer by `0.00e+00`, while
perturbing a zero by `0.001` can move it by `0.600`.

## CPDs

One per variable, as a **tagged union**:

```json
{"variable": "v4",
 "cpd": {"type": "table",
         "parents": ["v2", "v3"],
         "rows": [[[0.8,  0.2 ], [0.55, 0.45], [0.4,  0.6 ]],
                  [[0.9,  0.1 ], [0.75, 0.25], [0.65, 0.35]],
                  [[0.95, 0.05], [0.9,  0.1 ], [0.85, 0.15]]]}}
```

`v4` is *the side door was unlocked*, indexed by `v2` (weather: clear/rain/storm)
then `v3` (hour: 9/13/17). Every reference is an **id**.

- `parents` is **declared here**, in the order `rows` is indexed, and must equal
  the variable's incoming edge sources. Declaring it in the same object is what
  makes row order unambiguous without depending on edge order.
- `rows` is nested by parent in `parents` order, `len(states)` deep. The leaf is
  a **full distribution over the child's states** in `states` order, summing to 1
  within `1e-6`. Rows are taken **as given**, not renormalised.
- A zero-parent CPD has `"parents": []` and a single leaf — the prior.

### `independent_evidence`

```json
{"variable": "v5",
 "cpd": {"type": "independent_evidence",
         "parents": ["v2", "v3"],
         "baseline": 0.02,
         "weights": {"v2": 1.5154639175257731, "v3": 1.0},
         "gate": {"source": "v3", "modulates": "v2",
                  "weight": 441.00000000000006}}}
```

Verbatim from the speeding-camera document: `v5` is *the camera recorded a
violation*, `v2` the car's speed, `v3` the camera's calibration. The calibration
gates the speed edge — a miscalibrated camera records much the same thing
whatever the car was doing. The long weights are **derived odds ratios**, not
rounding artifacts.

Additive in log-odds, with one edge multiplexed by a gate:

```
logit P(child) = logit(baseline) + SUM_i s_i log LR_i
                                 + s_A log( gate ? LR'_A : LR_A )
```

- `baseline` is P(child) with every parent absent. Strictly between 0 and 1.
- `weights` maps each parent to its likelihood ratio. A parent with weight `1.0`
  contributes nothing on its own, which is the usual case for a pure gate.
- **The gate is an ordinary parent edge.** What makes it a gate is `modulates`,
  naming the edge whose weight it selects. That annotation is **not derivable
  from the numbers** — "G gates A" and "A is irrelevant" produce identical
  tables — so it is stored.
- **Hard gating is `weight: 1.0`, not `0`.** The gated edge then contributes
  nothing, which is what removing a reason means. A weight of `0` is refused: it
  would mean `log 0`, and a `-inf` meeting a `+inf` from another edge is `nan`.
- Binary child and binary gate.

The `gate` field is **optional** — an ungated additive CPD is the same tag
without it.

**A gate node appears three times, and that is correct.** It is in `edges` as an
ordinary causal edge into the child, in this CPD's `parents`, and again inside
`gate`. Read cold that looks like duplication; it is not. The gate *is* an
ordinary parent — that is the whole topological claim — and the `gate` object
only adds the annotation saying which other edge it modulates. **A weight of
`1.0` in `weights` means "no independent effect, gating only"**: the gate
contributes nothing on its own and exists solely to select the other edge's
weight.

**At most one gate per node, and that is a constraint of THIS TAG's `gate` field
rather than of the format.** The distinction matters: as a format rule, a richer
gating CPD later would need a major version bump; as a property of
`independent_evidence`'s optional `gate`, a future tag carrying several gates is
simply another union member — a minor bump, additive, and your reader survives
untouched. This is the tagged union doing the work it was chosen for.

**Two undercutters on one conclusion: interpose a node.** The one-gate rule
excludes an ordinary shape — "A supports H but is undercut by U1; B supports H
but is undercut by U2". The expected encoding gives one of them its own node:

```
A -> H gated by U1 and B -> H gated by U2     not expressible
A -> A' -> H, with the gate on A -> A'        expressible
                                              leaving H free to carry U2
```

One extra node per extra undercutter, and the semantics are unchanged. **This is
the idiom, not a workaround** — expect to meet this shape and encode it this way.

**The union has two members, because `Table` and `IndependentEvidence` are the
CPD classes that exist.**
That is complete, not provisional: a placeholder is a field whose *meaning* might
change; this is a field whose *set of values* might grow. Adding
`{"type": "noisy_or"}` later invalidates nothing already written. **Reject an
unknown tag rather than guessing.**

**`"type": "table"` means AUTHORED as a table, never COMPILED to one.** The
writer never calls `as_table()`. A CPD class with no tag is refused outright
rather than flattened — flattening preserves every probability exactly while
destroying the structure, so nothing checking numbers would notice.

## Partial documents are legal

A variable with no CPD is simply absent from `cpds` and reloads without one.
Emitting a skeleton before the numbers exist is supported.

---

## Specified but NOT EMITTED

Read this before assuming absence means "not supported".

**Nothing, as of this version.** Gating was the one hole and it is now closed:
`independent_evidence` with a `gate` is implemented, emitted, and exercised by
the round-trip in both example graphs. Earlier drafts of this document said otherwise.

**Anything the example graph does not contain** is unexercised by the round-trip
even where the format above describes it. Notably: a *soft* gate (weight other
than `1.0`), a gate whose source also carries its own evidence weight, and any
graph larger than the example.

## What the example graph DOES exercise

All of this is validated by round-trip — on structure, on `type(cpd)`, and on
every posterior:

- a **definitional** node with **exact zeros** (exactly-one over three suspects)
- a **categorical** variable with non-boolean literal states (`clear/rain/storm`)
- a variable whose states are **numbers** (`9/13/17`)
- an **evidence node**, itself categorical, exercised in **all three observation
  states** — an outcome, another outcome, and `null`
- a **multi-parent CPT** with a declared cause order, 3×3 into a binary child
- a definitional node with an **outgoing causal edge**, and that effect observed
- an **`independent_evidence`** CPD **with a hard gate**, checked both for
  structure and for the gate still gating after the round-trip
- **both union members** in one document
- a **partial** graph, separately

These failure modes are pinned too: a near-zero in a definitional node is refused
by the emitter; a CPD class with no tag is refused rather than flattened; and a
truncated, version-mismatched, dangling-reference, unknown-kind, unknown-tag or
value-corrupted document yields **no graph at all** rather than a half-built one.

---

## Proposed — not decided by the code

1. **Field names.** `evidence_for`, `label`, `observed`, `format`, `version` are
   chosen here, not derived from the object model.
2. **Identity.** Names for nodes and `(source, target)` for edges, no id fields.
   A rename breaks references. Isolated in `serialize.node_ref` /
   `serialize.edge_ref` so it can be swapped in one place.
3. **Row encoding.** Nested by parent rather than flat in odometer order.
4. **Leaf encoding.** Every leaf is a full distribution, even for a binary child
   where one number would do.
5. **Graph-level `name`.** Display only.
6. **Whether `observed` may appear on both an evidence node and its parent.** The
   library allows observing any variable directly; both are emitted if both are
   set.

---

## Reservations

Written down because they are the things most likely to cost us later, and
because a format document that lists only its strengths is not usable for
planning.

### ~~Names as identity~~ — resolved

An earlier draft referenced nodes by name, which would have meant that
decoration — the consumer's main operation — invalidated every reference.
Identity is now a stable opaque `id`. Recorded because the reasoning is the
reason the field exists.

### The evidence node name still encodes a relationship

An evidence node is named `"{parent}:{label}"` while its parent is *also* stored
in `evidence_for` — two sources of truth for one fact. References use ids, so
this is now cosmetic rather than structural, but a variable whose own name
contains `:` still makes the name undecomposable, and a parent rename leaves the
child's name stale.

### Document size grows exponentially with fan-in

A `table` CPD writes every row. A binary child with ten parents is 1024 rows,
and the format has no compression. Avoiding that is precisely what structured
CPDs are for, and there is currently one (`independent_evidence`) covering the
additive case only. A table-heavy corpus will be large, and nothing warns you.

### There is no machine-checkable schema

Validation is prose. A reader implementor has to derive the rules by reading,
which is how two implementations drift. A JSON Schema alongside this document
would be worth writing before there are two readers.

### The document does not record what produced it

`version` is the *format* version. There is no library version, no generator
identity, no timestamp. If a bug is found later, there is no way to tell which
documents are affected. One optional `produced_by` field would fix it.

### What external validation covers, and what it does not

The speeding-camera document is checked against a model this library did not
produce, which is the only check of its kind here. It covers a definitional node
with exact zeros, a gated `independent_evidence` CPD reproducing a hand-written
four-row table to `1e-15`, and eight posteriors under different report
combinations. It does **not** cover categorical states, numeric states,
descriptions, or partial documents — those are only exercised against
probability-flow's own arithmetic.

### Not yet exercised

Soft gates (a weight other than `1.0`), a gate whose source also carries its own
evidence weight, and any graph larger than the example.

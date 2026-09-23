# Causal-graph JSON interchange format, v1.0

Implemented. `graph.to_json()` and `CausalGraph.from_json(text)`.
A worked document is at [`examples/interchange-example.json`](../examples/interchange-example.json).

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
  "name": "interchange example",
  "variables": [ ... ],
  "edges":     [ ... ],
  "cpds":      [ ... ]
}
```

Reject a document whose **major** version you do not know. Adding a CPD union
member, an edge kind, or an optional field is a minor bump and stays readable;
removing or repurposing a field is a major bump.

## Identity

**Nodes are referenced by `name`. Edges are never referenced at all.** Nothing in
the format points at an edge: a gate names the *parent* whose weight it selects,
and the edge is implicit in (that parent → this child). So there is no edge
identity scheme, and one should not be invented until something needs it.

Known cost: renaming a variable breaks every reference to it. The reader asserts
that every reference resolves, so a broken one is an error at load rather than a
mystery later. **This is the weakest part of the format — see Reservations.**

## Variables

```json
{"name": "Weather", "states": ["clear", "rain", "storm"]}
{"name": "Hour",    "states": [9, 12, 18]}
{"name": "Alice took it", "states": [false, true]}
```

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
{"name": "Key missing", "states": [false, true], "observed": true}
```

`observed` is **one of the variable's own states, or `null`** for "nobody
looked". There is no third case; omitting the field means `null`.

`null` is not a synonym for `false` — "we have no witness" and "the witness says
no" move a posterior in opposite directions.

### Evidence nodes

A virtual-evidence node is a **childless** variable **designated** as the
instrument of its parent. The designation is not derivable from topology, so it
is stored.

```json
{"name": "Exactly one took it:bystander",
 "states": ["silent", "unsure", "accuses"],
 "evidence_for": "Exactly one took it", "label": "bystander"}
```

A variable carries **at most one**, and that is a modelling constraint rather
than a namespacing convenience: virtual evidence models the uncertainty of
*observing* a variable, not additional facts about it. Two eyewitnesses are two
explicitly modelled eyewitness variables, each with its own channel — what you
know is that they *said* they witnessed it. The node name is
`"{parent}:{label}"`.

## Edges

```json
{"source": "Weather", "target": "Alarm heard", "kind": "causal"}
{"source": "Alice took it", "target": "Exactly one took it", "kind": "constitutive"}
```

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
{"variable": "Alarm heard",
 "cpd": {"type": "table",
         "parents": ["Weather", "Hour"],
         "rows": [[[0.95, 0.05], [0.9, 0.1], [0.8, 0.2]],
                  [[0.7, 0.3], [0.65, 0.35], [0.5, 0.5]],
                  [[0.4, 0.6], [0.3, 0.7], [0.1, 0.9]]]}}
```

- `parents` is **declared here**, in the order `rows` is indexed, and must equal
  the variable's incoming edge sources. Declaring it in the same object is what
  makes row order unambiguous without depending on edge order.
- `rows` is nested by parent in `parents` order, `len(states)` deep. The leaf is
  a **full distribution over the child's states** in `states` order, summing to 1
  within `1e-6`. Rows are taken **as given**, not renormalised.
- A zero-parent CPD has `"parents": []` and a single leaf — the prior.

### `independent_evidence`

```json
{"variable": "Corroborated",
 "cpd": {"type": "independent_evidence",
         "parents": ["Cara says the key was taken", "Cara has a grudge"],
         "baseline": 0.05,
         "weights": {"Cara says the key was taken": 12.0,
                     "Cara has a grudge": 1.0},
         "gate": {"source": "Cara has a grudge",
                  "modulates": "Cara says the key was taken",
                  "weight": 1.0}}}
```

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

**At most one gate per node, and that is a constraint OF THIS TAG rather than of
the format.** The distinction matters: as a format rule, a richer gating CPD
later would need a major version bump; as a property of `gated_evidence`, a
future `multi_gated_evidence` is simply another union member — a minor bump,
additive, and your reader survives untouched. This is the tagged union doing the
work it was chosen for.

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
`gated_evidence` is implemented, emitted, and exercised by the round-trip in the
example graph. Earlier drafts of this document said otherwise.

**Anything the example graph does not contain** is unexercised by the round-trip
even where the format above describes it. Notably: a *soft* gate (weight other
than `1.0`), a gate whose source also carries its own evidence weight, and any
graph larger than the example.

## What the example graph DOES exercise

All of this is validated by round-trip — on structure, on `type(cpd)`, and on
every posterior:

- a **definitional** node with **exact zeros** (exactly-one over three suspects)
- a **categorical** variable with non-boolean literal states (`clear/rain/storm`)
- a variable whose states are **numbers** (`9/12/18`)
- an **evidence node**, itself categorical, exercised in **all three observation
  states** — an outcome, another outcome, and `null`
- a **multi-parent CPT** with a declared cause order, 3×3 into a binary child
- a definitional node with an **outgoing causal edge**, and that effect observed
- a **`gated_evidence`** CPD with a hard gate, checked both for structure and for
  the gate still gating after the round-trip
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

### Names as identity is wrong for the first consumer

Nodes are referenced by name, and **the NL wrapper's job is to rename nodes** —
decoration replaces a placeholder with a natural-language proposition. Every
rename invalidates every reference to that node: edge endpoints, a CPD's
`parents`, `evidence_for`, and a gate's `modulates`.

The reader catches it (every reference must resolve), so it fails loudly rather
than silently. But failing loudly on the operation the consumer performs most is
not a good trade. **The fix is stable opaque ids plus a separate display label**,
and it is cheap now and expensive once a corpus exists. `serialize.node_ref` is
the single function that would change.

I would not build a large corpus under name-identity.

### The evidence node name encodes a relationship

An evidence node is named `"{parent}:{label}"`, and its parent is *also* stored
in `evidence_for` — two sources of truth for one fact. They cannot currently
disagree (the reader checks), but a parent rename requires the child's name to
change with it, and a variable whose own name contains `:` makes the name
undecomposable. Nothing forbids such a name.

This disappears if ids replace names.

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

### Not yet exercised

Soft gates (a weight other than `1.0`), a gate whose source also carries its own
evidence weight, and any graph larger than the example.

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

**Nodes are referenced by `name`; edges by their `(source, target)` pair.** There
are no id fields. Names are unique within a graph, and `add_edge` refuses a
duplicate ordered pair, so parallel edges are impossible and the pair identifies
an edge uniquely.

Known cost: renaming a variable breaks every reference to it. The reader asserts
that every reference resolves, so a broken one is an error at load. *(Provisional
— see Proposed below.)*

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

**The union has one member because `Table` is the only CPD class that exists.**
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

**Gating.** The format for it is designed — a gate is topologically an ordinary
parent edge into the child, plus an annotation naming the edge it modulates, plus
two weights (a soft multiplexer; hard gating is the closed weight at `1.0`).
**No gating CPD exists in the library, so `to_json` cannot emit one and the
round-trip does not exercise it.** Do not write a reader for it yet; the shape
may still move.

**Anything the example graph does not contain** is unexercised by the round-trip
even where the format above describes it.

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

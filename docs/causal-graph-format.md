# Causal-graph JSON format, v1.3

*Named `causal-graph-format`, not `graph-schema`: this document says plainly
that there is no machine-checkable schema and that validation is prose, so a
file called `schema` would promise something it opens by disclaiming.
`serialization` was rejected too — it names the mechanism rather than the
artifact.*

Implemented. `graph.to_json()` and `CausalGraph.from_json(text)`.
Two worked documents, with different jobs:

- [`examples/speeding-camera.json`](../examples/speeding-camera.json), the
  speeding-camera graph from Gabriel's validated figures. **Externally
  validated**: the same model exists independently of this library, and
  `tests/test_speeding_camera.py` enumerates that original specification
  directly and checks every posterior against it, before and after a
  round-trip. It is the canonical one for a definition and a gate, and it is
  small enough to read in full.
- [`examples/twelve-angry-men.json`](../examples/twelve-angry-men.json), the 1957
  teleplay as 51 variables and 58 edges. **The real-world one, at scale**: latent
  common causes where facts travel together without one producing the other,
  virtual evidence wherever a juror had to read something off a person, and
  `exactly` with `k: 1` over "the boy did it" and "somebody else did it". Its
  gates run both directions of the multiplexer, including two at
  `weight_when_gated: 0.0` and one at a negative weight.

Two things the format specifies that neither document happens to use: `observed`,
and a node declaring `states` (both are all-binary). Both are specified below and
tested against the library, and `tests/round_trip_fixture.py` exercises them in
one graph, which is what the round-trip tests read.

---

## Two things that break a 0.x reader

Everything else is additive. These two are not.

**1. There is no `prior` field.** A prior is the zero-parent CPD. Every variable
has exactly one CPD whose conditioning set is exactly its parents; a parentless
variable's CPD has no parents and one row. In 0.x an interior node's `prior` held
`P(node | all parents false)` — a table entry under a misleading name.

**2. There are no node types.** Nothing marks a variable as the hypothesis, the
target or the root. Which variable you ask about is an argument to the query.
`root` means parentless and nothing competes for the word. 0.x wrote
`type: "root"` for the *debated* node.

A document **may** record which question it was built to ask, in the top-level
`hypothesis` field added in 1.1. That is not a node type and does not soften the
rule above: `type: "root"` was refused because it claimed something about a
**node**, and `hypothesis` claims something about the **document's purpose**. The
variable it names carries no marking, behaves identically, and is written
byte-for-byte as it would be if nothing pointed at it — there is a test for
exactly that. Being the hypothesis remains a fact about the question rather than
about the causal structure; what changed is only the conclusion that therefore
nothing may write the question down.

---

## Document

```json
{
  "format": "probability-flow/causal-graph",
  "version": "1.4.5",
  "name": "Did the car exceed the speed limit?",
  "hypothesis": "v4",
  "produced_by": {
    "library": "probability-flow 1.4.5",
    "generator": "examples/speeding_camera.py"
  },
  "metadata": { },
  "engine_config": { },
  "variables": [ ... ],
  "edges":     [ ... ],
  "cpds":      [ ... ]
}
```

`produced_by` is free-form provenance: library version, generator identity, and
**the seed where one exists**. The seed is what makes *"regenerate the affected
twelve"* possible instead of *"regenerate everything"*.

**Compatibility is the first two numbers.** A `1.0.3` reader reads any `1.0.x`
document; neither reads a `1.1.x` one. The third number is reserved for changes
that cannot break a reader, so it never has to be consulted.

A change to the second number means **an older reader stops working on a newer
document** — whether by getting it wrong or by refusing it. The third number is
for changes where nothing happens to any reader at all, which is why it never
has to be consulted.

The two worked examples, which are the two additions this format has made:

`1.1` added `hypothesis`. A `1.0.x` reader predates the strict-key rule below, so
handed a `1.1` document it loads successfully and silently discards the
hypothesis. Loading-but-wrong is the outcome the version series exists to prevent.

`1.2` added `engine_config`. A `1.1.x` reader **rejects** it, loudly and by the
strict-key rule, rather than mis-reading it.

`1.3` renamed `likelihood_ratios` to `weights` and changed its unit from a raw
odds ratio to bits. This is the mis-reading case again and the worst instance of
it so far: a `1.2.x` reader finds no `weights` key, reads an empty dict, and —
because the `independent_evidence` arm does not cross-check its `parents` against
the edges — can build a CPD over the gate sources alone and answer queries about
it. A different model, silently. A removal-and-repurposing of one field would
have earned a minor bump on its own; this one would have earned it twice over.

*An earlier version of this paragraph claimed the second case would NOT need a
minor bump, on the grounds that a loud rejection is a safe failure. That is
wrong, and it was written here one version before the case arrived to disprove
it. A rejection is still a break: `1.1.0` would no longer read every `1.1.x`
document, which is precisely what the third number promises. Safe-failure and
no-failure are not the same thing.*

Adding a CPD union member or an edge kind still does not require one, because an
unknown tag has always been rejected **and a document containing one has always
been invalid** — no reader's behaviour changes.

The schema version and the package version are the same number, so that the two
cannot drift apart. `1.0.1` was the first real version; nothing was published
before it.

## Unknown keys are rejected

**A key this format does not define is an error, at the top level and on a
variable.** Not ignored, not preserved.

This is the rule the format already applied everywhere else, finally applied
here too. An unknown edge kind is rejected rather than assumed causal; an
unknown CPD tag is rejected rather than flattened; a reader that does not
implement gates *must reject the CPD, not skip the field*. Unknown keys were the
one place the format quietly did the opposite, and the cost was concrete: a
consumer writing `implicit_prior` directly onto a variable, or misspelling
`hypothesis` by one letter, got a document that loaded cleanly and said less
than it was written to say.

The practical benefit is that a typo in a producer's output surfaces on the
first read instead of never.

The complete sets:

- **Document:** `format`, `version`, `name`, `hypothesis`, `produced_by`,
  `metadata`, `variables`, `edges`, `cpds`.
- **Variable:** `id`, `name`, `states`, `description`, `observed`,
  `definitional`, `evidence_for`, `label`, `metadata`.

`metadata` is the single exception to the strictness, and it is why the
strictness is affordable: there is exactly one place to put anything this format
has no field for.

## `hypothesis`

```json
"hypothesis": "v6"
```

**Optional**, because a skeleton awaiting decoration has no question yet. A
document with no `hypothesis` is a complete and legal document.

**Validated.** The id must resolve to a variable in the same document, and a
reader must reject one that does not. That validation is the entire reason this
is a top-level field rather than a key inside `metadata`: `metadata` is opaque by
construction, so nothing in it can ever be checked, and a pointer nobody checks
is a dangling reference waiting to happen.

It may name any variable, including an evidence node. That is not a
recommendation, it is a statement about scope: nothing about being pointed at
changes what a node is.

See *There are no node types* above for why this is not one.

## `metadata`

```json
"metadata": {"implicit_prior": 0.3}
```

**Available at the document level and on every variable. It round-trips
verbatim, and this library ascribes no meaning to anything inside it.** It does
not validate the keys, the values or the shape. The one guarantee is that what
goes in comes out.

That is the point rather than a limitation. Every other field in this format is
strict, and strictness is only affordable because there is one unpoliced place
to extend. A consumer needing to annotate a graph has somewhere to do it that
neither requires a format change nor risks colliding with a future field.

Distinguish it from `produced_by`, which answers *what made this file*.
`metadata` answers whatever the consumer needs it to.

`implicit_prior` is the first real inhabitant: a reveal-game convention, carried
here and enforced by that harness. This library does not know the name and will
never act on it, which is exactly the relationship intended.

**One exception to canonical emission lives here.** Everywhere else, emission is
a function of the graph and the same graph built twelve ways gives one document.
Inside `metadata` the key order is the author's and is preserved as written.

Two reasons, and the second is the one that makes it not a close call. Imposing
an order on keys the library does not understand would be an opinion about
contents it has promised not to have. And sorting would be **lossy** for a
producer using an object as an ordered structure — which cannot be ruled out,
precisely because this format gave up the right to know what is in here.
Preserving cannot lose information; sorting can.

The exception is narrower than it sounds. It bites only on two graphs whose
metadata differs *only* in key order, which for machine-generated metadata means
never. And JSON objects are unordered by RFC 8259, so those two documents are not
semantically different — only their bytes are.

**If you produce documents and want them to diff and checksum cleanly, emit your
metadata keys in a stable order.** This library will preserve whatever order it
is given, and it is the only party that knows what the keys mean.

## `engine_config`

```json
"engine_config": {"max_log_odds": 100.0, "exact": true}
```

**Optional, and settings for the engine that answers queries about this graph.**
A real validated field rather than a corner of `metadata`, because the library
*reads* it, and `metadata` promises that the library reads nothing.

**`engine` and the budgets are honoured. `max_log_odds` and `exact` are not yet**
— the clamp and the approximate engine they configure are unbuilt, so those two
validate and round-trip and change no number.

**Leaving `engine_config` out entirely is the normal case.** Every key has a
default and the defaults are the right answer unless a consumer has a particular
reason otherwise, of which there are two: checking one engine against another, or
a budget different from this library's.

### Unknown settings here are preserved and ignored, not rejected

That is the opposite of the rule everywhere else, and it is not an exception to
it. The line is:

> **Reject what changes the meaning.** An unknown CPD tag, an unknown edge kind,
> an unknown top-level or per-variable key: a reader that ignores one computes a
> **different answer** and says nothing about it.
>
> **Preserve and ignore what changes only the method.** A reader that ignores an
> engine setting still computes the right number, more slowly or with a
> different tradeoff.

Applied strictly here, every new engine setting would be a schema bump, and a
document written for a newer engine would be refused by an older reader that
would have computed the correct answer anyway.

**The second half is a promise about what may be added here later, and it is the
part that can go wrong.** A setting whose absence changes the answer does not
belong in the ignorable category. It is either a validated key, as
`max_log_odds` is, or it lives somewhere else. The test is not *is it about the
engine*; it is *does ignoring it give a wrong answer, or only a slower or more
approximate one*.

### The settings this version knows

**`max_log_odds`** — the clamp, **in nats**. Nothing in a graph is truly exact: a
probability of `0` or `1` is fine to store and fine to author, and becomes `-C`
or `+C` at the conversion to log-odds rather than an infinity. This is `C`. So
`+C + -C = 0` and no infinity is ever constructed.

Nats, and that is not taste. Every logarithm in this library comes from
`math.log`, so the clamp is compared against sums of `log(LR)` with no
conversion. A parameter in bits puts a `1.4427` factor at every comparison,
which is the shape of a real bug elsewhere in this project: an epsilon of `1e-12`
saturating at `39.86` bits against a decided `100`.

**Validated, and not ignorable**, because a reader that ignored it and used its
own default would silently return different numbers. That is the *changes the
answer* side of the line above, inside the container whose other keys are on the
*changes the method* side. The two can coexist here as long as the distinction is
made per key rather than per container.

**`engine`** — which engine answers queries about this document: `auto` (the
default), `enumeration`, `elimination` or `junction_tree`. `auto` means elimination
for a single posterior and a junction tree for every marginal, and enumeration is
never chosen automatically: it is the oracle, measurably the slowest and the least
accurate of the three, and it stays selectable only so the others can be checked
against it.

An **unrecognised value warns and falls back to `auto`** rather than refusing. All
three engines agree to float tolerance, so a reader that does not know a name
still returns the right number by a different route, and refusing to answer a
question it can answer correctly would be the worse failure. Note the asymmetry
with the library's own `engine=` argument, which **raises** on a bad name: a
document may have been written against a newer version, where a call was typed a
moment ago.

**`max_factor_entries`, `max_clique_entries`, `max_joint_states`** — budgets, one
per engine, each a positive integer. They move the line between an answer and a
refusal rather than changing any answer. Three rather than one because they
measure different things: the largest clique elimination builds, every clique a
junction tree holds at once, and the whole joint enumeration sums.

**`exact`** — whether the caller requires an exact answer or will take a fast
approximate one. **There is no approximate engine**, so this changes nothing
today. Safe to ignore in the direction that matters: a reader that
ignores `false` and answers exactly has given a better answer, not a wrong one,
and an approximate answer announces itself in the result either way.

## Identity

**Nodes carry a stable opaque `id`, and every reference uses it.** `name` and
`description` are *content*, never identity.

That split exists for one reason: **the decorator writes both of those fields.**
The NL wrapper writes the proposition as the `name` and a story giving additional
context as the `description`. Identity is untouched by decoration, so
**decoration is non-destructive by construction** rather than loudly-failing.
Renaming every node in a document breaks nothing — there is a test for exactly
that.

*That claim was true of references inside a document and false of the library's
in-memory name index for longer than anyone checked: the index was built when a
variable was added and never updated, so after a rename a lookup by the current
name failed while the obsolete name still resolved. It is fixed and tested. Worth
stating because "non-destructive by construction" was said more than once while
the one operation the first consumer performs was quietly broken — the guarantee
was about the format, and it was being heard as a guarantee about the library.*

In the library, the id is also the subscript key: `g["v0"]` takes an id and
`g.by_name(...)` takes a display name, so the canonical in-memory accessor uses
the same key the document does.

**Edges are never referenced at all.** Nothing points at an edge: a gate names
the *parent* whose weight it selects, and the edge is implicit in (that parent →
this child). Pairs identify edges uniquely because a node cannot be both an
ordinary parent and a gate for another parent of the same child — that is not
allowed, and it is the condition that would force edge ids later if it ever
changed.

## Variables

```json
{"id": "v2",
 "name": "The car was travelling above 30 mph",
 "description": "The car's actual speed, independently of what any device recorded or what the limit happened to be."}
```

That one is binary, so it says nothing about its states. A variable that is not
binary declares them. The shipped document has no such node, so this is the
shape rather than a quotation from a file:

```
{"id": "...", "name": "Weather that afternoon",
 "states": ["clear", "rain", "storm"]}
```

- `id` is stable and opaque. Never rewrite it; never derive meaning from it.
- `name` and `description` are decorator-written content. `description` is
  optional.
- `definitional` is `true` on a definitional node and omitted otherwise. It is
  redundant and validated — see *The `definitional` label*.

- `states` is an **ordered array of literals** — booleans, strings or numbers.
  Order is meaningful: it indexes CPD rows and orders every distribution.
- **`states` is OMITTED on a binary variable, and absent means `[false, true]`.**
  Most propositions are binary and repeating the pair on every one of them was
  most of a document. A reader that does not implement the default sees a
  variable with no states, so implement it.

  This is the one defaulted field whose absence means something *structural*
  rather than neutral, unlike `leak`, `when` and `definitional`. The cost: a
  non-binary variable that omits `states` by mistake now reads as binary instead
  of raising. In a **complete** document that is caught immediately, because its
  CPD rows are the wrong width — `row () has 3 probabilities, expected 2`. In a
  **skeleton** there is no CPD to contradict it, and the mistake is
  undetectable. Documents written before this, which spell `[false, true]` out,
  still load.
- Binary variables use JSON `true`/`false`. Those *are* the states, not labels
  for them.
- **`null` is reserved and is not a legal state.** That is what makes the
  observation encoding total.
- At least two states, no duplicates. Note `true` and `1` collide as states.
- **States are referenced by value, never by position.** A key of `1` on
  `[10, 20, 30]` means the state `1`, which does not exist — an error, not "the
  second state".

### Observation

```
{"id": "...", "name": "Weather that afternoon",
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
{"id": "v8",
 "name": "The car was travelling above 30 mph:report",
 "evidence_for": "v2", "label": "report"}
```

A channel may have **more than two outcomes**, for an instrument that can come
back inconclusive. It then declares its `states` and its CPD gives one
distribution per state of the parent. No shipped document uses one, so here is
the shape rather than a quotation from a file:

```
{"id": "...", "name": "<parent>:assay", "label": "assay",
 "evidence_for": "...", "states": ["negative", "inconclusive", "positive"],
 "observed": "positive"}
```

A variable carries **at most one**, and that is a modelling constraint rather
than a namespacing convenience: virtual evidence models the uncertainty of
*observing* a variable, not additional facts about it. Two eyewitnesses are two
explicitly modelled eyewitness variables, each with its own channel — what you
know is that they *said* they witnessed it.

**The node's `name` is free text.** `add_evidence` generates
`"{parent}:{label}"` when it makes one, and the reader accepts whatever a document
says, because the parent is carried structurally in `evidence_for` and nothing
parses it back out of the name. A producer is free to put the observation in
words there, which is the one field a reader actually reads.

## Edges

```json
{"source": "v2", "target": "v8", "kind": "causal"}
{"source": "v2", "target": "v4", "kind": "constitutive"}
```

Note both endpoints are **ids**, never names.

`kind` is `"causal"` or `"constitutive"`. The set is open by design — **reject an
unknown kind rather than assuming it is causal.**

An edge takes two optional fields, mirroring a variable's:

```json
{"source": "v2", "target": "v5", "kind": "causal",
 "description": "A faster car is what trips the camera, when the camera works",
 "metadata": {}}
```

`description` is decorator-written content about the **relation** rather than
about either end: why this parent bears on this child, how strongly, in words.
**It is a field and not a key inside `metadata`, and that is load-bearing.** The
reveal game **carries `metadata` across** when it builds the graph a reader is
shown, as of 1.4.3, because decoration lives there: several wordings of one edge,
with one promoted into `description`. It used to be stripped, and the guarantee
that nothing in `metadata` reached a reader has been deliberately given up. The
boundary is now what a verbaliser puts in front of a reader rather than what the
graph holds, which is a weaker promise in a more honest place: a reader never saw
the document to begin with.

**Unknown edge keys are rejected**, as at the document and variable levels. That
was not always so, and the gap is worth stating because it was expensive: edges
were checked for an unknown `kind` and never for unknown KEYS, and the writer
rebuilt each edge from a three-key literal. So an extra key was accepted on read
and dropped on write with nothing raised, and a generator shipping worded edge
strengths lost every one of them and could not tell. An undecorated edge still
emits exactly `source`, `target` and `kind`, so existing documents are unchanged.

### Ordering is canonical, and a reader may rely on it

**Edges are emitted in variable-position order, target first then source** — the
edges into a node appear together, in the same order as `cpds`, where each entry
lists its `parents`. **`parents` follows the same order.**

This is a property of the writer, not a courtesy: it makes emission **a function
of the graph rather than of the order the graph was assembled in**, which is what
makes the round trip below a textual no-op. It was not always so. Edges were
emitted in insertion order, and because a reader must build an evidence node and
its edge together — before it can replay the document's edge list — an edge added
late came back early. The two shipped examples happened to be built
evidence-first and so round-tripped byte-identically, which kept a false general
claim green. A document built evidence-last did not.

A reader does **not** have to preserve this order internally, and nothing checks
that it did; it has to re-emit in it. Ordering carries no meaning beyond `parents`
indexing `rows`.

### The `definitional` label

A definitional node carries `"definitional": true`. Ordinary nodes omit the
field, as with every other defaulted value.

**THE EDGES REMAIN AUTHORITATIVE. THE LABEL IS REDUNDANT AND VALIDATED.** A
reader must compare the label against the constitutive-edge derivation and
**reject a mismatch** — not prefer one, not warn. A label that disagrees with the
structure is a malformed document, exactly like a dangling reference. A document
carrying no labels at all is still legal, because the label adds nothing the
edges do not already say.

**Except where the edges say nothing.** A node with **no incoming edges** is
*undetermined*, not determined ordinary: "all its edges are constitutive" is
vacuously true of nothing. There the label is the only information and is taken
at its word. That is not a loophole, it is the case the label exists for — a
skeleton declares a definitional node before wiring its constituents, and a
reader treating no-edges as *not definitional* would reject a document the
writer had just emitted.

This relaxes an earlier rule that the format carries no node types, and it is
worth being precise about why it does not reopen the `type: "root"` mistake.
That field meant *the debated node*, which is **not derivable from the structure
at all** — a foreign concept wearing a structural word, so nothing could catch it
drifting. `definitional` is the opposite: a redundant encoding of something
already derivable, and redundancy that is **checked** is a different object from
redundancy that is trusted.

Two reasons beyond consumer convenience:

- **It removes a global scan from every reader.** Definitional-ness was derivable
  only from the whole edge list, so a reader had to consult it before creating
  any node. That ordering constraint is now optional.
- **It is the only thing that works in a partial document.** A skeleton has no
  CPDs, so the CPD tag cannot help, and per-node there is no other answer.

> **`type: "definition"` is NOT a third encoding of the same fact, and must not
> be cross-checked against these two.** It says *this CPD is a predicate on a
> count*, which is a different claim from *this node is definitional*, and the
> two are independent in both directions:
>
> - a node with purely **causal** parents may carry a `logical` CPD — that is
>   a deterministic causal mechanism, and it is legal;
> - a **definitional** node may carry a `table` — legal, and both shipped
>   examples did until recently.
>
> So there are **two encodings of one fact** (edges and label, cross-checked) and
> a third field describing something else that merely correlates with it on the
> graphs we happen to ship. A test asserting all three agree would encode a false
> invariant and would fail on legal documents.

### The constitutive invariant

A node's incoming edges are **either all constitutive or none are**. A
**definitional** node is one whose incoming edges are constitutive; it carries no
prior, needs at least one constituent, may have outgoing causal edges and may
carry an evidence node. What it may not have is an incoming *causal* edge.

**A cell the definition makes impossible is normally exactly `0.0`, and nothing
enforces that.** Non-zero entries are unconstrained and may be fractional —
`2/3` is legitimate, and a constitutive CPD is *not* required to be all-integer.

The hazard is not leakiness; it is a near-zero **nobody chose**. With `C = A AND
B` at prior `p`, softening the impossible cells to `L` gives

```
P(A | C) = (p² + p(1-p)L) / (p² + (1-p²)L)
```

which depends on **`L / p²`** and on nothing else. So `1e-6` is not a safe
number or a dangerous one — it is `0.999998` at `p = 0.5` and `0.50` at
`p = 0.001`.
A *declared* leak is fine, because whoever wrote it can check it against that
ratio; an inherited `1e-12`, a float artifact, or a cell softened by a conversion
cannot be checked by anyone. Hence `logical` below, where you do not author
cells at all.

*Two earlier versions of this document got this wrong in the same direction, and
both are recorded because it is the obvious rule and someone will propose it a
third time. The first required the zeros to be exact with no exception, which
forbade a perfectly sensible slightly-leaky definition. The second kept a
**backstop** in the emitter that refused any cell in `(0, 1e-9)`. That was never
a decided rule — it was relayed as one from a single measurement where
`L / p²` happened to be 1 — and an absolute cutoff cannot express a condition on
`L / p²` at all. Measured: it accepted a graph whose answer was wrong by
`0.4995` and refused one wrong by `1e-10`. Exactly backwards. It is gone.*

So the only thing standing between a modeller and a near-zero nobody chose is
the ratio above, and `logical`, where cells are not authored at all. That is
deliberate: a writer cannot be protected from a number they meant to write.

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
  the variable's incoming edge sources as a **set**. Declaring it in the same
  object is what makes row order unambiguous without depending on edge order — a
  reader that holds parents in a different order permutes the rows rather than
  refusing the document. The writer emits them in variable-position order.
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
         "weights": {"v2": 0.59958, "v3": 0.0},
         "gates": [{"source": "v3", "modulates": "v2",
                    "weight_when_gated": 8.78460}]}}
```

Verbatim from the speeding-camera document: `v5` is *the camera recorded a
violation*, `v2` the car's speed, `v3` the camera's calibration. The calibration
gates the speed edge — a miscalibrated camera records much the same thing
whatever the car was doing. The long ratios are **derived odds ratios**, not
rounding artifacts.

Additive in log-odds, with one edge multiplexed by a gate:

```
logit P(child) = logit(baseline) + SUM_i s_i log LR_i
                                 + s_A log( gate ? LR'_A : LR_A )
```

- `baseline` is P(child) with every parent absent. Strictly between 0 and 1.

  > **`baseline` keeps its name, and `all_false_probability` would be worse.** It
  > *is* P(child | every parent absent) — but under the reveal game's log-odds
  > interpolation it **also absorbs the contributions of unrevealed parents**, so
  > naming it after the all-false corner would name only half of what it does. The
  > word is accurate precisely because it is not only that. Note this is specific
  > to **this** parameterisation: do not carry the meaning to `baseline` elsewhere.
- `weights` maps each parent to its **weight, in bits**: how far the child's
  log-odds move when that parent goes false to true, holding the others fixed. A
  parent at `0.0` contributes nothing on its own, which is the usual case for a
  pure gate. A **negative** weight is evidence *against*.

  > **A weight is not a likelihood ratio**, and the field used to be called one.
  > The old name misled because `baseline + Σ sᵢwᵢ` has the same shape as the
  > identity where log likelihood ratios sum to a posterior — but that identity
  > is about a credence computed from a node's independent *children*, which is a
  > different quantity at a different node. This one is a conditional log-odds
  > ratio.
  >
  > **It also closes a hazard this document used to flag and could not fix.**
  > When the field held ratios, they sat in the same object as `baseline` and
  > `leak`, which are probabilities, with nothing in the names to say so — and
  > `1.0` was the worst case, meaning *no effect* as a ratio and *certainty* as a
  > probability. A weight cannot be confused with a probability: it is negative
  > as often as not, it is unbounded, and its neutral value is `0.0`.
- **The gate is an ordinary parent edge.** What makes it a gate is `modulates`,
  naming the edge whose weight it selects. That annotation is **not derivable
  from the numbers** — "G gates A" and "A is irrelevant" produce identical
  tables — so it is stored.
- **Hard gating is `weight_when_gated: 0.0`.** The gated edge then contributes
  nothing, which is what removing a reason means.

  > This used to read *"hard gating is `1.0`, not `0`; a `0` is refused, because
  > it would mean `log 0`, and a `-inf` meeting a `+inf` from another edge is
  > `nan`."* The parameter is now already in log space, so the pathological value
  > does not exist and there is nothing to refuse but an infinity. A failure mode
  > left when the unit changed.
- Binary child and binary gate.

The `gates` field is **optional** — an ungated additive CPD is the same tag
without it.

**A gate node appears three times, and that is correct.** It is in `edges` as an
ordinary causal edge into the child, in this CPD's `parents`, and again inside
`gates`. Read cold that looks like duplication; it is not. The gate *is* an
ordinary parent — that is the whole topological claim — and the gate entry
only adds the annotation saying which other edge it modulates. **A weight of
`0.0` in `weights` means "no independent effect, gating only"**: the gate
contributes nothing on its own and exists solely to select the other edge's
weight.

> **Why a gate source appears in `parents` at all, at a weight of `0.0`.** It
> reads oddly and it is deliberate: **a gate IS a parent, topologically.** That is
> the whole claim that gating is not a new kind of edge — there is no `"kind":
> "gating"` and there does not need to be, because the topology is ordinary and
> only the annotation is new. `1.0` is how such a parent says *"I contribute no
> evidence of my own; I am here to select another edge's ratio."* A reader should
> not treat a `1.0` entry as redundant or drop it.

**One gate per EDGE, not per node.** `gates` is an array, and a node may carry
several so long as no two name the same `modulates`. So "A supports H but is
undercut by U1; B supports H but is undercut by U2" is written directly:

```json
"gates": [{"source": "v4", "modulates": "v2",
           "weight_when_gated": 0.0},
          {"source": "v5", "modulates": "v3",
           "weight_when_gated": 0.0}]
```

*This relaxes an earlier rule.* The field was a single gate object (singular,
not an array), and that
shape had to be encoded by interposing a node. It no longer does, and
*interposing a node* below is one row shorter as a result. Several gates may
share a `source` — one node gating two edges — but an edge takes at most one,
because two on one edge would need a combining rule and that is a modelling
decision rather than an arithmetic one. **Compound conditions go through an
upstream OR-node.**

**A reader that does not implement `gates` MUST REJECT the CPD.** It must not
skip the field. This is the one place the format can fail quietly: `gates` is an
*optional field inside a known tag*, so a gate-unaware reader drops it, is left
with a perfectly well-formed `independent_evidence` node, and raises nothing —
while the model it holds is a different model. Compare an unknown `type`, which
is rejected outright. **Both shipped documents contain gates**, so this is not hypothetical: ignoring
the field silently discards the calibration multiplexer in the
externally-validated graph, and two undercutters in the teleplay one.

**A gate is a multiplexer, not an attenuator.** `weight_when_gated` *replaces*
the edge's weight rather than scaling it, so gating **generalises undercutting**:

```
w' = 0.0                  hard gating -- the edge contributes nothing
|w'| < |w|                weakened
|w'| > |w|                STRENGTHENED
sign(w') != sign(w)       REVERSED -- a reason becomes a reason against
```

In bits the three cases read off the sign and the magnitude directly, which they
did not when this was a ratio and the reader had to hold `1` in mind as the
neutral point.

The speeding-camera document uses the strengthening case: calibration raises the
speed edge from `0.60` bits to `8.78`. The only constraint is that
`weight_when_gated` be finite.

### `logical`

```json
{"variable": "v9",
 "cpd": {"type": "logical",
         "operator": "exactly", "k": 1,
         "constituents": [{"node": "v3"},
                          {"node": "v4", "when": [false]},
                          {"node": "v7", "when": ["hot", "very_hot"]}],
         "leak": 0.0}}
```

The node **is** a predicate over its constituents. For definitional nodes this
replaces a hand-written table, and it is the reason the zeros rule above has a
clean answer: you do not author cells, so a perturbed cell is unrepresentable
rather than merely forbidden.

**Every operator is a predicate on the COUNT of satisfied constituents.** That is
what makes the set extensible without a version bump, and what makes the cost
polynomial rather than `2^D`.

| `operator` | `k` | satisfied when |
|---|---|---|
| `and` | — | `count == n` |
| `or` | — | `count >= 1` |
| `at_least` | required | `count >= k` |
| `exactly` | required | `count == k` |
| `at_most` | required | `count <= k` |

### Reading a definitional node's KIND

**A consumer reads `type` and `operator`; it never has to infer the kind from the
rows.** That is what this arm is for, and it is the difference between

```json
"cpd": {"type": "logical", "operator": "exactly", "k": 1, ...}
```

and eight rows of `0.0`/`1.0` from which "exactly one" has to be reconstructed
before the node can be put into English. Every shipped definitional node now
carries the operator, which is what
`test_every_definitional_node_in_EVERY_document_states_its_operator` holds in
place.

**So a definitional node SHOULD carry a `logical` CPD.** A `table` on a
definitional node stays legal — the emitter still checks its zeros — but it
withholds the one fact a natural-language wrapper needs, and generated graphs are
expected not to do it.

**Benchmark 1 scopes the generator to `and` and `or`, over boolean states
only.** All five operators are tagged and readable; `at_least`, `exactly` and
`at_most` are simply not emitted by the first generator, because verbalising a
`k` threshold well is harder than verbalising "all of" or "any of". That is a
scope decision about the generator, **not** a restriction on the format, and a
reader should accept all five.

**There is no `xor`, and `exactly` with `k: 1` is what to write instead.** `xor`
is `logical.Exactly(1)` only at `n = 2`; generalised past that it is *parity*, so over
three suspects it calls "all three did it" true. It is a special case of an
operator that is here, not an operator that is missing. An unknown `operator` is
rejected, and the reader names this case specifically.

- A **constituent** is a node plus the states that *satisfy* it. `when` is
  omitted when it is the default, `[true]` on a binary node; it is **required**
  on a multi-state node, where no state is obviously the satisfying one. The same
  field carries negation (`"when": [false]`) and membership
  (`"when": ["hot", "very_hot"]`) — one mechanism rather than two.
- **Order is not an input.** Every constituent names its node, so the reader
  matches by node and the authored order carries no meaning.
- `leak` is `P(node | the definition is NOT satisfied)` — the noisy-OR sense: a
  background route to the conclusion that does not pass through the definition.
  Omitted when `0.0`, which is the default and stays exactly representable. Read
  the zeros rule above before choosing a non-zero value; the number to check it
  against is the probability of the definition firing at all.
- **Exceptions — the definition holding but the conclusion failing — are not a
  parameter here.** Interpose a node: a pure conjunction `D` feeding
  `D' = D AND NOT X`. The reason is about what the benchmark is *for* rather than
  about parsimony: **an anonymous exception probability is a claim nobody can
  contest, whereas an exception node is a claim a debater can attack.** "The
  exception applies here" is exactly the move the protocol exists to elicit, and
  burying it in a CPD parameter takes it out of the game.
- **Only symmetric structure lives here.** The operator sees a count, so
  `A and (B or C)` is not expressible and is not meant to be — interpose a node.

### Partial reveal

**A partially revealed definitional node is the operator over the constituents
that are shown, and nothing else.** Not interpolated, not bounded: *A and B and
C, with only A and B revealed, becomes A and B.* The revealed subgraph is an
ordinary document with an ordinary `logical` CPD over fewer `constituents` —
nothing in the format marks it as partial, because nothing needs to.

> **Both families keep the hidden term; they differ in WHERE it is averaged,
> stated once because a reader will assume one rule generalises to the other.**
> An unrevealed **cause** of an `independent_evidence` node is folded into
> `baseline` in **log-odds**, which is exact rather than approximate: the
> exponent is linear in the parents' states, so `E[f] = f(q)` by linearity of
> expectation. An unrevealed **constituent** of a `logical` CPD has no exponent
> to interpolate into, so it is averaged in **probability space**. Two
> arithmetics, and which applies is fixed by the shape of the CPD.

**Every operator may be partially revealed**, and the result is a `table` over
the constituents that were shown. An unrevealed constituent is marginalised at
its implicit prior rather than dropped: dropping it would quietly assert that the
hidden constituent is *satisfied*, which is a stronger claim than a judge was
told.

A `k`-predicate is where that matters most. Every `k` ties its meaning to a
particular `n`: `exactly` with `k: 2` over three constituents and over two are
**different claims**. So rather than re-read `k` against a smaller denominator —
or refuse, which would make partial reveal a partial function — the unshown
constituent is averaged over. With two of three shown true and the third at
`q = 0.5`, `exactly` with `k: 2` comes back at `0.5`.
- A definitional node's arithmetic is exact and takes **no logarithm**, which is
  load-bearing rather than incidental: putting it into an additive log-odds form
  would make a ratio of zero `log 0`, and a `-inf` meeting a `+inf` is `nan`.

### `noisy_and` and `noisy_or`

```json
{"variable": "v9",
 "cpd": {"type": "noisy_and",
         "inputs": [{"node": "v3", "activation": 0.95},
                    {"node": "v4", "when": [false], "activation": 0.9},
                    {"node": "v7", "when": ["warm", "hot"], "activation": 0.8}]}}
```

```json
{"variable": "v5",
 "cpd": {"type": "noisy_or",
         "inputs": [{"node": "v1", "activation": 0.9},
                    {"node": "v2", "activation": 0.3}],
         "leak": 0.001}}
```

A conjunction and a disjunction that are allowed to misfire.

```
noisy_and:  P(child) = 0                     if any input is unsatisfied
                     = PROD_i activation_i   otherwise

noisy_or:   P(child false) = (1 - leak) * PROD over satisfied i (1 - activation_i)
```

- An **`activation`** is `P(this input does its job | this input is satisfied)`.
  It is attached to a **named input**, which is what makes it a claim a reader —
  or a debater — can attack.
- `inputs` uses the same constituent notion as `logical`: a node plus the
  states that *satisfy* it, `when` omitted for the binary default `[true]`.
- **`noisy_and` has no `leak`, deliberately.** The only leak a conjunction can
  carry without losing necessity is a *downward* one — all inputs hold and the
  conclusion fails anyway — which is the anonymous exception parameter ruled out
  of `logical` for a reason that applies here unchanged. `noisy_or`'s `leak`
  is the opposite object, an upward background cause, and is fine.
- **Necessity in `noisy_and` is hard at every activation**: any unsatisfied input
  gives exactly `0.0`, so a revealed unsatisfied conjunct refutes exactly. A
  `noisy_or` does **not** mirror that — a satisfied input gives only a lower
  bound, since unseen inputs could also be firing. Noise costs the disjunction
  its exactness and costs the conjunction nothing.

**These are not `logical` with a leak, and folding them together loses
information.** A `logical` is *deterministic* over a predicate on a **count**.
A noisy CPD is *probabilistic* over **per-input activations**. They agree in
exactly one corner — every activation `1.0` and no leak reproduces `and` / `or` —
and differ everywhere else: a `logical` CPD can say `logical.Exactly(1)`, which no noisy
gate can; a noisy CPD can say "B is required but delivers only 90% of the time",
which no `logical` can.

**The union has five members, because `Table`, `logical`, `noisy.And`,
`noisy.Or` and `IndependentEvidence` are the CPD classes that exist.**
That is complete, not provisional: a placeholder is a field whose *meaning* might
change; this is a field whose *set of values* might grow. Adding
`{"type": "noisy_or"}` later invalidates nothing already written. **Reject an
unknown tag rather than guessing.**

**`"type": "table"` means AUTHORED as a table, never COMPILED to one.** The
writer never calls `as_table()`. A CPD class with no tag is refused outright
rather than flattened — flattening preserves every probability exactly while
destroying the structure, so nothing checking numbers would notice.

## Interposing a node

**One idiom, and by now three places need it.** Where a CPD cannot express a
shape, the answer is a node rather than a richer CPD. Naming it once is the point
— the generator and the NL wrapper both meet these shapes, and left undocumented
each would invent its own answer.

| the shape | why the CPD cannot hold it | the encoding |
|---|---|---|
| an exception to a definition | `logical` has no exception parameter, deliberately | `D' = D AND NOT X`, with `D` the pure conjunction |
| nested structure, `A and (B or C)` | a `logical` CPD operator sees a count, not a tree | one `logical` per level |
| two conditions gating **one** edge | a gate is one-per-edge, and combining two is a modelling decision | an upstream OR-node, gated on that |

*A second undercutter on a different edge used to be on this list. It is not any
more:* `gates` is an array, so `A` gated by `U1` and `B` gated by `U2` on the same
conclusion is written directly. The row was removed rather than left standing.

It costs one node each time and changes no semantics. **This is the idiom, not a
workaround.** It also has a property worth naming: an interposed node is
*visible* — it can be observed, argued about and attacked, where a CPD parameter
cannot. For a debate benchmark that is a feature of the encoding and not merely a
consequence of it.

## Partial documents are legal

A variable with no CPD is simply absent from `cpds` and reloads without one.
Emitting a skeleton before the numbers exist is supported.

---

## Specified but NOT EMITTED

Read this before assuming absence means "not supported".

**`logical`, `noisy_and` and `noisy_or`.** All three are implemented,
emitted, reader-supported and covered by round-trip and semantic tests, but
**neither example graph contains one** — both predate them and write their
definitional nodes as explicit tables, which remains legal. So the arms are
exercised by the suite and not by the shipped documents. Treat them as
supported; treat the examples as not yet updated.

**`engine_config` and its settings.** The field validates and round-trips, and
nothing honours it: the engine it configures is not written. Neither example
carries one, because neither has a considered engine configuration to state and
inventing one would put settings in a shipped artifact that nobody chose. When
the engine lands, this paragraph is the thing to delete.

**`metadata`, at either level.** Implemented, emitted when non-empty, read back
verbatim, and exercised by the suite including a negative control that disables
the emitter and requires a test to fail. Neither example carries one, because
neither has anything to say in it and inventing a value to demonstrate a field
would put a number in a shipped artifact that nobody chose. So the round trip
covers it and the documents do not.

Gating was the other hole and it is closed: `independent_evidence` with `gates`
is implemented, emitted, and exercised by the round-trip in both example graphs.
Earlier drafts of this document said otherwise.

**Anything the example graphs do not contain** is unexercised by the round-trip
even where the format above describes it. Notably: a gate whose source also
carries its own evidence LR, and any graph larger than the examples. Soft
gates *are* covered — see *Not yet exercised* under Reservations, where that
claim was wrong for several days.

## What the example graph DOES exercise

All of this is validated by round-trip — on structure, on `type(cpd)`, and on
every posterior:

- a **definitional** node with **exact zeros**, carrying a `logical` CPD so
  its operator is readable (`exactly`, `k: 1`) rather than inferred
- a **categorical** variable with non-boolean literal states (`clear/rain/storm`)
- a variable whose states are **numbers** (`9/13/17`)
- an **evidence node**, itself categorical, exercised in **all three observation
  states** — an outcome, another outcome, and `null`
- a **multi-parent CPT** with a declared cause order, 3×3 into a binary child
- a definitional node with an **outgoing causal edge**, and that effect observed
- an **`independent_evidence`** CPD **with a hard gate**, checked both for
  structure and for the gate still gating after the round-trip
- **two of the three union members** in one document (`table` and
  `independent_evidence`; `logical` is in neither example)
- a **partial** graph, separately

These failure modes are pinned too: a near-zero in a definitional node is refused
by the emitter; a CPD class with no tag is refused rather than flattened; and a
truncated, version-mismatched, dangling-reference, unknown-kind, unknown-tag or
value-corrupted document yields **no graph at all** rather than a half-built one.

---

## Proposed — not decided by the code

1. **Field names.** `evidence_for`, `label`, `observed`, `id`, `description`,
   `format`, `version` are chosen here, not derived from the object model.
2. **Edge identity.** Nodes carry a stable opaque `id` — that part is **decided,
   not proposed**; see *Names as identity* under Reservations. What is still a
   choice is that **edges have no id** and are identified by their
   `(source, target)` pair, which means a graph cannot carry two edges between
   the same pair and an edge cannot be referenced from elsewhere in the document.
   Node references go through `serialize.node_ref`; there is deliberately no
   `edge_ref` counterpart.
3. **Row encoding.** Nested by parent rather than flat in odometer order.
4. **Leaf encoding.** Every leaf is a full distribution, even for a binary child
   where one number would do.
5. **Graph-level `name`.** What the graph is about, as a title or as the
   question under debate. Display only and never interpreted. Both shipped
   examples use a question, which is a convention of those documents rather
   than of the format.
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

### The evidence node name no longer encodes a relationship

RESOLVED. The reader used to REFUSE a name that was not `"{parent}:{label}"`,
which made it two sources of truth for one fact: the parent is also in
`evidence_for`. The reader now accepts any name. `add_evidence` still generates
the suffixed form, because what the library produces by default and what a reader
accepts are separate questions.

The reasons it had to go, beyond the redundancy. A variable whose own name
contains `:` made the name undecomposable, a parent rename left the child's name
stale, and the rule forced a proposition-length name plus a suffix into the one
field a reader reads. Nothing ever parsed the suffix back out.

### Document size grows exponentially with fan-in

A `table` CPD writes every row. A binary child with ten parents is 1024 rows,
and the format has no compression. Avoiding that is precisely what structured
CPDs are for, and there are now four: `independent_evidence` for the additive
case, `logical` for the deterministic count case, and `noisy_and` /
`noisy_or` for their probabilistic counterparts. Between them they cover the
node shapes we actually build, but **anything else still falls back to a table**
— an asymmetric multi-parent causal node most of all. A table-heavy corpus will
be large, and nothing warns you.

### There is no machine-checkable schema

Validation is prose. A reader implementor has to derive the rules by reading,
which is how two implementations drift. A JSON Schema alongside this document
would be worth writing before there are two readers.

### ~~The document does not record what produced it~~ — resolved

`version` is the *format* version, and an earlier draft noted that nothing
recorded the library version or the generator, so a bug found later could not be
traced to the documents it affected. **`produced_by` now exists and both example
documents populate it** — library version, generating script, and the external
source where there is one:

```json
"produced_by": {"library": "probability-flow 1.4.5",
                "generator": "examples/speeding_camera.py",
                "source": "elicit/docs/speeding_figures.pdf"}
```

It is a free-form object: emitted verbatim, read back verbatim, and no key is
required. What is still missing is a **timestamp**, and nothing obliges a writer
to populate the object at all — an empty `produced_by` is legal and is what a
graph built by hand will carry.

*This entry was stale for several days: the field shipped and the reservation was
never revisited, so the document claimed a gap it had already closed. That is the
more dangerous direction of staleness — a reader trusts a document's account of
its own limitations.*

### What external validation covers, and what it does not

The speeding-camera document is checked against a model this library did not
produce, which is the only check of its kind here. It covers a definitional node
with exact zeros, a gated `independent_evidence` CPD reproducing a hand-written
four-row table to `1e-15`, and eight posteriors under different report
combinations. It does **not** cover categorical states, numeric states,
descriptions, or partial documents — those are only exercised against
probability-flow's own arithmetic.

### Not yet exercised

A gate whose source **also carries its own evidential weight** — every gate in
both documents sits at `0.0` in `weights`, i.e. is a pure gate — and any graph
larger than the examples.

*Soft gates used to be on this list and should not have been.* The
speeding-camera gate carries `weight_when_gated: 8.78`, and it is not merely
soft but **enabling**: calibration raises the speed edge from `0.60` bits to
`8.78` instead of removing it. That is the externally-validated document, so it is the
best-evidenced behaviour in the repository, and the doc was calling it untested.
The hard case, `weight_when_gated: 0.0`, is carried twice by
`twelve-angry-men.json`, which also has one at a NEGATIVE weight: an edge that
argues for its child until the gate fires and then argues against it. Both
directions of the multiplexer are exercised by a document a reader can open, and
`tests/test_gating.py` covers the arithmetic.

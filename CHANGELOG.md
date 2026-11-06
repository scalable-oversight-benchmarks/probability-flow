# Changelog

## 1.5.0

### Changed, and this BREAKS SEED REPRODUCTION

- **A gated weight is now drawn SPIKE-AND-SLAB, and the default makes every gate a
  true undercut.** `p_pure` (default **1.0**) is the spike: with that probability
  `weight_when_gated` is exactly 0.0, so the premise stops carrying.
  Otherwise the slab, `w * U(*slab_fraction_range)` with
  `slab_fraction_range` defaulting to `(0.0, 1.0)`, an attenuation by a uniform
  fraction of **the modulated edge's own weight**.

- **WHY THIS IS A MINOR BUMP AND NOT A PATCH.** At `p_pure = 1.0` the slab draw is
  not taken, which shifts every subsequent draw in the stream. **A seed no longer
  reproduces the graph it produced under 1.4.x.** The graphs are not wrong and
  nothing silently changes meaning, but any artifact that records a seed under the
  old draw must be regenerated or marked as pre-break. The previous release shipped
  a breaking change in a patch and should not have. This one does not repeat it.

- **The slab is RELATIVE to the edge's weight, which is why
  `gate_weight_bits_range` is removed rather than kept.** An absolute range made
  the gated weight independent of the edge it modulated, so one setting was
  near-total defeat of a weak edge and a scratch on a strong one. A gate attenuates
  a specific edge, and "a fraction of whatever this edge was worth" is the claim.

- **SIGN REVERSAL IS NO LONGER REACHABLE BY DEFAULT, deliberately and reversibly.**
  A same-sign slab cannot cross zero. Under the retired absolute draw, 27.8% of
  gates reversed the sign of their edge, which was a property of that draw rather
  than a modelling choice. Widening the slab below zero ,  `slab_fraction_range =
  (-0.5, 1.0)`, makes reversal reachable again with no code change.

### Changed, and this also changes every generated graph

- **`GraphSpec.evidence_observed` now defaults to `True` rather than `"world"`.**
  Every virtual-evidence node in a generated graph is observed TRUE, instead of
  being observed according to the world the generator sampled. A reader of a
  generated document therefore starts with every instrument having reported,
  rather than with the subset the sampled world happened to trigger.

  This is a generation default, not a format change: `observed` was already a
  document field and still is. But it moves the numbers in every graph drawn
  after it, so a set built before and a set built after are not comparable even
  at the same seed.

### The SCHEMA version deliberately stays at 1.4.5

- **`serialize.VERSION` is the DOCUMENT FORMAT version and no document field
  changed**, so it does not move. The package version goes to 1.5.0 because the
  generator's DRAW changed. The format did not.
- I bumped both at first and it **stopped another seat within minutes.** The shared
  editable install means this working tree is what every interpreter on the machine
  imports, the reader's series check then refused all 1.4.x documents, and six of
  six committed benchmark graphs plus every run record stopped loading. Reverted
  after verifying all six load again.
- **A package version and a schema version answer different questions.** "Did
  behaviour change" and "did the file format change" are not the same question, and
  only the second one may refuse to read a file. A breaking change to a DRAW cannot
  justify refusing to read a document.

### Removed

- **`GraphSpec.p_hard_undercut`**, superseded by `p_pure`. It named one case of
  what is now a distribution, and the spike-and-slab form says what the draw is.
- **`GraphSpec.gate_weight_bits_range`**, superseded by `slab_fraction_range`.
  Passing either now raises.

## 1.4.5

### Removed, and this is a BREAKING CHANGE IN A PATCH RELEASE

- **`GraphSpec` no longer accepts `max_attempts` or `gate_size_range`.** Both
  were declared and never read, so passing either did nothing. Passing one now
  raises:

      GraphSpec(max_attempts=5)
      TypeError: GraphSpec.__init__() got an unexpected keyword argument 'max_attempts'

  Raising is the better behaviour and the removal is right. **Shipping it in a
  patch was not**, and the fault is in how this release was assembled rather
  than in the change: the version level was chosen by looking at one commit's
  diff instead of the diff between the tags, which is what a release is. Twelve
  commits shipped and the note described one of them.

  If you are pinned inside 1.4.x and construct a `GraphSpec` with either name,
  delete the argument. It was never doing anything.

### Added

- **`evidence_depth_tilt` on `GraphSpec`**, which makes the debate shape
  reachable rather than only the layout.
- **`variable.gates` and `variable.gate_sources`.** A gate source is a parent,
  so it appears in `parents`, and nothing in that list said which of them were
  there to gate. The only route was `cpd.gates`, which exists on the additive
  family and raises on the other three and on a node with no CPD yet, so
  walking a graph for its gates meant a try/except at every node. Both new
  properties are `()` on anything without gates.

### Fixed

- **`AtMost` could draw an illegal threshold** in generation.
- **`evidence_weight_bits_range` was not the range it produced**, because the
  weight is drawn first.
- **Provenance is now absent rather than wrong** where it cannot be determined,
  and records the spec alongside the seed. A seed without a spec does not say
  what was generated.

## 1.4.4

### Added

- **`variable.set_baseline(probability)`**, for changing P(a node) with every
  parent absent after the CPD is written.

  It takes a PROBABILITY, which is the unit `set_prior` takes and the unit the
  file format stores. There is no relative form and no `bits=` flag: a
  `shift_baseline(0.2)` beside a `set_baseline(0.2)` is two calls that read the
  same and mean different things, since `0.2` is a plausible probability and a
  plausible number of bits.

### Fixed

- **A removed id could be handed out again.** Removing a variable from the
  middle of a graph left a hole that the next auto-assigned id stepped past,
  but removing the LAST variable simply freed its id, and the next variable
  took it back. Anything still referring to the removed node then pointed at a
  different proposition, silently. Ids are retired on removal now.

- **Three more silent no-ops in the additive family.** `cpd.baseline`,
  `cpd.gates` and `Gate.weight_when_gated` all accepted an assignment, changed
  nothing and reported nothing, because the value every query reads is a
  derived copy. `baseline` was the worst: it read back as the number you had
  assigned, so the object agreed with you while going on answering the old
  question. All three raise now.

## 1.4.3

### Added

- **Structural editing.** `graph.remove_edge(cause, effect)` and
  `graph.remove_variable(variable)`, plus `cpd.set_weight(parent, bits)` for
  changing what an edge carries. Until now the library could only grow a graph,
  so every consumer who needed to drop a node edited the serialised form and
  read it back.

  Removal **asks the CPD to drop the parent** rather than rewriting its
  serialised form, because only the family knows its own shape. A caller
  patching the document has to know that `weights` is a dict and `gates` is a
  list and that a logical CPD keeps its inputs under `constituents` with no
  `parents` key at all. One measured consequence of getting that wrong: an
  orphaned gate re-creates the edge it names on the way back in, so the file
  said two parents, the graph had three, every posterior was unchanged, and
  nothing reported a problem.

  Ids are never renumbered or reused. A gate goes when either end of it does,
  with a warning. A family that cannot lose a parent without inventing
  something has its CPD cleared, which makes `check()` and every query fail
  until a new one is written.

- `IndependentEvidence.weights` is now read-only. Assigning into it changed
  nothing and reported nothing, because `_log_w` is what every query reads.
  Use `set_weight`.

### Added

- **The documentation site is published**, at
  <http://probabilityflow.com/docs/>, one directory per release with a version
  selector and a banner on any version that is not the newest. It replaces a
  hand-written page that described a version of the library which no longer
  existed. Until Netlify issues a certificate for the domain, that link is
  http and not https.
- **Figures.** The pages that describe a graph now draw one. `illustrations/build.py`
  writes them from the library into `docs/figures/`, so a figure cannot depict a
  graph the library would not produce, and three tests keep the embeds and the
  files in step.
- **An API reference**, at `docs/api/` and on the documentation site. Grouped by
  what you are doing rather than by which module a name lives in, with a section
  for the things you receive rather than construct, because ten exported names
  are returned to you and never called by anybody.

### Changed

- **The API reference is five pages** rather than one, indented under one
  section: graphs and CPDs, asking questions, saving and loading, drawing,
  generating, and the reveal game.
- **The reveal game has its own page**, and the formalism page no longer
  mentions it. It is an application built on the library rather than part of
  the formalism, and the benchmark's own vocabulary has been taken off the site
  entirely.
- **The formalism page says edges come in three kinds.** Gating used to be
  described as "not a third kind" on the grounds that the schema writes it
  `causal`. That is a fact about the schema. A gate is an edge with its own
  rules, and the page now says so and draws one.
- **The tutorial is on Colab** rather than rendered as a static page, so a
  reader can run it. `mkdocs-jupyter` is no longer a documentation dependency.

### Fixed

- **A fully revealed CPD came back as a table, losing its structure.** Nothing is
  hidden at a full reveal, so the restriction is the identity and flattening is
  pure loss: it preserves every probability exactly while destroying the operator,
  the constituent count and the per-input activations. On a real decorated graph
  that turned three `logical` CPDs into tables with every posterior still correct.
  A definitional node has no per-edge strength, so the operator and the count are
  the whole content of a sentence about a constitutive edge, and a consumer that
  lost them had to reach back into the source document for structure. `logical`
  and the noisy families now stay in family when nothing is hidden.

  A **partial** reveal still returns a table, and that is not an oversight: `and`
  over three constituents with two shown and the third at `q = 0.5` is `0.5` on
  the row where both hold, where an `and` over the two would be `1.0`. Tagging
  that `logical` would misdescribe the numbers.

### Fixed

- **An evidence node's `name` is free text.** The reader used to refuse any name
  that was not exactly `"{parent}:{label}"`, so a document naming its
  virtual-evidence nodes after the observation was rejected outright. The parent
  is carried structurally in `evidence_for`, which is what consumers use, and
  nothing parses the suffix back out of the name, so the rule enforced a format
  on the one field a reader reads in order to encode something the document
  already states. `add_evidence` still generates the suffixed form: what the
  library produces and what the reader accepts are separate questions. The
  integrity checks are untouched, so `evidence_for` must still name a real
  variable, an evidence node must still have a CPD, and it is still at most one
  per variable and never a constitutive target.

### Changed

- **`reveal.induce` now preserves `metadata`, on nodes and on edges.** It used to
  strip it. The guarantee that nothing in `metadata` reached a reader has been
  given up deliberately, because decoration lives there: several wordings of one
  edge at different levels of precision, with one promoted into `description`. A
  strip forced a consumer to choose a wording before inducing, and carrying it across
  lets them induce once and render the same subgraph more than one way.

  **The boundary moves rather than disappearing.** A reader never saw the document
  in the first place, only text produced from it, so what protects them is what a
  verbaliser emits. That is a weaker promise in a more honest place.

  Nothing inside `metadata` is validated, which is what makes it useful and what
  makes it the wrong place for anything a reader must not see. No number changes:
  an implicit prior is read off the source graph, so carrying it into the result
  cannot move an answer, and this is asserted rather than assumed.

## 1.4.2 (2026-10-12)

### Added

- **`edges[].description`**, first-class, mirroring `variables[].description`. It
  is content about the relation rather than about either end: why this parent
  bears on this child, how strongly, in words. It crosses into the graph
  `reveal.induce` builds, while an edge's `metadata` does not, and that split is
  the reason it is a field rather than a key inside `metadata`: the reveal game
  strips `metadata` as its ground-truth guard, so decoration kept there is
  removed exactly when it is wanted.
- `edges[].metadata`, the private container, completing the bargain the document
  and variable levels already struck.

### Fixed

- **An unknown key on an edge was accepted and silently dropped.** The document
  and each variable were checked against a key set, while edges were checked for an
  unknown `kind` and never for unknown keys, and the writer rebuilt each edge
  from a three-key literal. So an extra field survived a read, vanished on the
  next write, and raised nothing. A generator shipping worded edge strengths lost
  every one of them with no way to tell. Edges are now checked like the other two
  levels, and an undecorated edge still emits exactly three keys, so existing
  documents are unchanged.

- **The PyPI page's three sidebar links were dead.** `Homepage`, `Repository` and
  `Issues` all pointed at the source repository, which is private, so every one
  returned a 404 to anyone who found the package and clicked. That shipped with
  0.5.0 and was live until it was noticed. They are removed rather than
  redirected, because no link beats a dead link and there is no public issue
  tracker to offer while the repository is private. The long description and the
  author's email are the contact surface. A homepage goes back when there is a
  documentation site to point it at.
- **The README had no install instruction**, which is the first thing the page it
  renders on is for. It also opened on three sentences about this project's own
  branch layout, which says nothing to somebody who has just installed the
  package and cannot see the repository. It now opens with what the library does,
  how to install it, and a note that versions below 1.0 are a different library.
- A refusal that names the missing edge when a gate source has no edge of its own.
  Declaring a gate puts the source in the CPD's input list and does not draw its
  edge, and the error used to state the two sets without saying which call closed
  the gap.

### Note

Regenerating the shipped documents is part of a version bump, even a patch one.
The emitter stamps the current version into every document it writes, so the two
worked examples are rewritten whenever the version moves. Reading a shipped
document and writing it back is a textual no-op, and that property is worth the
churn, but it is churn.

## 1.4.0 (2026-10-12)

The first release of the 1.x line. **PyPI currently serves 0.5.0**, which is the
0.x library, so anyone who has installed `probability-flow` before today has a
different package than this one. Read the next section before upgrading.

There is no 1.0, 1.1, 1.2 or 1.3, on the index or as a tag. Those numbers existed
only as in-development version strings, so the only upgrade available is 0.5.0 to
1.4.0.

### If you are coming from 0.5.0

This shares a repository with the 0.x line and no code. The ASPIC argumentation
layer, the argument generator, the belief-propagation solvers and the metrics
package are all gone. There is no upgrade path and no deprecation shim, because
there is nothing in common to shim. Pin `probability-flow==0.5.0` if you depend
on any of it. The 0.x tree is tagged `aspic-main-2026-08-26`.

What this package is instead: discrete causal graphs, exact inference by three
engines, a JSON interchange format, and a reveal game built on top.

### Added

- `reveal.induce(graph, revealed=...)` builds the **revealed subgraph**, the graph
  somebody has actually been shown. What comes back is an ordinary `CausalGraph`,
  so observations, virtual evidence, every engine and the renderer work on it with
  no second API. An unrevealed parent is folded into the child it belongs to and
  never becomes a node, so a hidden common cause carries no correlation between
  two revealed children. `metadata` is not copied, because that is where an
  assumed prior lives and where a generator records what it knows.
- `CPD.partially_revealed(revealed, unrevealed_q=..., child=...)` on every CPD
  family, which is what `induce` folds with. Additive nodes interpolate in
  log-odds, which is exact because the exponent is linear in the parents' states.
  Every other family averages in probability space. Which one applies is fixed by
  the shape of the CPD rather than chosen.
- `py.typed`, so the annotations are visible to a type checker. The
  `Typing :: Typed` classifier was present without it, which made the claim false:
  under PEP 561 every annotation was being ignored.
- A changelog, which is this file.

### Changed

- **Partial reveal of a definition is now total, and it marginalises.** It used to
  return the operator over the revealed constituents and refuse a counted
  predicate. An unrevealed constituent lost its term, which quietly asserted that
  the hidden constituent was satisfied. It is now averaged at its implicit prior
  and the result is a table over what was shown. `And` over three with two shown
  true and the third at `q = 0.5` answers `0.5` where it used to answer `1.0`.
  `Exactly(2)` is computed rather than refused.
- The generator no longer writes the sampled world into the document. Nothing read
  it, and a document that carries the answer is one strip away from handing it to a
  judge.
- Which logical families a definition may draw from is a generator parameter.

### Removed

- `examples/spare-key-example.json` and its builder. It shipped as two
  disconnected components with six inert nodes, so revealing all six moved its
  own stated hypothesis by `1e-16`. The round-trip tests that depended on it now
  read `tests/round_trip_fixture.py`, which covers the same awkward cases and is
  one connected graph.
- `reveal.starting_credence` and the public `reveal.credence`. Both answered a
  node-local question: they read one node's own parents and fold the rest, so
  neither could see an observation anywhere except on a direct parent. On a chain
  `A -> B -> H` with everything revealed and `A` observed, the node-local answer
  is `0.585786` where the posterior is `0.706667` or `0.488889`. Build the
  revealed subgraph with `induce` and ask it. For the number a decorator writes
  onto a node, `reveal.composite_baseline` is the same quantity in bits and is
  still public.

### Fixed

- Two links in the README were dead for anyone who installed the package. The
  source distribution ships the package, the README, the licence and
  `pyproject.toml`, and neither `docs/` nor `examples/`, so both relative links
  resolved to nothing. They are absolute now, which is also the only form that
  works on the PyPI page.
- Five places in the documentation described a gate source's weight as a
  likelihood ratio of `1.0` rather than `0.0` bits. An author following that
  prose would have given a gate real evidential force, which is the
  double-mounting defect the unit change existed to remove.

### Migrating a 1.3.0 document

**A 1.4.0 reader refuses a 1.3.0 document.** The schema version is the package
version, and compatibility is the first two numbers, so the reader raises rather
than guessing:

    document version '1.3.0' is not in the 1.4 series

The format itself did not change between them. Nothing was added to a document,
nothing was renamed, and nothing was removed, so migrating one is a matter of
changing the `version` string and nothing else:

```python
doc = json.loads(text)
doc["version"] = probability_flow.VERSION
```

Leave `produced_by.library` alone. That records which version actually wrote the
file, so re-stamping it would put a false claim in the document.

This is a deliberate choice rather than an oversight. One number means the schema
version and the library version can never disagree about which semantics a
document was written under, and the price is a migration at every minor release.
All six documents in our own tree were migrated this way, and each was checked by
loading it afterwards rather than by assuming the string was the only obstacle.

### Known limits

- No scalable exact engine. A node whose CPD is neither additive, symmetric nor
  noisy still writes a full table.
- `q` is only defined for a binary parent. A multi-state unrevealed parent is
  taken as uniform, which is a stand-in rather than a derivation.

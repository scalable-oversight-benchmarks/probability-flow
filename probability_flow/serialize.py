"""JSON interchange for causal graphs.

`graph.to_json()` and `CausalGraph.from_json(text)`.

Three properties, each learned the expensive way.

Serialise the CPD's own authored form, never its `as_table()` view.
`{"type": "table"}` means AUTHORED as a table, never COMPILED to one. A writer
that reaches for `as_table()` looks correct on a corpus of tables, because
`Table.as_table()` returns self, and silently flattens every structured CPD the
day one exists.

The CPD field is a tagged union, today `table`, `logical`, `noisy_and`,
`noisy_or` and `independent_evidence`: one per concrete CPD class. That is
complete rather than provisional. A placeholder is a field whose MEANING might
change; this is a field whose SET OF VALUES might grow, so adding a member
invalidates nothing already written.

Nothing is half-built on a bad document. `from_json` builds a fresh graph and
returns it only on success, so a malformed document yields an exception and no
graph at all.
"""

from __future__ import annotations

import json

from .variable import short

FORMAT = "probability-flow/causal-graph"
VERSION = "1.4.5"

#: Every key a document may carry, at each level. An unknown key is REJECTED.
#:
#: Not dropped and not preserved. This is the rule the format already applies to
#: unknown edge kinds and unknown CPD tags -- "a reader that does not implement
#: gates MUST REJECT the CPD, it must not skip the field" -- and unknown keys
#: were the one place it did not hold. The practical gain is that a typo in a
#: producer's output surfaces on the first read instead of silently dropping
#: whatever it was meant to say.
#:
#: `metadata` is the single exception, at ALL THREE levels: the document, a
#: variable and an edge. An explicit container whose contents this library never
#: inspects. Everything else strict, one place to extend.
#:
#: THERE WERE ONLY TWO LEVELS HERE UNTIL AN EDGE ATE A COLLABORATOR'S WORK. Edges
#: were checked for an unknown KIND and never for unknown KEYS, and the writer
#: rebuilt each one from a three-key literal, so an extra key was accepted on read
#: and dropped on write with nothing raised. A generator shipping worded edge
#: strengths lost every one of them silently. The comment above this one used to
#: say "at both levels" and meant the document and a variable, which named the
#: missing third level without noticing it.
TOP_LEVEL_KEYS = frozenset({
    "format", "version", "name", "hypothesis", "produced_by", "metadata",
    "engine_config", "variables", "edges", "cpds",
})
VARIABLE_KEYS = frozenset({
    "id", "name", "states", "description", "observed", "definitional",
    "evidence_for", "label", "metadata",
})
EDGE_KEYS = frozenset({
    "source", "target", "kind", "description", "metadata",
})


#: Engine settings this version knows how to validate. Unknown keys inside
#: `engine_config` are PRESERVED AND IGNORED rather than rejected, which is the
#: opposite of the rule everywhere else and is not an exception to it:
#:
#:   Reject what changes the MEANING. An unknown CPD tag, edge kind, top-level
#:   key or variable key: a reader that ignores one computes a DIFFERENT ANSWER
#:   and says nothing.
#:   Preserve and ignore what changes only the METHOD. A reader that ignores an
#:   engine setting still computes the right number, more slowly or with a
#:   different tradeoff.
#:
#: That second half is a PROMISE ABOUT WHAT MAY BE ADDED HERE LATER, and it is
#: the part to get right. A setting whose absence changes the answer does not
#: belong in the ignorable category: it is either a validated key, as
#: `max_log_odds` is, or it lives somewhere else. The test is not "is it about
#: the engine", it is "does ignoring it give a WRONG answer, or only a slower or
#: more approximate one".
#:
#: NOTHING HONOURS THESE YET. The engine is #12. They validate and round-trip so
#: documents can be written against them; they change no number today.
ENGINE_SETTINGS = {
    # The clamp. Nothing in a graph is truly exact: a probability of 0 or 1 is
    # fine to store and to author, and becomes -C or +C at the conversion to
    # log-odds rather than an infinity. This is C.
    #
    # IN NATS, and that is not taste: every log in this library comes from
    # math.log, so the clamp is compared against sums of log(LR) with no
    # conversion. A parameter in bits would put a 1.4427 factor at every
    # comparison, which is the shape of a real bug elsewhere in the project --
    # an EPS of 1e-12 saturating at 39.86 bits against a decided 100.
    #
    # VALIDATED and not ignorable, because a reader that ignored it and used its
    # own default would silently return different numbers. That is the "changes
    # the answer" side of the line above.
    "max_log_odds": ("a positive finite number of nats", lambda v: (
        isinstance(v, (int, float)) and not isinstance(v, bool)
        and v > 0.0 and v == v and v != float("inf")
    )),
    # Whether the caller requires an exact answer or will take a fast
    # approximate one. Safe to ignore in the one direction that matters: a
    # reader that ignores `false` and answers exactly has given a better answer,
    # not a wrong one, and an approximate answer announces itself in the
    # result's `is_exact` either way.
    "exact": ("true or false", lambda v: isinstance(v, bool)),
    # Which engine answers. Ignorable in the strongest sense: all three agree to
    # float tolerance, so a reader that does not know a name and falls back to
    # `auto` returns the same number by a different route. An UNKNOWN VALUE here
    # therefore warns rather than refusing -- see `engines.choose`, and note the
    # asymmetry with a per-call `engine=`, which raises.
    "engine": ("one of auto, enumeration, elimination, junction_tree",
               lambda v: isinstance(v, str)),
    # Budgets. They move the line between an answer and a refusal rather than
    # changing any answer, so a consumer with its own idea of how long it will
    # wait can say so, and this library cannot know it for them.
    "max_factor_entries": ("a positive integer", lambda v: (
        isinstance(v, int) and not isinstance(v, bool) and v > 0)),
    "max_clique_entries": ("a positive integer", lambda v: (
        isinstance(v, int) and not isinstance(v, bool) and v > 0)),
    "max_joint_states": ("a positive integer", lambda v: (
        isinstance(v, int) and not isinstance(v, bool) and v > 0)),
}


def _validate_engine_config(config) -> None:
    if not isinstance(config, dict):
        raise ValueError(
            f"engine_config must be an object, got {type(config).__name__}"
        )
    for key, value in config.items():
        if key not in ENGINE_SETTINGS:
            continue                  # preserved and ignored, deliberately
        expected, ok = ENGINE_SETTINGS[key]
        if not ok(value):
            raise ValueError(
                f"engine_config[{key!r}] is {value!r}; it must be {expected}. "
                "Unknown settings here are ignored, but a setting this version "
                "KNOWS is validated, because a wrong value would change answers "
                "rather than only the method of getting them."
            )


def _decorate(edge, spec) -> None:
    """Carry an edge's decoration off its document spec.

    One function for both routes, because there are two: an ordinary edge is
    created here, and an edge into a virtual-evidence node was already created by
    `add_evidence`. Those were decorated in two places until one of them was not.
    """
    edge.description = spec.get("description")
    edge.metadata = _copy(spec.get("metadata", {}))


def _reject_unknown(spec, known, where) -> None:
    unknown = sorted(set(spec) - known)
    if unknown:
        raise ValueError(
            f"{where} carries unknown key(s) {unknown}. This reader knows "
            f"{sorted(known)}. An unknown key is rejected rather than ignored, "
            "for the same reason an unknown CPD tag is: silently dropping it "
            "would load a document that says less than it was written to say, "
            "and a typo would never surface. Anything this format has no field "
            "for belongs in `metadata`, which round-trips untouched."
        )

#: Readers should reject a document whose major version they do not know.
#: Adding a CPD union member, an edge kind, or an optional field is a MINOR
#: bump and stays readable; removing or repurposing a field is a MAJOR bump.


#: identity ------------------------------------------------------------
#
# Deliberately the only place that knows how references are spelled.
#
# NODES ARE REFERENCED BY A STABLE OPAQUE ID, never by name. `name` and
# `description` are content a decorator writes: the NL wrapper writes the
# proposition AND a story giving context: so identity has to be untouched by
# decoration. That makes a decorator NON-DESTRUCTIVE BY CONSTRUCTION rather
# than loudly-failing, which is the property actually wanted.
# EDGES ARE NEVER REFERENCED. Nothing in the format points at an edge: a gate
# names the PARENT whose weight it selects, and the edge is implicit in
# (that parent -> this child). So no edge identity scheme is needed, and one
# should not be invented until something needs it.
#
# HISTORY, kept because the reasoning is why `id` exists: an earlier draft
# referenced nodes BY NAME, so renaming one broke every reference to it: and
# the first consumer renames nodes for a living. That is no longer true of
# anything above; renaming is safe and tests/test_serialize.py pins it. Read
# this as the problem the id scheme solved, not as a live cost.


def node_ref(variable) -> str:
    return variable.id


#: writing -------------------------------------------------------------


def _copy(value):
    """A deep copy of a `metadata` container, in its own key order.

    Deep, so that mutating the graph after emission cannot reach back into a
    document already written, and so that reading one does not hand out a live
    reference into the parsed JSON.

    NOT sorted, and that is the one place this format does not canonicalise.
    Everywhere else emission is a function of the graph: the same graph built
    twelve ways gives one document. Inside `metadata` the library has no
    opinion about the contents, and imposing an order on keys it does not
    understand would be exactly such an opinion. So the order is the author's,
    it survives a round trip unchanged, and two graphs whose metadata differs
    only in key order emit differently. That is the price of the container being
    genuinely opaque, and it is worth knowing rather than discovering.
    """
    import copy

    return copy.deepcopy(value)


def _constituent_json(cpd, parent) -> dict:
    """`when` is omitted when it is the default: True, on a binary variable."""
    out = {"node": node_ref(parent)}
    states = cpd.satisfying_states(parent)
    if not (parent.is_binary and states == (True,)):
        out["when"] = list(states)
    return out


def _cpd_json(graph, variable) -> dict:
    """The CPD's OWN form. Never `as_table()`."""
    from . import noisy as _noisy
    from .cpd import Table
    from .independent import IndependentEvidence
    from .logical import Logical
    from .noisy import _NoisyCPD

    cpd = graph._cpd(variable)
    if isinstance(cpd, _NoisyCPD):
        out = {
            "type": "noisy_and" if isinstance(cpd, _noisy.And) else "noisy_or",
            "inputs": [dict(_constituent_json(cpd, p),
                            activation=cpd.activation(p))
                       for p in cpd.parents],
        }
        if getattr(cpd, "leak", 0.0):
            out["leak"] = cpd.leak
        return out
    if isinstance(cpd, Logical):
        out = {
            "type": "logical",
            "operator": cpd.operator,
            "constituents": [_constituent_json(cpd, p) for p in cpd.parents],
        }
        if hasattr(cpd, "k"):
            out["k"] = cpd.k
        if cpd.leak:
            out["leak"] = cpd.leak
        return out
    if isinstance(cpd, IndependentEvidence):
        out = {
            "type": "independent_evidence",
            "parents": [node_ref(p) for p in cpd.parents],
            "baseline": cpd.baseline,
            "weights": {node_ref(p): cpd.weight(p) for p in cpd.parents},
        }
        if cpd.gates:
            out["gates"] = [
                {"source": node_ref(g.source),
                 "modulates": node_ref(g.modulates),
                 "weight_when_gated": g.weight_when_gated}
                for g in cpd.gates
            ]
        return out
    if isinstance(cpd, Table):
        parents = list(cpd.parents)
        return {
            "type": "table",
            "parents": [node_ref(p) for p in parents],
            "rows": _rows_json(cpd, parents, variable),
        }
    raise TypeError(
        f"no serialisation for {type(cpd).__name__} (the CPD of {short(variable.name)!r}). "
        "The format is a tagged union and this class has no tag yet: add one "
        "rather than falling back on as_table(), which would silently discard "
        "whatever structure the class carries."
    )


def _rows_json(cpd, parents, variable):
    """Nested by parent, in `parents` order. The leaf is a full distribution."""
    if not parents:
        return list(cpd.distribution(()))

    def build(prefix):
        depth = len(prefix)
        if depth == len(parents):
            return list(cpd.distribution(tuple(prefix)))
        return [build(prefix + [i]) for i in range(len(parents[depth].states))]

    return build([])


def _canonical_edges(graph):
    """Edges ordered by variable POSITION, target first, then source.

    Not insertion order, and that is the whole point. `add_evidence` builds a
    node and its edge in one call, and the reader does all of those *before* it
    replays the document's edge list: so an edge added late came back early and
    `to_json(from_json(doc))` differed from `doc` in the edge ordering alone.
    Both shipped examples happened to be built evidence-first and so round-tripped
    byte-identically, which is how a false general claim stayed green.

    Ordering by position makes the emission a function of the graph rather than of
    how the graph was assembled. Target-major because it then reads in the same
    order as `cpds`, where each entry lists its `parents`: the edges into a node
    appear together, next to the CPD written for them.
    """
    at = graph._position
    return sorted(graph.edges(),
                  key=lambda e: (at[id(e.target)], at[id(e.source)]))


def to_json(graph, *, indent: int = 2) -> str:
    """Serialise to a JSON document.

    An incomplete graph (some variable has no CPD) serialises with that variable
    simply absent from `cpds`, and reloads incomplete. Emitting a skeleton before
    the numbers exist is a legitimate thing to want.
    """
    from .evidence import Evidence
    from .variable import Definition

    variables = []
    for v in graph.variables:
        entry = {"id": v.id, "name": v.name}
        if not v.is_binary:
            # Omitted when binary: most propositions are, and repeating
            # [false, true] on every one of them is most of a document.
            entry["states"] = list(v.states)
        if v.description is not None:
            entry["description"] = v.description
        if v.is_observed:
            entry["observed"] = v.observed
        if isinstance(v, Definition):
            entry["definitional"] = True
        if isinstance(v, Evidence):
            entry["evidence_for"] = node_ref(v.about)
            entry["label"] = v.label
        if v.metadata:
            entry["metadata"] = _copy(v.metadata)
        variables.append(entry)

    doc = {
        "format": FORMAT,
        "version": VERSION,
        "name": graph.name,
    }
    if graph.hypothesis is not None:
        doc["hypothesis"] = node_ref(graph.hypothesis)
    doc["produced_by"] = dict(graph.produced_by)
    if graph.metadata:
        doc["metadata"] = _copy(graph.metadata)
    if graph.engine_config:
        _validate_engine_config(graph.engine_config)
        doc["engine_config"] = _copy(graph.engine_config)
    doc.update({
        "variables": variables,
        "edges": [
            {"source": node_ref(e.source), "target": node_ref(e.target),
             "kind": e.kind,
             # Omitted when empty, so an undecorated edge still emits the same
             # three keys it always did and existing documents are unchanged.
             **({"description": e.description} if e.description else {}),
             **({"metadata": _copy(e.metadata)} if e.metadata else {})}
            for e in _canonical_edges(graph)
        ],
        "cpds": [
            {"variable": node_ref(v), "cpd": _cpd_json(graph, v)}
            for v in graph.variables
            if v not in graph.missing_cpds()
        ],
    })
    # allow_nan=False because Python's default emits the bare tokens NaN,
    # Infinity and -Infinity, none of which are JSON (RFC 8259). Python's own
    # reader accepts them, so the document would round-trip here and be
    # unreadable everywhere else, which is the opposite of what a format
    # document is for. The probability guards should stop any of these
    # reaching here; this is the layer that makes the FILE valid regardless.
    return json.dumps(doc, indent=indent, allow_nan=False)


#: reading -------------------------------------------------------------


def _resolve(by_id: dict, ref, where: str):
    try:
        return by_id[ref]
    except KeyError:
        raise ValueError(
            f"{where}: no variable with id {ref!r}. References are by stable id, "
            f"and this document declares {sorted(by_id)}."
        ) from None


def _rows_from_json(rows, parents):
    """Inverse of `_rows_json`, keyed by index tuples.

    Leaf WIDTH is not checked here: `CPD.validate` checks every row against
    the child's states and says so better. Depth and breadth are checked here
    because only this function knows which parent indexes which level.
    """
    out = {}

    def walk(node, prefix):
        if len(prefix) == len(parents):
            out[tuple(prefix)] = tuple(float(x) for x in node)
            return
        expected = len(parents[len(prefix)].states)
        if not isinstance(node, list) or len(node) != expected:
            raise ValueError(
                f"rows: expected {expected} entries at depth {len(prefix)} "
                f"(indexed by {short(parents[len(prefix)].name)!r}), got "
                f"{len(node) if isinstance(node, list) else type(node).__name__}"
            )
        for i, sub in enumerate(node):
            walk(sub, prefix + [i])

    walk(rows, [])
    return out


def from_json(text: str):
    """Build a graph from a JSON document.

    Constructs a fresh graph and returns it only on success, so a malformed
    document leaves nothing behind: there is no partially populated graph to
    clean up, and no removal API that would be needed to do so.
    """
    from .edges import Causal, Constitutive
    from .evidence import Evidence
    from .graph import CausalGraph
    from .variable import BINARY, Definition, Variable

    doc = json.loads(text)
    if doc.get("format") != FORMAT:
        raise ValueError(
            f"not a {FORMAT} document (format field is {doc.get('format')!r})"
        )
    # Compatibility is the first two numbers. 1.0.3 reads a 1.0.9 document;
    # neither reads a 1.1.0 one. The third number is for changes that cannot
    # break a reader, so it never has to be consulted.
    # THE MAJOR IS THE FORMAT. The minor is not, and gating on both was a bug
    # that stood from the start: the comment at the top of this file has always
    # said "readers should reject a document whose MAJOR version they do not
    # know ... a MINOR bump STAYS READABLE", and the code three lines down
    # rejected every minor. Nothing reconciled them.
    #
    # It became a blocker the moment a minor was spent on something that is not
    # a format change at all. 1.5.0 was bumped for a generator change -- a seed
    # no longer reproduces its old graph -- and the gate then refused every
    # 1.4.x graph and every run record the benchmark owns, because a record
    # embeds the document it was produced from. No field was removed or
    # repurposed; a 1.4.3 document has exactly the fields a 1.5.0 reader wants.
    #
    # TWO INCOMPATIBILITIES WERE WEARING ONE NUMBER: "can this reader understand
    # this document" and "does this generator reproduce this seed". They have
    # different owners and different remedies, and `metadata` already carries
    # the second as `generator_version` and `generator_commit`.
    #
    # So: a different MAJOR is refused, because the format is one this reader
    # does not know. A NEWER MINOR is refused, because the document may use an
    # optional field or a CPD type added after this reader was written, and
    # `_reject_unknown` below would refuse it with a message about a stray key
    # rather than about a version. An OLDER OR EQUAL MINOR IS READ, which is
    # what "stays readable" means and what makes a run record permanent
    # evidence rather than something to migrate.
    def _parts(v):
        # NO PADDING. A bare "1" is not 1.0: the format writes MAJOR.MINOR.PATCH
        # and anything shorter is a document we cannot place, so filling the
        # missing field with a zero would be inventing precision the author did
        # not write and then reading on that guess.
        got = str(v).split(".")
        if len(got) < 2 or not all(n.isdigit() for n in got[:2]):
            return ()
        return (int(got[0]), int(got[1]))

    theirs, mine = _parts(doc.get("version", "")), _parts(VERSION)
    if len(theirs) < 2:
        raise ValueError(
            f"document version {doc.get('version')!r} is not a version this "
            f"reader can compare against its own ({VERSION})."
        )
    if theirs[0] != mine[0]:
        raise ValueError(
            f"document version {doc.get('version')!r} is major version "
            f"{theirs[0]} and this reader ({VERSION}) is major version "
            f"{mine[0]}. A change to the FIRST number means a field was removed "
            "or repurposed, so this document cannot be read safely."
        )
    if theirs[1] > mine[1]:
        raise ValueError(
            f"document version {doc.get('version')!r} is NEWER than this reader "
            f"({VERSION}). It may use a field or a CPD type added after this "
            "version, so reading it could silently drop something. Upgrade "
            "probability-flow to read it."
        )

    _reject_unknown(doc, TOP_LEVEL_KEYS, "the document")

    g = CausalGraph(doc.get("name"))
    g.metadata = _copy(doc.get("metadata", {}))
    _validate_engine_config(doc.get("engine_config", {}))
    g.engine_config = _copy(doc.get("engine_config", {}))
    by_id: dict = {}
    kinds = {"causal": Causal, "constitutive": Constitutive}

    # variables. Definition-ness is derived from the edges, so the edge list
    # has to be consulted before any node is created.
    edge_specs = doc.get("edges", [])
    for i, spec in enumerate(edge_specs):
        _reject_unknown(spec, EDGE_KEYS,
                        f"edge {spec.get('source')!r} -> {spec.get('target')!r}"
                        if isinstance(spec, dict) else f"edge at index {i}")
    definitional = {
        e["target"] for e in edge_specs if e.get("kind") == "constitutive"
    }
    g.produced_by = dict(doc.get("produced_by", {}))
    evidence_specs = {}
    for spec in doc.get("variables", []):
        _reject_unknown(spec, VARIABLE_KEYS,
                        f"variable {spec.get('id')!r}")
        vid, name = spec["id"], spec["name"]
        states = tuple(spec["states"]) if "states" in spec else BINARY
        if "evidence_for" in spec:
            evidence_specs[vid] = spec
            continue
        derived = vid in definitional
        labelled = bool(spec.get("definitional", False))
        # A node with NO incoming edges is UNDETERMINED by the edges, not
        # determined to be ordinary: "all its edges are constitutive" is
        # vacuously true of nothing. Only compare where the edges actually say
        # something, or a skeleton carrying a declared-but-unwired definitional
        # node fails its own round trip -- which is the one case the label
        # exists for.
        edges_are_silent = not any(e["target"] == vid for e in edge_specs)
        if "definitional" in spec and not edges_are_silent and labelled != derived:
            raise ValueError(
                f"variable {vid!r} ({name!r}) is labelled "
                f"definitional={labelled}, but its incoming edges say "
                f"{derived}. THE EDGES ARE AUTHORITATIVE and the label is "
                "redundant: a label that disagrees with the structure is a "
                "malformed document, exactly like a dangling reference."
            )
        cls = Definition if derived or labelled else Variable
        v = cls(name, states, id=vid, description=spec.get("description"))
        v.metadata = _copy(spec.get("metadata", {}))
        by_id[vid] = g.add(v)

    # evidence nodes go through add_evidence so the one-per-variable rule and
    # the leaf rule are enforced on load exactly as they are on authoring
    for vid, spec in evidence_specs.items():
        parent = _resolve(by_id, spec["evidence_for"], f"variable {vid!r}")
        cpd_spec = next(
            (c for c in doc.get("cpds", []) if c["variable"] == vid), None
        )
        if cpd_spec is None:
            raise ValueError(f"evidence node {vid!r} has no CPD in this document")
        table = cpd_spec["cpd"]["rows"]
        node = parent.add_evidence(spec.get("label", "evidence"),
                                   outcomes=(tuple(spec["states"])
                                             if "states" in spec else BINARY),
                                   table=table)
        g._reassign_id(node, vid)
        node.description = spec.get("description")
        node.metadata = _copy(spec.get("metadata", {}))
        # THE DOCUMENT'S NAME WINS. This used to REFUSE any evidence-node name
        # that was not exactly `<parent name>:<label>`, which is the shape
        # `add_evidence` generates.
        #
        # The rule was redundancy that could disagree with itself. An evidence
        # node's parent is carried STRUCTURALLY by `evidence_for`, which is what
        # consumers actually use, and nothing anywhere parses the suffix back out
        # of the name: `add_evidence` writes it and `Variable.evidence` finds the
        # node by scanning for the type, not by matching a string. So the
        # constraint was enforcing a format on the one field a reader reads in
        # order to encode something the document already says twice over.
        #
        # It also forced a sixty-character proposition plus a suffix into that
        # field, which a reader of generated documents complained about twice.
        #
        # `add_evidence` still GENERATES `parent:label`, because what the library
        # produces by default and what a reader accepts are separate questions.
        # Renaming goes through the graph so the name index moves with it.
        if spec.get("name") and node.name != spec["name"]:
            node.name = spec["name"]
        by_id[vid] = node

    seen_into_evidence = set()
    for e in edge_specs:
        src = _resolve(by_id, e["source"], "edge source")
        tgt = _resolve(by_id, e["target"], "edge target")
        # The kind is checked BEFORE the evidence case, not after. When this
        # order was reversed, every edge into an evidence node skipped the check
        # entirely: an unknown kind was accepted, a constitutive kind into an
        # evidence node was accepted, and a second edge was silently DROPPED, so
        # the graph that loaded was not the graph the document described.
        kind = e.get("kind", "causal")
        if kind not in kinds:
            raise ValueError(
                f"unknown edge kind {kind!r} between {e['source']!r} and "
                f"{e['target']!r}. This reader knows {sorted(kinds)}; an unknown "
                "kind is rejected rather than assumed to be causal."
            )
        if isinstance(tgt, Evidence):
            # add_evidence already built this edge, so there is nothing to add.
            # It still has to BE that edge, which is a check and not a skip.
            (parent,) = g._parents(tgt)
            if src is not parent:
                raise ValueError(
                    f"edge {e['source']!r} -> {e['target']!r}: "
                    f"{e['target']!r} is an observation of "
                    f"{parent.id!r}, so that is its only parent. Virtual "
                    "evidence is about one variable; a second reading is a "
                    "second channel on its own variable."
                )
            if kinds[kind] is not Causal:
                raise ValueError(
                    f"edge {e['source']!r} -> {e['target']!r} is {kind!r}, but an "
                    "observation is caused by what it observes, never "
                    "constitutive of it."
                )
            if tgt.id in seen_into_evidence:
                raise ValueError(
                    f"two edges both say {e['source']!r} -> {e['target']!r}"
                )
            seen_into_evidence.add(tgt.id)
            # THE EDGE ALREADY EXISTS: `add_evidence` drew it in the pass above,
            # so this one is not created here and used to `continue` before any
            # decoration was read. On the file this was first tested against,
            # that lost 19 of 43 edge descriptions, one per evidence channel,
            # and lost them silently because the other 24 came through.
            _decorate(g.edge(src, tgt), e)
            continue
        _decorate(g.add_edge(src, tgt, kinds[kind]), e)

    # Restore the document's own variable order. Evidence nodes go through
    # add_evidence in a second pass, so they arrive last no matter where the
    # document put them, and emission follows this list. Without this, a graph
    # whose evidence node is not last does not round-trip.
    order = [spec["id"] for spec in doc.get("variables", [])]
    if [v.id for v in g._variables] != order:
        g._variables.sort(key=lambda v: order.index(v.id))
        g._position = {id(v): i for i, v in enumerate(g._variables)}

    for spec in doc.get("cpds", []):
        v = _resolve(by_id, spec["variable"], "cpd")
        if isinstance(v, Evidence):
            continue                      # set by add_evidence
        cpd = spec["cpd"]
        if cpd.get("type") in ("noisy_and", "noisy_or"):
            from . import noisy
            activations = {}
            for c in cpd["inputs"]:
                node = _resolve(by_id, c["node"], "noisy CPD inputs")
                key = (node, tuple(c["when"])) if "when" in c else node
                activations[key] = float(c["activation"])
            if cpd["type"] == "noisy_and":
                built = noisy.And(activations)
            else:
                built = noisy.Or(activations, float(cpd.get("leak", 0.0)))
            g._set_cpd(v, built)
            continue
        if cpd.get("type") == "logical":
            from .logical import OPERATORS
            name = cpd["operator"]
            if name not in OPERATORS:
                raise ValueError(
                    f"CPD for {spec['variable']!r} names operator {name!r}; this "
                    f"reader knows {sorted(OPERATORS)}. Note there is no 'xor': "
                    "at n=2 it is Exactly(1), and beyond n=2 it is parity, which "
                    "is a different claim."
                )
            over = []
            for c in cpd["constituents"]:
                node = _resolve(by_id, c["node"], "logical CPD inputs")
                over.append((node, tuple(c["when"])) if "when" in c else node)
            cls = OPERATORS[name]
            leak = float(cpd.get("leak", 0.0))
            built = (cls(cpd["k"], over, leak) if "k" in cpd
                     else cls(over, leak))
            g._set_cpd(v, built)
            continue
        if cpd.get("type") == "independent_evidence":
            from .independent import Gate, IndependentEvidence
            parents = [_resolve(by_id, p, "cpd parents") for p in cpd["parents"]]
            ratios = {
                _resolve(by_id, n, "cpd weights"): float(w)
                for n, w in cpd.get("weights", {}).items()
            }
            gates = [
                Gate(_resolve(by_id, gs["source"], "gate source"),
                     _resolve(by_id, gs["modulates"], "gate modulates"),
                     float(gs.get("weight_when_gated", 0.0)))
                for gs in cpd.get("gates", [])
            ]
            g._set_cpd(v, IndependentEvidence(cpd["baseline"], ratios, gates))
            continue
        if cpd.get("type") != "table":
            raise ValueError(
                f"CPD for {spec['variable']!r} has type {cpd.get('type')!r}; this "
                "reader knows 'table', 'logical', 'noisy_and', 'noisy_or' and "
                "'independent_evidence'. The "
                "field is a "
                "tagged union and an unknown tag is rejected rather than guessed at."
            )
        parents = [_resolve(by_id, p, "cpd parents") for p in cpd["parents"]]
        declared = tuple(parents)
        actual = g._parents(v)
        if set(map(id, declared)) != set(map(id, actual)):
            raise ValueError(
                f"CPD for {short(v.name)!r} declares parents "
                f"{[short(p.name) for p in declared]} but its edges give "
                f"{[short(p.name) for p in actual]}"
            )
        rows = _rows_from_json(cpd["rows"], declared)
        from .cpd import Table
        g._set_cpd(v, Table(v, declared, rows, _keys_are_indices=True))

    # observations last: they are state, not structure
    for spec in doc.get("variables", []):
        if "observed" in spec:
            _resolve(by_id, spec["id"], "observed").observe(spec["observed"])

    # The hypothesis last of all, because it can only be resolved once every
    # variable exists, including the evidence nodes built in their own pass.
    # VALIDATED rather than stored as written, which is the whole reason it is a
    # top-level field instead of a key inside `metadata`: metadata is opaque by
    # construction and nothing in it can be checked, and a pointer nobody checks
    # is a dangling reference waiting to happen.
    if "hypothesis" in doc:
        g.hypothesis = _resolve(by_id, doc["hypothesis"], "hypothesis")

    return g

"""Serialization of ASPIC arguments via the `Argument` handle.

The contract is the round trip: `from_json(to_json(arg))` must recompile to a
network with identical posteriors. The schema is the team-agreed one in
`docs/aspic.md`; the metric fields are filled by the `metrics` seam.
"""
import warnings

import numpy as np
import pytest

from probability_flow.aspic import Argument, Axiom, Conclusion, Premise

NODE_KEYS = {"id", "type", "label", "desc", "prior", "posterior", "min_posterior",
             "max_posterior", "input_groups_sizes", "cpd_type", "revealable_to_judge"}
EDGE_KEYS = {"id", "type", "label", "source", "target", "undercutter_ids", "lr",
             "revealable_to_judge"}


def _biomarker():
    biomarker = Conclusion("Biomarker elevated", prior=0.5)
    lab = biomarker.support(Premise("Lab reading", 0.5), lr=18)
    biomarker.undercut(lab, by=Premise("Equipment fault", 0.1))
    return biomarker


def _posteriors(arg):
    return {n.name: round(arg.posterior(n), 9) for n in arg.bn.nodes}


# --- the round-trip contract ----------------------------------------------

def test_roundtrip_reproduces_posteriors():
    arg = _biomarker().assemble()
    back = Argument.from_json(arg.to_json())
    assert _posteriors(back) == _posteriors(arg)
    assert back.to_json() == arg.to_json()        # and the JSON is stable


def test_full_worked_argument_roundtrips():
    guilty = Conclusion("Guilty", prior=0.5)
    witness = guilty.support(Premise("Witness ID", 0.8), lr=9)
    guilty.rebut(Premise("Alibi", 0.6), lr=0.3)
    liable = Conclusion("Liable")
    liable.strict(guilty)
    directed = Conclusion("Lineup was directed", prior=0.3)
    directed.support(Premise("Officer ran lineup", 0.9), lr=6)
    guilty.undercut(witness, by=directed)

    arg = liable.assemble()
    back = Argument.from_json(arg.to_json())
    assert _posteriors(back) == _posteriors(arg)


def test_save_and_load(tmp_path):
    arg = _biomarker().assemble()
    p = tmp_path / "biomarker.json"
    arg.save(str(p))
    back = Argument.load(str(p))
    assert _posteriors(back) == _posteriors(arg)


def test_pending_argument_roundtrips_with_null_lrs():
    # an argument authored before its strengths are known: edges exist, lr is None.
    from probability_flow.aspic import Conclusion, Premise

    c = Conclusion("Guilty")
    m = Premise("Motive", prior=0.3)
    w = Premise("Witness")
    c.support(m, lr=5.0)        # assigned
    c.support(w)                # pending

    back = Argument.from_json(c.assemble().to_json())
    lrs = {src.name: lr for src, lr, _kind in back.target._edges}
    assert lrs == {"Motive": 5.0, "Witness": None}
    assert not back.bn.is_complete


def test_loading_empty_or_invalid_json_fails_with_a_clear_message(tmp_path):
    empty = tmp_path / "empty.json"
    empty.write_text("")
    with pytest.raises(ValueError, match="empty JSON"):
        Argument.load(str(empty))

    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        Argument.load(str(bad))


# --- solver choice -----------------------------------------------------------

def test_polytree_serialization_uses_loopy_and_matches_exact():
    # On a polytree the handle solves with loopy BP (exact there, linear, one
    # propagation for all nodes) instead of brute-force enumeration, so
    # serializing a large generated argument does not blow up at 2**n.
    from probability_flow.core import ExactSolver, LoopySolver

    arg = _biomarker().assemble()
    assert isinstance(arg.solver, LoopySolver)
    exact = ExactSolver(arg.bn)
    for n in arg.to_dict()["nodes"]:
        node = next(x for x in arg.bn.nodes if x.name == n["label"])
        assert n["posterior"] == pytest.approx(exact.prob(node, 1), abs=1e-6)


def test_loopy_graph_falls_back_to_exact_solver():
    # a non-disjoint undercut (shared premise) creates a real loop; the handle
    # must then solve exactly rather than trust loopy BP.
    from probability_flow.core import ExactSolver

    target = Conclusion("Target", prior=0.5)
    shared = Premise("Shared", 0.6)
    mid = Conclusion("Mid", prior=0.4)
    mid.support(shared, lr=4)
    target.support(mid, lr=6)
    undercutter = Conclusion("Undercutter", prior=0.3)
    undercutter.support(shared, lr=3)
    target.undercut(mid, by=undercutter)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # the non-disjointness warning
        arg = target.assemble()
        assert isinstance(arg.solver, ExactSolver)


# --- schema shape ----------------------------------------------------------

def test_schema_has_the_agreed_fields():
    d = _biomarker().assemble().to_dict()
    assert d["version"] and d["target"] == "biomarker-elevated"
    for n in d["nodes"]:
        assert set(n) == NODE_KEYS
    for e in d["edges"]:
        assert set(e) == EDGE_KEYS
    # the metric fields are computed: input_groups_sizes from d-separation, the
    # (min, max) manipulability range from posterior_range. The actual posterior
    # lies within the range; hiding all evidence leaves the target at its 0.5 prior.
    root = next(n for n in d["nodes"] if n["type"] == "root")
    assert root["min_posterior"] == pytest.approx(0.5)
    assert root["max_posterior"] == pytest.approx(0.72368421, abs=1e-6)
    assert root["min_posterior"] <= root["posterior"] <= root["max_posterior"]
    # one evidence branch of two real premises (lab reading + equipment fault);
    # the undercut splice is a hidden helper and is not counted (decision 8).
    assert root["input_groups_sizes"] == [2]


def test_node_types_and_cpd_types():
    g = Premise("g", 0.5)
    liable = Conclusion("Liable", prior=0.3)
    liable.strict(g)
    liable.support(Axiom("Statute"), lr=2)
    d = liable.assemble().to_dict()
    types = {n["label"]: n["type"] for n in d["nodes"]}
    assert types == {"Liable": "root", "g": "premise", "Statute": "axiomatic premise"}
    cpds = {n["label"]: n["cpd_type"] for n in d["nodes"]}
    assert cpds["Liable"] == "NoisyOr"          # strict -> parent-divorcing gate
    assert cpds["g"] == "IndependentEvidence"


def test_strict_edge_has_no_lr_and_splice_is_hidden():
    g = Premise("g", 0.5)
    c = Conclusion("C", prior=0.5)
    c.strict(g)
    c.undercut(g, by=Premise("U", 0.4))
    d = c.assemble().to_dict()
    strict = next(e for e in d["edges"] if e["type"] == "strict")
    assert strict["lr"] is None
    assert strict["undercutter_ids"] == ["u"]
    # the lowered helper nodes (divorced D, splice) never surface in the argument
    ids = {n["id"] for n in d["nodes"]}
    assert ids == {"c", "g", "u"}


def test_multiple_undercutters_serialize_as_a_list():
    h = Conclusion("H", prior=0.5)
    e = h.support(Premise("E", 0.5), lr=9)
    h.undercut(e, by=Premise("U1", 0.5))
    h.undercut(e, by=Premise("U2", 0.3))
    arg = h.assemble()
    edge = next(x for x in arg.to_dict()["edges"] if x["type"] == "support/defeas")
    assert sorted(edge["undercutter_ids"]) == ["u1", "u2"]
    assert _posteriors(Argument.from_json(arg.to_json())) == _posteriors(arg)


# --- the opaque pass-through fields ----------------------------------------

def test_desc_and_revealable_roundtrip():
    biomarker = Conclusion("Biomarker elevated", prior=0.5)
    biomarker.desc = "Serum level above the assay reference range."
    biomarker.revealable_to_judge = True
    biomarker.support(Premise("Lab reading", 0.5), lr=18)

    back = Argument.from_json(biomarker.assemble().to_json())
    root = next(n for n in back.to_dict()["nodes"] if n["type"] == "root")
    assert root["desc"] == "Serum level above the assay reference range."
    assert root["revealable_to_judge"] is True


def test_edge_revealable_roundtrips_through_json():
    # no setter API yet; a hand-set value on the edge must still survive a round trip
    arg = _biomarker().assemble()
    d = arg.to_dict()
    d["edges"][0]["revealable_to_judge"] = False
    d["edges"][0]["label"] = "supports"
    re_emitted = Argument.from_dict(d).to_dict()["edges"][0]
    assert re_emitted["revealable_to_judge"] is False and re_emitted["label"] == "supports"


def test_axiom_prior_is_one_after_roundtrip():
    a = Axiom("Statute")
    c = Conclusion("C", prior=0.5)
    c.strict(a)
    back = Argument.from_json(c.assemble().to_json())
    statute = next(n for n in back.bn.nodes if n.name == "Statute")
    assert np.isclose(back.posterior(statute), 1.0)


def test_plain_core_nodes_are_rejected():
    from probability_flow.core import Node
    c = Conclusion("C", prior=0.5)
    c.support(Node("raw"), lr=4)               # not a Premise/Axiom/Conclusion
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(TypeError, match="Premise / Axiom / Conclusion"):
            c.assemble().to_dict()


# --- conjunctive support (support_all) round-trips ------------------------

def test_conjunction_roundtrips_reproducing_posteriors():
    # canonical MMO shape: a root conjoining three intermediate conclusions.
    murderer = Conclusion("X is the murderer", prior=0.5)
    means = Conclusion("X has a means", prior=0.5)
    means.support(Premise("owns the weapon", 0.7), lr=6)
    motive = Conclusion("X has a motive", prior=0.5)
    motive.support(Premise("resented the victim", 0.7), lr=6)
    opp = Conclusion("X has an opportunity", prior=0.5)
    opp.support(Premise("at the scene", 0.7), lr=6)
    murderer.support_all([means, motive, opp], leak=0.1, rule="MMO entails guilt")
    arg = murderer.assemble()

    back = Argument.from_json(arg.to_json())
    assert _posteriors(back) == _posteriors(arg)
    assert back.to_json() == arg.to_json()           # JSON is stable


def test_conjunction_serializes_in_its_own_array():
    murderer = Conclusion("X is the murderer", prior=0.5)
    a = Conclusion("X has a means", prior=0.5)
    a.support(Premise("owns the weapon", 0.7), lr=6)
    b = Conclusion("X has a motive", prior=0.5)
    b.support(Premise("resented the victim", 0.7), lr=6)
    murderer.support_all([a, b], leak=0.1, rule="means and motive")
    data = murderer.assemble().to_dict()

    assert data["version"] == "0.4"
    assert len(data["conjunctions"]) == 1
    conj = data["conjunctions"][0]
    assert conj["target"] == "x-is-the-murderer"
    assert set(conj["sources"]) == {"x-has-a-means", "x-has-a-motive"}
    assert "lr" not in conj and conj["leak"] == 0.1
    assert conj["rule"] == "means and motive"
    # the conjunction is not duplicated as source->target edges.
    assert not any(e["target"] == "x-is-the-murderer" for e in data["edges"])


def test_conjunction_is_complete_and_legacy_lr_is_ignored():
    # no lr slot: a conjunctive conclusion is complete as-is, and a legacy file
    # carrying the old per-group "lr" still loads (the value is ignored).
    c = Conclusion("C", prior=0.5)
    c.support_all([Premise("a", 0.6), Premise("b", 0.6)])
    data = c.assemble().to_dict()
    assert "lr" not in data["conjunctions"][0]
    back = Argument.from_json(c.assemble().to_json())
    assert back.bn.is_complete
    data["conjunctions"][0]["lr"] = 20.0                    # legacy field
    legacy = Argument.from_dict(data)
    assert _posteriors(legacy) == _posteriors(back)


def test_pre_conjunction_schema_still_loads():
    # a 0.2 file with no `conjunctions` array must still load (default empty).
    c = Conclusion("C", prior=0.5)
    c.support(Premise("e", 0.6), lr=4)
    data = c.assemble().to_dict()
    del data["conjunctions"]
    data["version"] = "0.2"
    back = Argument.from_dict(data)
    assert _posteriors(back) == _posteriors(c.assemble())


def test_to_dict_compute_levels():
    """compute='posteriors' skips the exponential range analysis;
    compute='none' skips inference entirely. Topology always round-trips."""
    import warnings

    from probability_flow.aspic import Argument, StructuralParams, generate
    from probability_flow.aspic.argument import ArgumentWarning

    warnings.filterwarnings("ignore", category=ArgumentWarning)
    arg = generate(seed=5, structural=StructuralParams(
        n_support=2, n_attack=1, max_depth=3))
    full = arg.to_dict()
    posts = arg.to_dict(compute="posteriors")
    none = arg.to_dict(compute="none")
    for n_full, n_posts, n_none in zip(full["nodes"], posts["nodes"],
                                       none["nodes"]):
        assert n_posts["posterior"] == n_full["posterior"]
        assert n_posts["min_posterior"] is None
        assert n_posts["input_groups_sizes"] is None
        assert n_none["posterior"] is None
    # non-computed keys identical across levels; topology round-trips
    def strip(d):
        # posteriors_exact is part of the posterior payload, not the topology
        out = {k: v for k, v in d.items() if k != "posteriors_exact"}
        return {**out, "nodes": [
            {k: v for k, v in n.items()
             if k not in ("posterior", "min_posterior", "max_posterior",
                          "input_groups_sizes")} for n in d["nodes"]]}

    assert strip(full) == strip(posts) == strip(none)
    rebuilt = Argument.from_dict(none)
    assert rebuilt.to_dict(compute="none") == none
    import pytest
    with pytest.raises(ValueError, match="compute="):
        arg.to_dict(compute="fast")

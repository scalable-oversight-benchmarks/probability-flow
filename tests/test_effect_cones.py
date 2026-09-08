"""Edges OUT of the target: the argument is the weakly connected component
around the target, not its ancestry. An effect of the target (a claim the
target is an input of) and the effect's co-causes compile, solve, serialize
and round-trip; observing an effect updates the target diagnostically; a
node outside the argument cannot be observed or smuggled through a payload."""
import math

import pytest

from probability_flow import ExactSolver, LoopySolver
from probability_flow.aspic import Argument, Conclusion, Premise
from probability_flow.aspic.compile import _ancestors, _reachable
from probability_flow.aspic.handle import SCHEMA_VERSION


def _toy():
    """E1 -> T -> Effect <- CoCause. Returns (t, e1, effect, cocause)."""
    t = Conclusion("T", prior=0.5)
    e1 = t.support(Premise("E1", prior=0.4), lr=4.0)
    effect = Conclusion("Effect", prior=0.2)
    effect.support(t, lr=6.0)
    cocause = effect.support(Premise("CoCause", prior=0.3), lr=3.0)
    return t, e1, effect, cocause


def _names(nodes):
    return sorted(n.name for n in nodes)


def test_reverse_index_is_kept_by_every_edge_method():
    t, e1, effect, cocause = _toy()
    assert [c.name for c in e1._consumers] == ["T"]
    assert [c.name for c in t._consumers] == ["Effect"]
    assert [c.name for c in cocause._consumers] == ["Effect"]
    assert effect._consumers == []
    # strict, undermine, undercut and support_all link too
    s = Conclusion("S")
    src = s.strict(Premise("Src"))
    assert src._consumers[0] is s
    p = Premise("P")
    by = p.undermine(Premise("By"), lr=0.3)
    assert by._consumers[0] is p
    u = effect.undercut(t, by=Premise("U"))
    assert u._consumers[0] is effect
    conj = Conclusion("Conj")
    a, b = conj.support_all([Premise("A"), Premise("B")])
    assert a._consumers[0] is conj and b._consumers[0] is conj
    # an undercutter attacking two edges into one conclusion is linked once
    effect.undercut(cocause, by=u)
    assert [c.name for c in u._consumers] == ["Effect"]


def test_reachable_is_the_component_and_ancestors_is_the_branch():
    t, e1, effect, cocause = _toy()
    assert _names(_reachable(t)) == ["CoCause", "E1", "Effect", "T"]
    # the same set from any node of the component
    assert _names(_reachable(effect)) == _names(_reachable(t))
    assert _names(_reachable(cocause)) == _names(_reachable(t))
    # the ancestry walk is unchanged: the branch arguing INTO a node
    assert _names(_ancestors(t)) == ["E1", "T"]
    assert _names(_ancestors(effect)) == ["CoCause", "E1", "Effect", "T"]
    assert _names(_ancestors(cocause)) == ["CoCause"]


def test_side_branch_off_a_cocause_is_part_of_the_argument():
    """Whole weakly connected component: a claim hanging off a co-cause that
    never reaches the target is still in the argument."""
    t, e1, effect, cocause = _toy()
    side = Conclusion("Side", prior=0.5)
    side.support(cocause, lr=2.0)
    assert "Side" in _names(_reachable(t))
    assert "Side" in {n.name for n in t.compile().nodes}


def test_compile_from_the_target_includes_its_effects():
    t, e1, effect, cocause = _toy()
    names = {n.name for n in t.compile().nodes}
    assert {"E1", "T", "Effect", "CoCause"} <= names
    # compiling from the effect gives the same network
    assert names == {n.name for n in effect.compile().nodes}
    # a sink-only argument compiles exactly as before
    lone = Conclusion("Lone")
    lone.support(Premise("P1"), lr=2.0)
    assert {n.name for n in lone.compile().nodes} == {"Lone", "P1"}


def test_observing_an_effect_updates_the_target_diagnostically():
    t, e1, effect, cocause = _toy()
    arg = t.assemble()
    prior = arg.posterior()
    seen = arg.posterior(evidence={effect: 1})
    unseen = arg.posterior(evidence={effect: 0})
    assert seen > prior > unseen
    # the loopy solver and the exact solver agree on this polytree
    bn = arg.bn
    assert LoopySolver(bn).prob(t, 1, {effect: 1}) == pytest.approx(
        ExactSolver(bn).prob(t, 1, {effect: 1}))
    # by hand: P(T) from its one cause, then Bayes over the effect's CPD
    # (logit P(Effect | T, C) = logit(0.2) + T log 6 + C log 3, C independent)
    sig = lambda x: 1.0 / (1.0 + math.exp(-x))          # noqa: E731
    logit = lambda p: math.log(p / (1.0 - p))            # noqa: E731
    p_t = 0.4 * sig(logit(0.5) + math.log(4.0)) + 0.6 * 0.5
    def p_eff(t_state):
        return sum(pc * sig(logit(0.2) + t_state * math.log(6.0) + c * math.log(3.0))
                   for c, pc in ((0, 0.7), (1, 0.3)))
    want = p_t * p_eff(1) / (p_t * p_eff(1) + (1.0 - p_t) * p_eff(0))
    assert prior == pytest.approx(p_t, abs=1e-9)
    assert seen == pytest.approx(want, abs=1e-9)


def test_evidence_outside_the_network_is_an_error_in_both_solvers():
    lone = Conclusion("Lone")
    lone.support(Premise("P1"), lr=2.0)
    stranger = Premise("Stranger")
    bn = lone.compile()
    with pytest.raises(ValueError, match="Stranger"):
        LoopySolver(bn).prob(lone, 1, {stranger: 1})
    with pytest.raises(ValueError, match="Stranger"):
        ExactSolver(bn).prob(lone, 1, {stranger: 1})
    with pytest.raises(ValueError, match="not in the network"):
        lone.assemble().posterior(evidence={stranger: 1})


def test_effect_edges_round_trip_through_the_schema():
    t, e1, effect, cocause = _toy()
    effect.undercut(t, by=Premise("U", prior=0.2))
    data = t.assemble().to_dict()
    assert data["version"] == SCHEMA_VERSION == "0.4"
    assert data["target"] == "t"
    ids = {n["id"] for n in data["nodes"]}
    assert ids == {"t", "e1", "effect", "cocause", "u"}
    types = {n["id"]: n["type"] for n in data["nodes"]}
    assert types["t"] == "root" and types["effect"] == "conclusion"
    edges = {(e["source"], e["target"]): e for e in data["edges"]}
    assert set(edges) == {("e1", "t"), ("t", "effect"), ("cocause", "effect")}
    assert edges[("t", "effect")]["type"] == "support/defeas"
    assert edges[("t", "effect")]["undercutter_ids"] == ["u"]
    # the effect's posterior is reported like any other claim's
    assert 0.0 < next(n["posterior"] for n in data["nodes"]
                      if n["id"] == "effect") < 1.0
    back = Argument.from_dict(data)
    assert back.to_dict()["edges"] == data["edges"]
    assert {n["id"] for n in back.to_dict()["nodes"]} == ids
    assert back.posterior() == pytest.approx(t.assemble().posterior())


def test_payload_with_a_stray_node_is_rejected():
    t, e1, effect, cocause = _toy()
    data = t.assemble().to_dict()
    data["nodes"].append({"id": "stray", "label": "Stray", "type": "premise",
                          "prior": 0.5})
    with pytest.raises(ValueError, match="stray"):
        Argument.from_dict(data)
    # an older payload without effects still loads
    old = t.assemble().to_dict()
    old["version"] = "0.3"
    assert Argument.from_dict(old).posterior() == pytest.approx(
        t.assemble().posterior())


def test_repr_counts_the_whole_argument():
    t, *_ = _toy()
    assert "claims=4" in repr(t.assemble())


# ── the effect side in the metrics ────────────────────────────────────────

def test_effect_groups_partition_the_targets_children():
    from probability_flow.metrics import d_separated_groups, effect_groups
    t, e1, effect, cocause = _toy()
    bn = t.compile()
    groups = effect_groups(bn, t)
    assert len(groups) == 1
    (g,) = groups
    assert {n.name for n in g.children} == {"Effect"}
    # the cone: the effect and its co-cause, never the cause side
    assert {n.name for n in g.nodes} == {"Effect", "CoCause"}
    # a sink has no effect groups; input groups are untouched by effects
    assert effect_groups(bn, effect) == []
    assert [{n.name for n in g.parents} for g in d_separated_groups(bn, t)] == [{"E1"}]


def test_effect_groups_merge_on_a_shared_descendant_or_cocause():
    from probability_flow.metrics import effect_groups
    t = Conclusion("T")
    t.support(Premise("E1"), lr=3.0)
    a, b, c = Conclusion("A"), Conclusion("B"), Conclusion("C")
    for eff in (a, b, c):
        eff.support(t, lr=2.0)
    assert len(effect_groups(t.compile(), t)) == 3          # three separate lines
    joint = Conclusion("Joint")                              # A and B share a descendant
    joint.support(a, lr=2.0)
    joint.support(b, lr=2.0)
    groups = effect_groups(t.compile(), t)
    assert sorted(sorted(n.name for n in g.children) for g in groups) == [["A", "B"], ["C"]]
    k = Premise("K")                                         # C and a fresh effect share a co-cause
    d = Conclusion("D")
    d.support(t, lr=2.0)
    c.support(k, lr=2.0)
    d.support(k, lr=2.0)
    groups = effect_groups(t.compile(), t)
    assert sorted(sorted(n.name for n in g.children) for g in groups) == [["A", "B"], ["C", "D"]]
    shared = next(g for g in groups if any(n.name == "C" for n in g.children))
    assert "K" in {n.name for n in shared.nodes}


def test_effect_groups_see_through_lowered_helpers():
    """An undercut on an effect edge lowers to a splice between the target and
    the effect; the effect still heads its own group and the undercutter's
    cone is part of it."""
    from probability_flow.metrics import effect_groups
    t, e1, effect, cocause = _toy()
    effect.undercut(t, by=Premise("U", prior=0.2))
    groups = effect_groups(t.compile(), t)
    assert len(groups) == 1
    names = {n.name for n in groups[0].nodes}
    assert {"Effect", "CoCause", "U"} <= names and "T" not in names and "E1" not in names


def test_reveal_metrics_ignore_the_effect_side():
    """The reveal model covers the ancestors only: adding effects leaves the
    posterior range and the reveal distribution's support unchanged."""
    from probability_flow.metrics import posterior_range
    t = Conclusion("T", prior=0.5)
    t.support(Premise("E1", prior=0.4), lr=4.0)
    before = posterior_range(t.compile(), t, exact=True)
    effect = Conclusion("Effect", prior=0.2)
    effect.support(t, lr=6.0)
    effect.support(Premise("CoCause", prior=0.3), lr=3.0)
    after = posterior_range(t.compile(), t, exact=True)
    assert (before.lo, before.hi) == pytest.approx((after.lo, after.hi))
    assert after.is_exact


def test_benchmark_meta_reports_the_effect_group_count():
    from probability_flow.aspic.benchmark import _label
    t, e1, effect, cocause = _toy()
    arg = t.assemble()
    _label(arg, seed=0, used_optimize=False)
    assert arg._benchmark_meta["d_sep_count"] == 1
    assert arg._benchmark_meta["effect_group_count"] == 1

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


# ── layouts ───────────────────────────────────────────────────────────────

def _bn_edges(bn):
    return [{"u": i, "v": n} for n in bn.nodes for i in bn.compiled_cpd(n).inputs]


def test_depths_ring_by_the_mirror_rule():
    """T -> E -> F <- K <- K2, plus A -> T and A -> E (a cause that also feeds
    an effect): causes keep the longest-path-into-target rule, effects the
    longest path away, co-causes hang beyond the effects they feed."""
    from probability_flow.visualization.image import _depths, _layers
    t = Conclusion("T")
    a = t.support(Premise("A"), lr=2.0)
    e = Conclusion("E")
    e.support(t, lr=2.0)
    e.support(a, lr=2.0)
    f = Conclusion("F")
    f.support(e, lr=2.0)
    k = Conclusion("K")
    f.support(k, lr=2.0)
    k.support(Premise("K2"), lr=2.0)
    bn = t.compile()
    depth, effect, outward = _depths(list(bn.nodes), _bn_edges(bn), t)
    assert {n.name for n in effect} == {"E", "F", "K", "K2"}
    d = {n.name: depth[n] for n in bn.nodes}
    assert d == {"T": 0, "A": 1, "E": 1, "F": 2, "K": 3, "K2": 4}
    # outward: inputs on the cause side, farther neighbours on the effect side
    o = {n.name: sorted(m.name for m in outward[n]) for n in bn.nodes}
    assert o["T"] == ["A"] and o["A"] == []          # A's effect edge is not "outward"
    assert o["E"] == ["F"] and o["F"] == ["K"] and o["K"] == ["K2"]
    # a sink-rooted network: the cause depths ARE the plain layering
    lone = Conclusion("Lone")
    lone.support(Premise("P1"), lr=2.0)
    q = Conclusion("Q")
    q.support(Premise("P2"), lr=2.0)
    lone.support(q, lr=3.0)
    bn2 = lone.compile()
    depth2, effect2, _ = _depths(list(bn2.nodes), _bn_edges(bn2), lone)
    assert effect2 == set()
    assert depth2 == _layers(list(bn2.nodes), _bn_edges(bn2))


def test_radial_layout_hangs_the_effect_side_below_the_target():
    import math

    from probability_flow.visualization.layout import radial_positions
    t = Conclusion("T")
    for name in ("E1", "E2", "E3"):
        t.support(Premise(name), lr=3.0)
    effect = Conclusion("Effect")
    effect.support(t, lr=6.0)
    effect.support(Premise("CoCause"), lr=3.0)
    other = Conclusion("Other")
    other.support(t, lr=2.0)
    bn = t.compile()
    pos = radial_positions(bn, t, ring=2.9)
    assert math.hypot(*pos[t]) < 1e-9                       # target at the centre
    by = {n.name: n for n in bn.nodes}
    for name, r in (("E1", 1), ("Effect", 1), ("Other", 1), ("CoCause", 2)):
        assert abs(math.hypot(*pos[by[name]]) - r * 2.9) < 1e-6, name
    # the effect side sits in the bottom arc; the cause side balances above it
    for name in ("Effect", "CoCause", "Other"):
        assert pos[by[name]][1] < 0, name
    assert sum(pos[by[n]][1] for n in ("E1", "E2", "E3")) > 0
    # deterministic, and no two nodes coincide
    assert pos == radial_positions(bn, t, ring=2.9)
    pts = list(pos.values())
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            assert math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) > 0.5


def test_sink_rooted_layout_is_unchanged_by_the_target_parameter():
    from probability_flow.visualization.layout import _sink, radial_positions
    t = Conclusion("T")
    for name in ("E1", "E2"):
        c = Conclusion(name)
        t.support(c, lr=3.0)
        c.support(Premise(name + "a"), lr=2.0)
        c.support(Premise(name + "b"), lr=2.0)
    bn = t.compile()
    assert _sink(bn) is t
    assert radial_positions(bn) == radial_positions(bn, t)


def test_layered_layout_puts_effects_below_the_target():
    from probability_flow.visualization.image import _positions
    t, e1, effect, cocause = _toy()
    bn = t.compile()
    pos = _positions(list(bn.nodes), _bn_edges(bn), "vertical", t)
    assert pos[e1][1] > pos[t][1] > pos[effect][1] > pos[cocause][1]
    # without a target the old behaviour stands: the sink (the effect) at the bottom
    old = _positions(list(bn.nodes), _bn_edges(bn), "vertical")
    assert old[effect][1] < old[t][1] < old[e1][1]


def test_effect_graph_renders_in_both_layouts(tmp_path):
    pytest.importorskip("matplotlib")
    t, e1, effect, cocause = _toy()
    effect.undercut(t, by=Premise("U", prior=0.2))
    for layout in ("radial", "layered"):
        p = tmp_path / f"arg-{layout}.png"
        t.assemble().render(path=str(p), layout=layout, legend=True)
        assert p.stat().st_size > 0
        q = tmp_path / f"bn-{layout}.png"
        t.compile().render(path=str(q), layout=layout, target=t)
        assert q.stat().st_size > 0


# ── the web UI session (exercised directly; the HTTP tests need fastapi) ───

def test_session_add_effect_hangs_below_the_root():
    from probability_flow.webui.session import GraphSession
    s = GraphSession()
    root = s.state()["target_id"]
    s.add_premise(root, "Cause", "support", 4.0, 0.4)
    frames = s.add_effect(root, "Trace", "support", 6.0, 0.2)
    assert len(frames) > 1
    st = s.state()
    by = {n["name"]: n for n in st["nodes"]}
    assert by["Trace"]["side"] == "effect" and by["Trace"]["kind"] == "conclusion"
    assert by["Cause"]["side"] == "cause" and by["Claim"]["side"] == "cause"
    assert any(e["src"] == root and e["dst"] == by["Trace"]["id"] for e in st["edges"])
    assert by["Trace"]["y"] < 0                       # the effect arc is at the bottom
    before = by["Claim"]["belief"]
    s.set_evidence(by["Trace"]["id"], 1)
    after = {n["name"]: n for n in s.state()["nodes"]}["Claim"]["belief"]
    assert after > before
    with pytest.raises(ValueError, match="undermine"):
        s.add_effect(root, "X", "undermine", 0.3, 0.5)

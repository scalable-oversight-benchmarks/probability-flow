"""Edges OUT of the target: the argument is the weakly connected component
around the target, not its ancestry. An effect of the target (a claim the
target is an input of) and the effect's co-causes compile, solve, serialize
and round-trip; observing an effect updates the target diagnostically; a
node outside the argument cannot be observed or smuggled through a payload."""
import math

import pytest

from probability_flow import ExactSolver, LoopySolver
from probability_flow.aspic import Argument, Conclusion, Premise
from probability_flow.aspic.argument import _Claim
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


# ── the generator ─────────────────────────────────────────────────────────

def _effect_params(**over):
    from probability_flow.aspic.generate import StructuralParams
    base = dict(n_effects_support=2, n_effects_attack=1, cocause_prob=0.6,
                undercut_prob=0.3, strict_prob=0.2, max_depth=3)
    base.update(over)
    return StructuralParams(**base)


def _gen(seed, p):
    import random
    import warnings

    from probability_flow.aspic.generate import ArgumentGenerator
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = ArgumentGenerator(random.Random(seed), p)
        for _ in range(p.n_support):
            g.add_support_branch()
        for _ in range(p.n_attack):
            g.add_attack_branch()
        for _ in range(p.n_effects_support):
            g.add_effect_branch("support")
        for _ in range(p.n_effects_attack):
            g.add_effect_branch("attack")
        g.assign_strict()
        return g, g.build()


def _sides(arg):
    """(cause-side claims incl. the root, effect-side claims)."""
    from probability_flow.aspic.argument import _Claim
    cause = {c for c in _ancestors(arg.target) if isinstance(c, _Claim)}
    effect = {c for c in _reachable(arg.target) if isinstance(c, _Claim)} - cause
    return cause, effect


def _effect_chain_depth(root):
    """Longest chain of consumers from the root — the effect-tree depth."""
    depth, stack, best = {root: 0}, [root], 0
    while stack:
        n = stack.pop()
        for c in n._consumers:
            if depth.get(c, -1) < depth[n] + 1:
                depth[c] = depth[n] + 1
                best = max(best, depth[c])
                stack.append(c)
    return best


def _parents(c):
    out = [s for s, _lr, _k in c._edges] + list(c._strict)
    for srcs, _leak, _rule in c._conjunctions:
        out.extend(srcs)
    out.extend(by for _s, by in c._undercuts)
    return out


def test_default_params_generate_no_effect_side():
    import warnings

    from probability_flow.aspic.generate import StructuralParams, generate
    from probability_flow.metrics import effect_groups
    assert StructuralParams().n_effect_groups == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = generate(seed=5)
    assert effect_groups(arg.bn, arg.target) == []
    assert _sides(arg)[1] == set()
    # the effect code consumes no randomness when it is off
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert generate(seed=5).to_dict() == arg.to_dict()


def test_effect_branches_are_fresh_groups_with_the_branch_polarity():
    from probability_flow.metrics import d_separated_groups, effect_groups
    p = _effect_params()
    for seed in range(6):
        g, arg = _gen(seed, p)
        bn = arg.bn
        assert len(effect_groups(bn, g.root)) == p.n_effect_groups
        assert len(d_separated_groups(bn, g.root)) == p.n_groups   # causes untouched
        heads = [(kind, lr) for c in g.root._consumers
                 for s, lr, kind in c._edges if s is g.root]
        assert sorted(k for k, _ in heads) == ["rebut"] + ["support"] * 2
        assert all(lr > 1 for k, lr in heads if k == "support")
        assert all(lr < 1 for k, lr in heads if k == "rebut")
        cause, effect = _sides(arg)
        assert effect
        # an effect side node's parents stay in its own group (plus the root)
        groups = [set(grp.nodes) for grp in effect_groups(bn, g.root)]
        for c in effect:
            own = next(grp for grp in groups if c in grp)
            for par in _parents(c):
                assert par is g.root or par in own, (c.name, par.name)
        # the groups partition the effect side; co-causes are bare premises
        assert sum(len(grp & effect) for grp in groups) == len(effect)
        for c in effect:
            if not _parents(c):
                assert isinstance(c, Premise)
        # the effect chains respect max_depth (argument level: root -> E1 -> ...;
        # co-causes and undercutter subgraphs hang off the chain, not along it)
        assert _effect_chain_depth(g.root) <= p.max_depth


def test_effect_sharing_and_conjunctions_stay_inside_the_branch():
    from probability_flow.metrics import effect_groups
    p = _effect_params(share_prob=1.0, cocause_prob=1.0, conjunction_prob=1.0,
                       max_fanin=2, fanin_prob=0.8, min_depth=3, max_depth=3,
                       undercut_prob=0.0, strict_prob=0.0)
    shared_seen = conj_seen = False
    for seed in range(6):
        g, arg = _gen(seed, p)
        cause, effect = _sides(arg)
        groups = [set(grp.nodes) for grp in effect_groups(arg.bn, g.root)]
        assert len(groups) == p.n_effect_groups
        for c in effect:
            own = next(grp for grp in groups if c in grp)
            for par in _parents(c):
                assert par is g.root or par in own
            if c._conjunctions:
                conj_seen = True
                assert g.root not in c._conjunctions[0][0]     # never the head
            consumers = [k for k in c._consumers if k in effect]
            if len(consumers) > 1:
                shared_seen = True
        # a reused effect sits no deeper than the effect's parent, so sharing
        # never outgrows the drawn depth
        assert _effect_chain_depth(g.root) <= p.max_depth
    assert shared_seen and conj_seen


def test_exact_depths_cover_effect_branches_and_the_effect_group_screen():
    import warnings

    from probability_flow.aspic.generate import DifficultyTargets, StructuralParams, generate
    from probability_flow.metrics import effect_groups
    p = StructuralParams(n_support=1, n_attack=1, n_effects_support=1,
                         n_effects_attack=1, depths=[2, 1, 3, 1], cocause_prob=0.0,
                         fanin_prob=0.0, undercut_prob=0.0, strict_prob=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = generate(seed=2, structural=p,
                       targets=DifficultyTargets(effect_groups=2))
    assert len(effect_groups(arg.bn, arg.target)) == 2
    assert _effect_chain_depth(arg.target) == 3
    # cause-only depths still accepted (effect depths drawn); a wrong length is not
    StructuralParams(n_effects_support=1, depths=[1, 1, 1])
    with pytest.raises(ValueError, match="depths"):
        StructuralParams(n_effects_support=1, depths=[1, 1])


def test_effect_edges_take_undercuts_and_strict_edges():
    p = _effect_params(undercut_prob=1.0, strict_prob=0.6, cocause_prob=0.0,
                       min_depth=2, max_depth=3)
    uc_seen = strict_seen = False
    for seed in range(6):
        g, arg = _gen(seed, p)
        cause, effect = _sides(arg)
        for c in effect:
            if c._undercuts:
                uc_seen = True
                for _src, by in c._undercuts:
                    assert by in g._uc_nodes                  # walled off from sharing
            if c._strict:
                strict_seen = True
        assert not g.root._strict                             # rule 2 still holds
    assert uc_seen and strict_seen


def test_generate_with_effects_calibrates_screens_and_round_trips():
    import warnings

    from probability_flow.aspic.generate import DifficultyTargets, generate
    from probability_flow.metrics import effect_groups
    p = _effect_params()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = generate(seed=11, structural=p,
                       targets=DifficultyTargets(target_posterior=0.6))
    assert abs(arg.posterior() - 0.6) <= 0.02
    assert len(effect_groups(arg.bn, arg.target)) == 3
    data = arg.to_dict()
    assert any(e["source"] == data["target"] for e in data["edges"])
    back = Argument.from_dict(data)
    assert back.posterior() == pytest.approx(arg.posterior())
    assert len(effect_groups(back.bn, back.target)) == 3


def test_effect_params_are_validated():
    import random

    from probability_flow.aspic.generate import ArgumentGenerator, StructuralParams
    with pytest.raises(ValueError, match="n_effects"):
        StructuralParams(n_effects_attack=-1)
    with pytest.raises(ValueError, match="cocause_prob"):
        StructuralParams(cocause_prob=1.5)
    g = ArgumentGenerator(random.Random(0), StructuralParams())
    with pytest.raises(ValueError, match="'support' or 'attack'"):
        g.add_effect_branch("undermine")


# ── undercut disjointness over every parent (item 31) ─────────────────────

def _warns(fn):
    import warnings

    from probability_flow.aspic.argument import ArgumentWarning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fn()
    return [str(x.message) for x in w if issubclass(x.category, ArgumentWarning)]


def test_undercut_disjointness_covers_cocauses_and_fellow_undercutters():
    # hypothesis -> effect <- cocause; the undercutter on the hypothesis edge
    # shares a premise with the CO-CAUSE, not with the hypothesis
    t = Conclusion("T")
    t.support(Premise("E1"), lr=3.0)
    effect = Conclusion("Effect")
    effect.support(t, lr=4.0)
    shared = Premise("Shared")
    cocause = Conclusion("CoCause")
    cocause.support(shared, lr=2.0)
    effect.support(cocause, lr=2.0)
    u = Conclusion("U")
    u.support(shared, lr=2.0)
    effect.undercut(t, by=u)
    msgs = _warns(t.compile)
    assert any("fellow parent 'CoCause'" in m and "Shared" in m for m in msgs), msgs
    assert not any("attacked source" in m for m in msgs)
    # two undercutters on one node sharing a premise
    t2 = Conclusion("T2")
    a = t2.support(Conclusion("A"), lr=3.0)
    b = t2.support(Conclusion("B"), lr=3.0)
    p = Premise("P")
    a.support(Premise("Pa"), lr=2.0)
    b.support(Premise("Pb"), lr=2.0)
    u1, u2 = Conclusion("U1"), Conclusion("U2")
    u1.support(p, lr=2.0)
    u2.support(p, lr=2.0)
    t2.undercut(a, by=u1)
    t2.undercut(b, by=u2)
    msgs = _warns(t2.compile)
    assert sum("undercutters 'U1' and 'U2'" in m for m in msgs) == 1, msgs
    # disjoint branches: silent (the old attacked-source check still fires)
    t3 = Conclusion("T3")
    s3 = t3.support(Conclusion("S3"), lr=3.0)
    s3.support(Premise("Ps"), lr=2.0)
    t3.undercut(s3, by=Premise("U3"))
    assert _warns(t3.compile) == []
    t4 = Conclusion("T4")
    s4 = t4.support(Conclusion("S4"), lr=3.0)
    ps = s4.support(Premise("Ps4"), lr=2.0)
    u4 = Conclusion("U4")
    u4.support(ps, lr=2.0)
    t4.undercut(s4, by=u4)
    assert any("attacked source" in m and "Ps4" in m for m in _warns(t4.compile))


# ── undercutter subgraphs with descendants (item 32) ─────────────────────

def _uc_effect_graph():
    """T <- A, the A -> T edge undercut by U; U -> V <- K (an effect of the
    undercutter with a co-cause). Returns (t, a, u, v, k)."""
    t = Conclusion("T")
    a = t.support(Premise("A"), lr=3.0)
    u = Conclusion("U")
    u.support(Premise("Pu"), lr=2.0)
    t.undercut(a, by=u)
    v = Conclusion("V")
    v.support(u, lr=4.0)
    k = v.support(Premise("K"), lr=2.0)
    return t, a, u, v, k


def test_undercutter_subgraph_includes_its_effects_and_stops_at_the_attacked_node():
    from probability_flow.aspic.compile import _subgraph
    t, a, u, v, k = _uc_effect_graph()
    assert _names(_subgraph(u)) == ["K", "Pu", "U", "V"]
    assert _names(_ancestors(u)) == ["Pu", "U"]          # ancestry alone, as before
    assert "T" not in _names(_subgraph(u)) and "A" not in _names(_subgraph(u))
    # from an effect of the undercutter the same subgraph comes back
    assert _names(_subgraph(v)) == _names(_subgraph(u))
    # the whole argument still compiles the effect and its co-cause
    assert {"V", "K"} <= {n.name for n in t.compile().nodes}


def test_disjointness_check_sees_an_effects_cocause():
    """An undercutter whose EFFECT shares a co-cause with the attacked source
    is flagged, though the undercutter's own ancestry is disjoint."""
    t = Conclusion("T")
    src = Conclusion("Src")
    t.support(src, lr=3.0)
    shared = src.support(Premise("Shared"), lr=2.0)
    u = Conclusion("U")
    u.support(Premise("Pu"), lr=2.0)
    t.undercut(src, by=u)
    v = Conclusion("V")
    v.support(u, lr=2.0)
    v.support(shared, lr=2.0)                               # the loop
    msgs = _warns(t.compile)
    assert any("attacked source" in m and "Shared" in m for m in msgs), msgs


def test_generator_grows_effects_below_undercutters():
    from probability_flow.aspic.compile import _subgraph
    from probability_flow.aspic.generate import StructuralParams
    p = StructuralParams(undercut_prob=0.6, undercutter_effect_prob=1.0,
                         cocause_prob=0.3, max_depth=3, strict_prob=0.0)
    grown = 0
    for seed in range(6):
        g, arg = _gen(seed, p)
        cause, _effect = _sides(arg)
        for c in cause:
            for src, by in c._undercuts:
                sub = set(_subgraph(by))
                below = sub - set(_ancestors(by))
                grown += len(below)
                assert sub <= g._uc_nodes | {n for n in sub if not isinstance(n, _Claim)}
                # the subgraph never reaches the attacked conclusion or its source
                assert c not in sub and src not in sub
                # everything below is an effect of the head or in an effect's
                # own ancestry (a co-cause); a nested undercutter is not here —
                # it owns a subgraph of its own
                effects = [d for d in below if by in _ancestors(d)]
                assert effects
                assert all(any(n in _ancestors(d) for d in effects) for n in below)
                from probability_flow.aspic.compile import _is_undercutter
                assert not any(_is_undercutter(n) for n in below)
    assert grown > 0
    # the head's effect edge takes the internal polarity coin (rebut possible)
    from probability_flow.aspic.compile import _reachable
    kinds = set()
    for seed in range(20):
        g, arg = _gen(seed, StructuralParams(undercut_prob=0.8, undercutter_effect_prob=1.0,
                                             internal_attack_prob=0.5, max_depth=3,
                                             strict_prob=0.0, cocause_prob=0.0))
        for c in _reachable(arg.target):
            if isinstance(c, _Claim):
                for s, _lr, kind in c._edges:
                    if any(by is s for k2 in _reachable(arg.target) if isinstance(k2, _Claim)
                           for _src, by in k2._undercuts):
                        kinds.add(kind)
    # a rebut from a bare undercutter premise into an effect with no other
    # parent is relabelled undermine post-build, like any such attack
    assert "support" in kinds and kinds & {"rebut", "undermine"}


def test_layout_hangs_an_undercutters_effects_off_the_undercutter():
    import math

    from probability_flow.visualization.image import _depths
    from probability_flow.visualization.layout import radial_positions
    t, a, u, v, k = _uc_effect_graph()
    bn = t.compile()
    depth, effect, outward = _depths(list(bn.nodes), _bn_edges(bn), t)
    d = {n.name: depth[n] for n in bn.nodes}
    assert d["U"] == 2 and d["V"] == d["U"] + 1 and d["K"] == d["V"] + 1
    assert {n.name for n in effect} >= {"V", "K"}
    assert "V" in {m.name for m in outward[u]}            # hangs off U
    pos = radial_positions(bn, t, ring=2.9)
    by = {n.name: n for n in bn.nodes}
    assert abs(math.hypot(*pos[by["V"]]) - 3 * 2.9) < 1e-6
    ang = lambda n: math.atan2(pos[by[n]][1], pos[by[n]][0])   # noqa: E731
    gap = abs((ang("V") - ang("U") + math.pi) % (2 * math.pi) - math.pi)
    assert gap < math.radians(90)                          # in U's sector
    t.assemble()   # renders elsewhere; here only the layout is pinned


def _main_graph(arg):
    """Everything joined to the target by edges, never crossing an undercut
    attachment in either direction."""
    from probability_flow.aspic.compile import _downstream, _upstream

    def step(c):
        out = [m for m in _upstream(c)
               if not any(u is m for _s, u in getattr(c, "_undercuts", []))]
        out += [k for k in _downstream(c)
                if not any(u is c for _s, u in getattr(k, "_undercuts", []))]
        return out
    seen, stack = set(), [arg.target]
    while stack:
        c = stack.pop()
        if c in seen:
            continue
        seen.add(c)
        stack.extend(step(c))
    return seen


@pytest.mark.parametrize("params", [
    dict(n_effects_support=2, n_effects_attack=1, undercut_prob=0.4,
         undercutter_effect_prob=0.7, cocause_prob=0.3, max_depth=3),
    dict(n_effects_support=2, n_effects_attack=1, undercut_prob=0.4,
         undercutter_effect_prob=0.7, cocause_prob=0.5, share_prob=0.5,
         conjunction_prob=0.3, max_depth=3),
    dict(undercut_prob=0.4, undercutter_effect_prob=0.7, share_prob=0.6,
         cocause_prob=0.5, max_depth=4, n_support=3),
])
def test_undercutter_subgraphs_attach_only_through_their_undercut(params):
    """The subgraphs partition the argument: every undercutter's subgraph —
    its ancestry, effects and co-causes — is joined to the rest by exactly
    one link, the undercutter's own attachment to the edge it attacks; a
    nested undercutter owns a disjoint subgraph of its own, attached to the
    enclosing one the same way. Subgraphs are pairwise disjoint, none reaches
    the main graph, and every claim belongs to the main graph or to exactly
    one subgraph."""
    from probability_flow.aspic.compile import _downstream, _subgraph, _upstream
    from probability_flow.aspic.generate import StructuralParams
    p = StructuralParams(**params)
    n_uc = 0
    for seed in range(12):
        g, arg = _gen(seed, p)
        claims = [c for c in _reachable(arg.target) if isinstance(c, _Claim)]
        items = []
        for c in claims:
            for src, by in c._undercuts:
                n_uc += 1
                S = set(_subgraph(by))
                items.append((by, S))
                assert c not in S and src not in S and arg.target not in S
                for n in S:
                    for m in _upstream(n):
                        nested = any(u is m for _s, u in n._undercuts)
                        # an edge source stays inside; an undercutter of one of
                        # n's edges is another subgraph, attached here and only here
                        assert (m in S) != nested, (seed, by.name, n.name, m.name)
                    for k in _downstream(n):
                        if k in S:
                            continue
                        attach = any(u is n for _s, u in getattr(k, "_undercuts", []))
                        assert attach and n is by, (seed, by.name, n.name, k.name)
                attaches = [k for k in _downstream(by)
                            if any(u is by for _s, u in k._undercuts)]
                assert len(attaches) == 1
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                (b1, S1), (b2, S2) = items[i], items[j]
                assert not (S1 & S2), (seed, b1.name, b2.name)      # strictly disjoint
        main = _main_graph(arg)
        for by, S in items:
            assert not (S & main), (seed, by.name)
        covered = main.union(*(S for _b, S in items))
        assert all(c in covered for c in claims)
    assert n_uc > 0


def test_nested_undercutter_owns_a_disjoint_subgraph():
    """U undercuts A -> T; U -> V is itself undercut by U2, and U2 feeds W.
    U2's subgraph (U2 and its effect W) is its own, disjoint from U's, and
    attached to U's only by the undercut on U -> V."""
    from probability_flow.aspic.compile import _subgraph
    t = Conclusion("T")
    a = t.support(Premise("A"), lr=3.0)
    u = Premise("U")
    t.undercut(a, by=u)
    v = Conclusion("V")
    v.support(u, lr=2.0)
    u2 = Premise("U2")
    v.undercut(u, by=u2)
    w = Conclusion("W")
    w.support(u2, lr=2.0)
    assert _names(_subgraph(u)) == ["U", "V"]              # U2 is its own side-debate
    assert _names(_subgraph(u2)) == ["U2", "W"]

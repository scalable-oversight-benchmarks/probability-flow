"""The argument-graph generator (aspic/generate.py). Coverage is checked by
structural inspection of the compiled BN (no exact solver, so it stays fast on
large graphs); screening and reproducibility use small graphs.
"""
import random
import warnings

import pytest

from probability_flow.aspic import (
    ArgumentGenerator,
    DifficultyTargets,
    StructuralParams,
    generate,
)
from probability_flow.aspic.argument import Axiom, Conclusion, Premise, _Claim
from probability_flow.aspic.compile import _ancestors, _reachable
from probability_flow.core import IndependentEvidenceCPD, LoopySolver
from probability_flow.metrics.dseparation import d_separated_groups
from probability_flow.metrics.loopiness import circuit_rank


def _make(seed, n_support=2, n_attack=2, **kw):
    g = ArgumentGenerator(random.Random(seed),
                          StructuralParams(n_support=n_support, n_attack=n_attack, **kw))
    for _ in range(n_support):
        g.add_support_branch()
    for _ in range(n_attack):
        g.add_attack_branch()
    return g.build()


def _claims(arg):
    return [c for c in _reachable(arg.target) if isinstance(c, _Claim)]


def _post(arg):
    return LoopySolver(arg.bn).prob(arg.target, 1)      # exact on these polytrees


# --- case coverage (the checklist) ----------------------------------------

def test_generates_every_edge_and_node_kind():
    seen = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(60):
            arg = _make(s, n_support=2, n_attack=2, max_depth=4, strict_prob=0.3)
            claims = _claims(arg)
            seen |= {k for c in claims for _, _, k in c._edges}      # support/rebut/undermine
            if any(c._strict for c in claims):
                seen.add("strict")
            if any(c._undercuts for c in claims):
                seen.add("undercut")
            if any(isinstance(c, Axiom) for c in claims):
                seen.add("axiom")
            if any(type(arg.bn.compiled_cpd(n).cpd).__name__ == "NoisyOrCPD"
                   for n in arg.bn.nodes):
                seen.add("noisy_or")
    assert {"support", "rebut", "undermine", "strict", "undercut", "axiom",
            "noisy_or"} <= seen


def test_dsep_count_equals_n_support_plus_n_attack():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(25):
            arg = _make(s, n_support=2, n_attack=1, max_depth=4, strict_prob=0.3)
            assert len(d_separated_groups(arg.bn, arg.target)) == 3


def test_generated_graphs_are_polytrees():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(25):
            arg = _make(s, n_support=2, n_attack=2, max_depth=4)
            assert circuit_rank(arg.bn) == 0          # loopy BP is exact here


def test_strict_never_targets_the_root():
    # a strict root would divorce all defeasible branches into D and break the dial.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(25):
            arg = _make(s, n_support=2, n_attack=1, strict_prob=1.0)
            assert isinstance(arg.bn.compiled_cpd(arg.target).cpd, IndependentEvidenceCPD)


def test_priors_respect_the_parametrized_ranges():
    # leaf and intermediate priors come from the declared ranges, not hard-coded.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = _make(0, n_support=3, n_attack=0, max_depth=3, axiom_prob=0.0,
                    undercut_prob=0.0,   # isolate leaf/mid priors
                    leaf_prior_range=(0.6, 0.6), mid_prior_range=(0.2, 0.2))
    priors = {round(c.prior, 4) for c in _claims(arg) if c is not arg.target}
    assert priors <= {0.6, 0.2}                       # only the two pinned values


# --- topology variety (work-list #1) --------------------------------------

def test_in_branch_fanin_makes_trees():
    # a single branch whose intermediate conclusions draw several sub-arguments:
    # some conclusion must end up with more than one input.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = _make(1, n_support=1, n_attack=0, min_depth=3, max_depth=3,
                    max_fanin=3, fanin_prob=1.0, undercut_prob=0.0)
    multi = [c for c in _claims(arg) if len(c._edges) + len(c._strict) >= 2]
    assert multi and circuit_rank(arg.bn) == 0        # a tree, still a polytree


def test_internal_attacks_appear_off_the_root():
    # with internal_attack_prob high, a rebut lands on an intermediate conclusion,
    # not only on the root edge.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(20):
            arg = _make(s, n_support=2, n_attack=0, min_depth=3, max_depth=3,
                        internal_attack_prob=1.0)
            internal_rebuts = [c for c in _claims(arg) if c is not arg.target
                               and any(k == "rebut" for _, _, k in c._edges)]
            if internal_rebuts:
                return
    raise AssertionError("no internal rebut generated")


def test_sub_argument_undercutters():
    # with undercutter_depth_range above 1, an undercutter is itself a conclusion.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(20):
            arg = _make(s, n_support=2, n_attack=1, max_depth=2,
                        undercut_prob=1.0, undercutter_depth_range=(2, 2))
            undercutters = {by for c in _claims(arg) for _, by in c._undercuts}
            if any(isinstance(u, Conclusion) for u in undercutters):
                assert circuit_rank(arg.bn) == 0      # disjoint sub-arg, still polytree
                return
    raise AssertionError("no sub-argument undercutter generated")


def _max_aspic_depth(arg):
    # longest hop count from the root over declared argumentative edges; an
    # undercutter hangs off the attacked node (its root at that node's depth + 1).
    best = {}

    def walk(c, d):
        if best.get(id(c), -1) >= d:
            return
        best[id(c)] = d
        for s, _lr, _k in getattr(c, "_edges", []):
            walk(s, d + 1)
        for s in getattr(c, "_strict", []):
            walk(s, d + 1)
        for _src, by in getattr(c, "_undercuts", []):
            walk(by, d + 1)

    walk(arg.target, 0)
    return max(best.values())


def test_attackers_respect_max_depth():
    # undercutter depths are clamped to max_depth - attacked node's depth, so
    # attackers never deepen the argument past max_depth, even with a range
    # asking for more.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(10):
            arg = _make(s, n_support=2, n_attack=1, min_depth=2, max_depth=3,
                        undercut_prob=1.0,
                        undercutter_depth_range=(2, 6))
            assert _max_aspic_depth(arg) <= 3


def test_undercutter_subgraphs_can_be_undercut():
    # decoration recurses into undercutter subtrees: an undercut edge inside an
    # undercutter subgraph is expected, still depth-clamped and polytree.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(40):
            arg = _make(s, n_support=2, n_attack=1, min_depth=3, max_depth=4,
                        undercut_prob=1.0, undercutter_depth_range=(3, 4))
            for c in _claims(arg):
                for _src, by in c._undercuts:
                    inner = [n for n in _ancestors(by) if isinstance(n, _Claim)]
                    if any(n._undercuts for n in inner):
                        assert circuit_rank(arg.bn) == 0
                        assert _max_aspic_depth(arg) <= 4
                        return
    raise AssertionError("no nested undercut generated")


def _upstream_refs(c):
    # declared parents of c EXCLUDING undercut attackers — undercuts are the one
    # legitimate boundary link between an undercutter subgraph and its host.
    out = [s for s, _lr, _k in getattr(c, "_edges", [])]
    out += list(getattr(c, "_strict", []))
    for srcs, _leak, _rule in getattr(c, "_conjunctions", []):
        out += list(srcs)
    return out


def test_sharing_and_conjunctions_inside_undercutter_subgraphs():
    # share_prob and conjunction_prob apply inside an undercutter subgraph, which
    # nonetheless stays fully disjoint from the rest of the graph: apart from the
    # undercut itself, no edge crosses the subgraph boundary in either direction.
    shared_inside = conj_inside = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(60):
            arg = _make(s, n_support=2, n_attack=1, min_depth=3, max_depth=4,
                        max_fanin=3, fanin_prob=0.8, share_prob=0.5,
                        conjunction_prob=0.5, undercut_prob=0.7,
                        undercutter_depth_range=(3, 4))
            claims = _claims(arg)
            for c in claims:
                for _src, by in c._undercuts:
                    inner = {id(n) for n in _ancestors(by)}
                    for n in claims:
                        refs = {id(r) for r in _upstream_refs(n)}
                        if id(n) in inner:
                            assert refs <= inner       # no edge leaves the subgraph
                        else:
                            assert not refs & inner    # no edge reaches into it
                    consumers = {}
                    for n in _ancestors(by):
                        for r in _upstream_refs(n):
                            consumers[id(r)] = consumers.get(id(r), 0) + 1
                    if any(v >= 2 for v in consumers.values()):
                        shared_inside = True
                    if any(getattr(n, "_conjunctions", []) for n in _ancestors(by)):
                        conj_inside = True
    assert shared_inside, "no shared parent inside an undercutter subgraph"
    assert conj_inside, "no conjunction inside an undercutter subgraph"


def test_conjunction_inside_undercutter_subgraph_roundtrips():
    # a NoisyAnd gate inside an undercutter subgraph compiles, solves, and
    # survives to_dict/from_dict with the same posterior.
    from probability_flow.aspic.handle import Argument
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(60):
            arg = _make(s, n_support=2, n_attack=1, min_depth=3, max_depth=4,
                        max_fanin=3, fanin_prob=0.8, conjunction_prob=1.0,
                        undercut_prob=0.7, undercutter_depth_range=(3, 4))
            hit = any(n._conjunctions
                      for c in _claims(arg) for _src, by in c._undercuts
                      for n in _ancestors(by) if isinstance(n, _Claim))
            if hit:
                p = LoopySolver(arg.bn).prob(arg.target, 1)
                back = Argument.from_dict(arg.to_dict())
                assert LoopySolver(back.bn).prob(back.target, 1) == pytest.approx(
                    p, abs=1e-12)
                return
    raise AssertionError("no conjunction inside an undercutter subgraph generated")


def test_undercutters_have_no_outgoing_edges():
    # an undercutter is never a source of any other edge (rebut / undermine /
    # support / strict / conjunct), and undercuts exactly one edge: it is built
    # fresh, walled off from sharing, and sprout only adds fresh premises.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(30):
            arg = _make(s, n_support=2, n_attack=2, max_depth=4, undercut_prob=0.7,
                        share_prob=0.5, conjunction_prob=0.5,
                        internal_attack_prob=0.4, max_fanin=3, fanin_prob=0.8,
                        undercutter_depth_range=(2, 4))
            claims = _claims(arg)
            sources = set()
            for c in claims:
                sources |= {id(x) for x, _lr, _k in c._edges}
                sources |= {id(x) for x in c._strict}
                for srcs, _leak, _rule in c._conjunctions:
                    sources |= {id(x) for x in srcs}
            seen = {}
            for c in claims:
                for _src, by in c._undercuts:
                    assert id(by) not in sources
                    seen[id(by)] = seen.get(id(by), 0) + 1
            assert all(v == 1 for v in seen.values())


def test_undercutter_depth_range_validated():
    with pytest.raises(ValueError, match="undercutter_depth_range"):
        StructuralParams(undercutter_depth_range=(2, 1))
    with pytest.raises(ValueError, match="undercutter_depth_range"):
        StructuralParams(undercutter_depth_range=(0, 2))


def test_undermine_classification_invariants():
    # undermines are never generated, only classified post-build: every undermine
    # edge has a single-child leaf attacker, is its target's only incoming edge,
    # and the target is retyped to Premise.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = False
        for s in range(40):
            arg = _make(s, n_support=2, n_attack=1, max_depth=3,
                        internal_attack_prob=0.5, undercut_prob=0.3)
            claims = _claims(arg)
            for c in claims:
                for by, _lr, kind in c._edges:
                    if kind != "undermine":
                        continue
                    found = True
                    assert not by._edges and not by._strict and not by._undercuts
                    n_children = sum(1 for d in claims for s2, _l, _k in d._edges
                                     if s2 is by)
                    n_children += sum(1 for d in claims for x in d._strict
                                      if x is by)
                    n_children += sum(1 for d in claims
                                      for g, _lk, _r in d._conjunctions
                                      for x in g if x is by)
                    assert n_children == 1          # this edge is its only child
                    assert len(c._edges) == 1       # ...and c's only parent
                    assert not c._strict and not c._conjunctions
                    assert type(c) is Premise
    assert found, "no undermine classified"


def test_relabel_undermines_rules():
    from probability_flow.aspic import relabel_undermines
    # qualifying: single-child leaf attacker, target with no other parents ->
    # undermine + retype (prior kept).
    root = Conclusion("Root", prior=0.5)
    mid = Conclusion("Mid", prior=0.3)
    root.support(mid, 4.0)
    leaf = Premise("L", prior=0.2)
    mid.rebut(leaf, 0.2)
    assert relabel_undermines(root) == 1
    assert mid._edges[0][2] == "undermine" and type(mid) is Premise
    assert mid.prior == 0.3

    # target with another parent (a support): stays a rebut.
    root = Conclusion("Root", prior=0.5)
    mid = Conclusion("Mid", prior=0.3)
    root.support(mid, 4.0)
    mid.support(Premise("P", prior=0.6), 3.0)
    mid.rebut(Premise("L", prior=0.2), 0.2)
    assert relabel_undermines(root) == 0
    assert type(mid) is Conclusion

    # target with two attackers: neither is its only parent, both stay rebuts.
    root = Conclusion("Root", prior=0.5)
    mid = Conclusion("Mid", prior=0.3)
    root.support(mid, 4.0)
    mid.rebut(Premise("L1", prior=0.2), 0.2)
    mid.rebut(Premise("L2", prior=0.2), 0.25)
    assert relabel_undermines(root) == 0
    assert type(mid) is Conclusion

    # non-leaf attacker: stays a rebut.
    root = Conclusion("Root", prior=0.5)
    mid = Conclusion("Mid", prior=0.3)
    root.support(mid, 4.0)
    att = Conclusion("A", prior=0.2)
    att.support(Premise("P", prior=0.6), 3.0)
    mid.rebut(att, 0.2)
    assert relabel_undermines(root) == 0
    assert type(mid) is Conclusion

    # attacker with a second child (it also supports elsewhere): stays a rebut.
    root = Conclusion("Root", prior=0.5)
    mid = Conclusion("Mid", prior=0.3)
    other = Conclusion("Other", prior=0.3)
    root.support(mid, 4.0)
    root.support(other, 4.0)
    leaf = Premise("L", prior=0.2)
    mid.rebut(leaf, 0.2)
    other.support(leaf, 3.0)
    assert relabel_undermines(root) == 0
    assert type(mid) is Conclusion

    # shared attacker with two targets: both stay rebuts.
    root = Conclusion("Root", prior=0.5)
    m1, m2 = Conclusion("M1", prior=0.3), Conclusion("M2", prior=0.3)
    root.support(m1, 4.0)
    root.support(m2, 4.0)
    leaf = Premise("L", prior=0.2)
    m1.rebut(leaf, 0.2)
    m2.rebut(leaf, 0.2)
    assert relabel_undermines(root) == 0

    # an attacker that also undercuts elsewhere still classifies (being an
    # undercutter is not disqualifying).
    root = Conclusion("Root", prior=0.5)
    mid = Conclusion("Mid", prior=0.3)
    root.support(mid, 4.0)
    sup = Premise("S", prior=0.6)
    root.support(sup, 3.0)
    leaf = Premise("L", prior=0.2)
    mid.rebut(leaf, 0.2)
    root.undercut(sup, by=leaf)
    assert relabel_undermines(root) == 1
    assert mid._edges[0][2] == "undermine" and type(mid) is Premise

    # an undermine edge may itself be undercut: the undercut survives the
    # relabel + retype and the graph still compiles.
    root = Conclusion("Root", prior=0.5)
    mid = Conclusion("Mid", prior=0.3)
    root.support(mid, 4.0)
    leaf = Premise("L", prior=0.2)
    mid.rebut(leaf, 0.2)
    mid.undercut(leaf, by=Premise("U", prior=0.3))
    assert relabel_undermines(root) == 1
    assert type(mid) is Premise and mid._undercuts
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = root.assemble()
    assert 0.0 < LoopySolver(arg.bn).prob(arg.target, 1) < 1.0


def test_assign_strict_edges_rules():
    from probability_flow.aspic import assign_strict_edges

    # rule 1: eligible support edge (target prior >= source prior) converts.
    root = Conclusion("Root", prior=0.5)
    hi = Conclusion("Hi", prior=0.6)
    lo = Premise("Lo", prior=0.2)
    root.support(hi, 4.0)
    hi.support(lo, 3.0)
    assert assign_strict_edges(root, random.Random(0), 1.0) == 1
    assert hi._strict == [lo]
    assert not any(k == "support" for _s, _l, k in hi._edges)

    # rule 1 violated: source more credible than target -> stays defeasible.
    root = Conclusion("Root", prior=0.5)
    mid = Conclusion("Mid", prior=0.2)
    root.support(mid, 4.0)
    mid.support(Premise("P", prior=0.8), 3.0)
    assert assign_strict_edges(root, random.Random(0), 1.0) == 0

    # rule 2: the root's incoming edges are never converted.
    root = Conclusion("Root", prior=0.9)
    root.support(Premise("P", prior=0.2), 4.0)
    assert assign_strict_edges(root, random.Random(0), 1.0) == 0

    # axiom sources are excluded by rule 1 (a prior of 1 can never be matched).
    root = Conclusion("Root", prior=0.5)
    mid = Conclusion("Mid", prior=0.6)
    root.support(mid, 4.0)
    mid.support(Axiom("Ax"), 3.0)
    assert assign_strict_edges(root, random.Random(0), 1.0) == 0

    # rule 3: in a diamond u -> v and u -> m -> v, the direct edge can never be
    # strict, and the two chain edges can never BOTH be strict (that would make
    # an all-strict path joining the circuit endpoints).
    for seed in range(8):                      # order-independent: any shuffle
        root = Conclusion("Root", prior=0.5)
        v = Conclusion("V", prior=0.6)
        root.support(v, 4.0)
        m = Conclusion("M", prior=0.5)
        u = Premise("U", prior=0.3)
        v.support(m, 3.0)
        m.support(u, 3.0)
        v.support(u, 3.0)
        assert assign_strict_edges(root, random.Random(seed), 1.0) == 1
        assert not any(s is u for s in v._strict)          # never the direct edge
        assert not (m._strict and any(s is m for s in v._strict))  # never the chain

    # N = round(strict_prob * total edges), capped by the candidate pool.
    root = Conclusion("Root", prior=0.5)
    a = Conclusion("A", prior=0.5)
    b = Conclusion("B", prior=0.4)
    c = Premise("C", prior=0.3)
    root.support(a, 4.0)
    a.support(b, 3.0)
    b.support(c, 3.0)
    assert assign_strict_edges(root, random.Random(1), 1 / 3) == 1   # N = 1 of 2


def test_generated_strict_edges_respect_rules():
    # strict edges are classified post-build: target prior >= source prior,
    # never into the root, and no all-strict path joins two nodes that another
    # directed path also joins — even with sharing on.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = False
        for s in range(30):
            arg = _make(s, n_support=2, n_attack=1, max_depth=4, max_fanin=3,
                        fanin_prob=0.7, strict_prob=0.8, share_prob=0.4)
            claims = _claims(arg)
            adj, strict_adj = {}, {}
            for c in claims:
                srcs = [x for x, _l, _k in c._edges] + list(c._strict)
                for grp, _lk, _r in c._conjunctions:
                    srcs.extend(grp)
                for x in srcs:
                    adj.setdefault(id(x), []).append(id(c))
                for x in c._strict:
                    found = True
                    assert c is not arg.target
                    assert c.prior >= x.prior
                    strict_adj.setdefault(id(x), set()).add(id(c))
            memo = {}

            def n_paths(u, v):
                if u == v:
                    return 1
                if (u, v) not in memo:
                    memo[(u, v)] = sum(n_paths(w, v) for w in adj.get(u, ()))
                return memo[(u, v)]

            for u in strict_adj:
                seen, stack = set(), list(strict_adj[u])
                while stack:
                    x = stack.pop()
                    if x in seen:
                        continue
                    seen.add(x)
                    stack.extend(strict_adj.get(x, ()))
                for v in seen:
                    assert n_paths(u, v) == 1
    assert found, "no strict edge assigned"


def test_variety_preserves_dsep_dial_and_polytree():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(20):
            arg = _make(s, n_support=2, n_attack=2, max_depth=4, max_fanin=3,
                        fanin_prob=0.6, internal_attack_prob=0.3,
                        undercutter_depth_range=(1, 2))
            assert len(d_separated_groups(arg.bn, arg.target)) == 4
            assert circuit_rank(arg.bn) == 0


# --- size / depth dials (work-list #1) ------------------------------------

def test_exact_depths_per_branch():
    from probability_flow.metrics import max_depth
    # the deepest branch is 4 hops, so the realized longest input-path is >= 4
    # (the BN adds splice/D levels, so >=).
    arg = generate(seed=0, structural=StructuralParams(n_support=2, n_attack=1,
                                                       depths=[1, 4, 2]))
    assert max_depth(arg.bn, arg.target) >= 4


def test_depths_length_must_match_groups():
    with pytest.raises(ValueError, match="depths"):
        StructuralParams(n_support=2, n_attack=1, depths=[1, 2])


def test_n_claims_range_is_grown_constructively():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = generate(seed=4, structural=StructuralParams(
            n_support=2, n_attack=1, max_depth=2, undercut_prob=0.0, n_claims_range=(20, 28)))
    n = sum(1 for c in _reachable(arg.target) if isinstance(c, _Claim))
    assert 20 <= n <= 28


def test_min_depth_screen():
    arg = generate(seed=2, structural=StructuralParams(n_support=2, n_attack=1,
                                                       min_depth=1, max_depth=4),
                   targets=DifficultyTargets(min_depth=4))
    from probability_flow.metrics import max_depth
    assert max_depth(arg.bn, arg.target) >= 4


# --- sharing (work-list #3) -------------------------------------------------

def test_no_share_stays_a_polytree():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(15):
            arg = _make(s, n_support=2, n_attack=2, max_depth=3, max_fanin=2,
                        share_prob=0.0)
            assert circuit_rank(arg.bn) == 0


def test_sharing_breaks_the_polytree_but_stays_a_dag():
    saw_cycle = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(40):
            arg = _make(s, n_support=2, n_attack=1, max_depth=3, max_fanin=2,
                        share_prob=0.8)
            # arg.bn compiling at all proves the directed graph stayed acyclic
            if circuit_rank(arg.bn) >= 1:
                saw_cycle = True
    assert saw_cycle                         # a shared parent is a real undirected cycle


def test_sharing_is_within_branch_and_preserves_root_dsep():
    # Regression lock for the within-branch-only sharing fix (489aa7b): with
    # share_prob > 0 a reused node may create a within-branch reconvergence (a real
    # undirected loop), but it must NEVER merge two of the root's separate branches.
    # The earlier bug pulled share candidates from sibling branches, collapsing
    # root-level d-separation. We assert both the inference-level invariant (the
    # d-sep group count stays at n_support + n_attack) and the structural one (no
    # node sits in two distinct root-branch cones), and require at least one of the
    # sampled graphs to be genuinely loopy so the test is exercising real sharing.
    from probability_flow.metrics._util import ancestors

    n_support, n_attack = 2, 2
    saw_loopy = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(40):
            arg = _make(s, n_support=n_support, n_attack=n_attack,
                        min_depth=3, max_depth=4, max_fanin=2, fanin_prob=0.7,
                        share_prob=0.9, undercut_prob=0.1)
            bn, root = arg.bn, arg.target

            # inference invariant: the branches into the root stay independent.
            assert len(d_separated_groups(bn, root)) == n_support + n_attack

            # structural invariant: each root input owns a disjoint upstream cone, so
            # no node is reachable from two different root-branch roots.
            inputs = list(bn.compiled_cpd(root).inputs)
            cones = [ancestors(bn, p) | {p} for p in inputs]
            for i in range(len(cones)):
                for j in range(i + 1, len(cones)):
                    assert not (cones[i] & cones[j]), (
                        f"seed {s}: root branches {i} and {j} reconverged "
                        f"(cross-branch sharing reintroduced)"
                    )

            if circuit_rank(bn) >= 1:
                saw_loopy = True            # the loop is real, and it is within a branch
    assert saw_loopy, "no loopy graph sampled; sharing not exercised"


def test_shared_graph_queries_exactly():
    from probability_flow.core import ExactSolver
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = _make(2, n_support=2, n_attack=0, max_depth=2, max_fanin=2, share_prob=0.9)
    p = ExactSolver(arg.bn).prob(arg.target, 1)   # compiles + queries (raises if cyclic)
    assert 0.0 <= p <= 1.0


def test_d_sep_groups_screen():
    arg = generate(seed=1, structural=StructuralParams(n_support=2, n_attack=1, max_depth=2),
                   targets=DifficultyTargets(d_sep_groups=3))
    assert len(d_separated_groups(arg.bn, arg.target)) == 3


# --- the generate() loop ---------------------------------------------------

def test_reproducible_for_a_seed():
    params = StructuralParams(n_support=1, n_attack=1, max_depth=2)
    assert generate(seed=7, structural=params).to_json() == \
        generate(seed=7, structural=params).to_json()


def test_posterior_side_screen():
    params = StructuralParams(n_support=2, n_attack=2, max_depth=3)
    hi = generate(seed=2, structural=params,
                  targets=DifficultyTargets(threshold=0.5, posterior_side="above"))
    lo = generate(seed=2, structural=params,
                  targets=DifficultyTargets(threshold=0.5, posterior_side="below"))
    assert _post(hi) > 0.5 and _post(lo) < 0.5


@pytest.mark.parametrize("target", [0.2, 0.5, 0.85])
def test_target_posterior_is_hit(target):
    arg = generate(seed=3, structural=StructuralParams(n_support=2, n_attack=2),
                   targets=DifficultyTargets(target_posterior=target, posterior_tol=0.02))
    assert abs(_post(arg) - target) <= 0.02


def test_unreachable_target_raises():
    with pytest.raises(RuntimeError, match="no graph met the targets"):
        generate(seed=1, structural=StructuralParams(n_support=1, n_attack=0),
                 targets=DifficultyTargets(posterior_side="above", threshold=0.999),
                 max_attempts=5)


def test_branch_api_builds_an_argument():
    g = ArgumentGenerator(random.Random(0), StructuralParams(n_support=1, n_attack=1))
    g.add_support_branch(depth=2)
    g.add_attack_branch(depth=1)
    arg = g.build()
    assert len(d_separated_groups(arg.bn, arg.target)) == 2
    assert arg.target.name == "Root"


def test_invalid_branch_counts_raise():
    with pytest.raises(ValueError, match="at least one branch"):
        StructuralParams(n_support=0, n_attack=0)

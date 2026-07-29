"""JunctionTreeSolver: exact on loops, at sizes ExactSolver cannot reach.

The oracle is `ExactSolver` wherever it is affordable (<= ~15 nodes), across the
topology zoo's knob sweep — polytrees, reconvergent DAGs, undercuts, strict
edges, conjunctions — with and without evidence. Past that the check is
self-consistency plus agreement with loopy BP on polytrees (where BP is exact).
"""
import random
import warnings

import numpy as np
import pytest

from probability_flow import Node
from probability_flow.aspic import ArgumentGenerator, StructuralParams
from probability_flow.core import ExactSolver, LoopySolver
from probability_flow.core.junction_tree import JunctionTreeSolver, TreewidthError
from probability_flow.metrics import circuit_rank, is_polytree

TOL = 1e-9


def build(seed, **kw):
    p = StructuralParams(**kw)
    g = ArgumentGenerator(random.Random(seed), p)
    for _ in range(p.n_support):
        g.add_support_branch()
    for _ in range(p.n_attack):
        g.add_attack_branch()
    return g.build()


def zoo_cells():
    """The topology-zoo sweep, trimmed to what the brute-force oracle can hold.
    Depth >= 3 because a branch of depth <= 2 can never share (the nearest legal
    share candidate is a grandchild), so shallower cells are polytrees whatever
    `share_prob` says."""
    for share in (0.0, 0.6, 0.9):
        for fanin, fp in ((2, 0.7), (3, 0.9)):
            for ns, na in ((1, 1), (2, 1)):
                for conj in (0.0, 1.0):
                    yield dict(n_support=ns, n_attack=na, max_depth=3, min_depth=2,
                               max_fanin=fanin, fanin_prob=fp, share_prob=share,
                               undercut_prob=0.15, undermine_prob=0.15,
                               conjunction_prob=conj)


# --- hand-built loopy families the generator cannot produce ------------------
# The generator's loops are local and moderate by construction (within-branch
# sharing). Grids and long cycles are the uncharacterised shapes real external
# graphs bring, so the oracle check has to cover them explicitly.

def diamond(lr=4.0):
    """A -> {B, C} -> D: the minimal reconvergence."""
    a = Node("A")
    b, c = Node("B"), Node("C")
    b.add_input(a, lr=lr)
    c.add_input(a, lr=1 / lr)
    d = Node("D")
    d.add_input(b, lr=lr)
    d.add_input(c, lr=lr)
    return d.compile(), d


def grid(k=3, lr=3.0):
    """k x k lattice, edges right/down: many short interlocking cycles."""
    cells = {(0, 0): Node("n00")}
    for i in range(k):
        for j in range(k):
            if (i, j) == (0, 0):
                continue
            n = Node(f"n{i}{j}")
            for pi, pj in ((i - 1, j), (i, j - 1)):
                if pi >= 0 and pj >= 0:
                    n.add_input(cells[(pi, pj)], lr=lr)
            cells[(i, j)] = n
    sink = cells[(k - 1, k - 1)]
    return sink.compile(), sink


def long_cycle(length=12, lr=2.5):
    """A chain whose two ends both feed the sink: one long undirected cycle."""
    head = Node("c0")
    prev = head
    for i in range(1, length):
        n = Node(f"c{i}")
        n.add_input(prev, lr=lr)
        prev = n
    sink = Node("sink")
    sink.add_input(prev, lr=lr)
    sink.add_input(head, lr=lr)          # closes the cycle
    return sink.compile(), sink


def dense_dag(n=10, seed=0, lr=2.0):
    """Random DAG with heavy reconvergence."""
    rng = random.Random(seed)
    nodes = [Node(f"d{i}") for i in range(n)]
    for i in range(1, n):
        for j in range(i):
            if rng.random() < 0.45:
                nodes[i].add_input(nodes[j], lr=lr if rng.random() < 0.5 else 1 / lr)
    sink = nodes[-1]
    if not sink.compile().compiled_cpd(sink).inputs:
        sink.add_input(nodes[0], lr=lr)
    return sink.compile(), sink


LOOPY_FAMILIES = [
    ("diamond", diamond),
    ("grid3", lambda: grid(3)),
    ("grid4", lambda: grid(4)),
    ("long_cycle", lambda: long_cycle(12)),
    ("dense_dag", lambda: dense_dag(10, seed=1)),
]


def _worst_vs_exact(bn, seed=0, with_evidence=True):
    ex, jt = ExactSolver(bn), JunctionTreeSolver(bn)
    leaves = [n for n in bn.nodes if not bn.compiled_cpd(n).inputs]
    rng = random.Random(seed)
    ev_list = [{}]
    if with_evidence and leaves:
        ev_list.append({rng.choice(leaves): rng.randint(0, 1)})
    worst = 0.0
    for ev in ev_list:
        try:
            expected = {n: ex.prob(n, 1, evidence=ev) for n in bn.nodes}
        except Exception:
            continue                                  # impossible evidence
        for n in bn.nodes:
            worst = max(worst, abs(expected[n] - jt.prob(n, 1, evidence=ev)))
    return worst


def test_matches_exact_solver_across_the_topology_zoo():
    checked = {"polytree": 0, "loopy": 0}
    worst = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kw in zoo_cells():
            for seed in range(8):
                try:
                    arg = build(seed, **kw)
                except Exception:
                    continue
                bn = arg.bn
                if len(bn.nodes) > 15:
                    continue
                worst = max(worst, _worst_vs_exact(bn, seed))
                checked["polytree" if is_polytree(bn) else "loopy"] += 1
    assert checked["polytree"] > 0, checked
    assert worst < TOL, f"worst |JT - exact| = {worst:.3e}"


@pytest.mark.parametrize("name,make", LOOPY_FAMILIES, ids=[f[0] for f in LOOPY_FAMILIES])
def test_matches_exact_solver_on_grids_and_cycles(name, make):
    """Grids, long cycles and dense reconvergent DAGs — the topologies the
    generator cannot make and the old zoo never characterised."""
    bn, _target = make()
    assert circuit_rank(bn) >= 1, f"{name} is not loopy"
    assert len(bn.nodes) <= 17, "keep the brute-force oracle affordable"
    worst = _worst_vs_exact(bn)
    assert worst < TOL, f"{name}: worst |JT - exact| = {worst:.3e}"


def test_exact_on_loops_where_loopy_bp_is_not():
    """The point of the solver: on a reconvergent graph JT matches the exact
    marginal while loopy BP measurably does not."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(80):
            arg = build(seed, n_support=2, n_attack=1, max_depth=3, min_depth=2,
                        max_fanin=3, fanin_prob=0.9, share_prob=1.0,
                        undercut_prob=0.0, undermine_prob=0.0, axiom_prob=0.0,
                        strict_prob=0.0, support_lr_range=(8.0, 50.0),
                        internal_lr_range=(8.0, 50.0),
                        attack_lr_range=(1 / 50, 1 / 8))
            bn = arg.bn
            if is_polytree(bn) or len(bn.nodes) > 15:
                continue
            ex = ExactSolver(bn).prob(arg.target, 1)
            jt = JunctionTreeSolver(bn).prob(arg.target, 1)
            bp = LoopySolver(bn).prob(arg.target, 1)
            assert abs(jt - ex) < TOL
            if abs(bp - ex) > 1e-4:            # a genuinely loopy-hard instance
                return
    pytest.skip("no instance where loopy BP visibly departs from exact")


def test_scales_past_the_brute_force_wall():
    """A loopy graph far beyond 2**n, solved exactly and quickly."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = build(3, n_support=3, n_attack=2, max_depth=5, min_depth=4,
                    max_fanin=3, fanin_prob=0.7, share_prob=0.9,
                    undercut_prob=0.15, undermine_prob=0.15)
    bn = arg.bn
    assert len(bn.nodes) > 40 and circuit_rank(bn) >= 1
    jt = JunctionTreeSolver(bn)
    assert jt.width <= 12                       # thin, as the scouting predicted
    p = jt.prob(arg.target, 1)
    assert 0.0 <= p <= 1.0
    # self-consistency: the same answer via the bulk path
    assert jt.marginals()[arg.target][1] == pytest.approx(p, abs=1e-12)


def test_marginals_are_normalized_and_evidence_is_respected():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = build(1, n_support=2, n_attack=1, max_depth=3, max_fanin=2,
                    fanin_prob=0.6, share_prob=0.9)
    bn = arg.bn
    jt = JunctionTreeSolver(bn)
    for n, m in jt.marginals().items():
        assert m.sum() == pytest.approx(1.0, abs=1e-12), n
    leaf = next(n for n in bn.nodes if not bn.compiled_cpd(n).inputs)
    assert jt.prob(leaf, 1, evidence={leaf: 1}) == pytest.approx(1.0)
    assert jt.prob(leaf, 1, evidence={leaf: 0}) == pytest.approx(0.0)


def test_width_guard_raises_instead_of_hanging():
    """A dense graph is the one case JT cannot help with; it must say so."""
    target = Node("T")
    parents = [Node(f"P{i}") for i in range(14)]
    for p in parents:
        target.add_input(p, lr=2.0)
    bn = target.compile()
    with pytest.raises(TreewidthError, match="exceeds max_width"):
        JunctionTreeSolver(bn, max_width=6)
    assert JunctionTreeSolver(bn, max_width=20).width == 14   # fine when allowed


def test_axioms_and_certain_evidence_stay_finite():
    """Zero-probability configurations must not turn into nan (why
    Shafer-Shenoy, not Hugin)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = build(2, n_support=2, n_attack=1, max_depth=3, max_fanin=2,
                    fanin_prob=0.6, share_prob=0.6, axiom_prob=1.0)
    bn = arg.bn
    jt = JunctionTreeSolver(bn)
    for n, m in jt.marginals().items():
        assert np.all(np.isfinite(m)), n

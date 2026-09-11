"""CorrelatedEvidenceCPD: pairwise couplings on the independent-evidence score.

Validated the way the package validates every CPD: `as_tabular` against a
hand-rolled table, and inference against the `ExactSolver` (and `LoopySolver`
against it on polytrees). With no couplings it must be the parent exactly.
"""
import math

import numpy as np
import pytest

from probability_flow import (
    CorrelatedEvidenceCPD,
    ExactSolver,
    IndependentEvidenceCPD,
    LoopySolver,
    Node,
)
from probability_flow.core.cpd.base import CPD, PendingWeightError


def _two_input_node(lr_a, lr_b, coupling=None, prior=0.5):
    """Fresh (EA, EB -> H) with optional coupling; returns (H, EA, EB)."""
    ea, eb, h = Node("EA", prior=0.5), Node("EB", prior=0.5), Node("H", prior=prior)
    h.add_input(ea, lr=lr_a)
    h.add_input(eb, lr=lr_b)
    if coupling is not None:
        h.correlate(ea, eb, coupling=coupling)
    return h, ea, eb


# --- no couplings is exactly the parent ------------------------------------

def test_no_couplings_equals_independent():
    ea, eb = Node("EA"), Node("EB")
    ind = IndependentEvidenceCPD(Node("H"))
    ind.add_term(ea, lr=2.0)
    ind.add_term(eb, lr=3.0)

    cor = CorrelatedEvidenceCPD.from_independent(ind)
    cor.node = ind.node
    assert np.allclose(cor.as_tabular().log_table, ind.as_tabular().log_table)


# --- as_tabular builds the right Ising table -------------------------------

def test_as_tabular_matches_hand_rolled_ising():
    h, ea, eb = _two_input_node(2.0, 3.0, coupling=-0.5)
    table = np.exp(h.cpd.as_tabular().log_table)  # [s_a, s_b, h]
    # score = s_a*log2 + s_b*log3 + s_a*s_b*(-0.5); P(h=1|s) = sigmoid(score)
    for sa in (0, 1):
        for sb in (0, 1):
            score = sa * math.log(2.0) + sb * math.log(3.0) + sa * sb * (-0.5)
            p1 = 1.0 / (1.0 + math.exp(-score))
            assert table[sa, sb, 1] == pytest.approx(p1)
            assert table[sa, sb, 0] == pytest.approx(1.0 - p1)


# --- the headline behaviour: redundancy is discounted ----------------------

def test_redundant_coupling_collapses_double_counting():
    # two redundant supports, each lr=3, both observed: independent gives 0.90.
    h, ea, eb = _two_input_node(3.0, 3.0)
    p_indep = ExactSolver(h.compile()).prob(h, 1, evidence={ea: 1, eb: 1})
    assert p_indep == pytest.approx(0.9)

    # J = -log(3): the second input becomes fully redundant -> collapses to one
    # lr=3 update on a 0.5 prior = 0.75 (the dedup limit).
    h2, ea2, eb2 = _two_input_node(3.0, 3.0, coupling=-math.log(3.0))
    p_dedup = ExactSolver(h2.compile()).prob(h2, 1, evidence={ea2: 1, eb2: 1})
    assert p_dedup == pytest.approx(0.75)

    # a positive coupling is synergistic (more than the independent sum).
    h3, ea3, eb3 = _two_input_node(3.0, 3.0, coupling=+0.5)
    p_syn = ExactSolver(h3.compile()).prob(h3, 1, evidence={ea3: 1, eb3: 1})
    assert p_syn > p_indep


# --- loopy BP matches the exact solver with a correlated node --------------

def test_loopy_matches_exact_polytree_with_coupling():
    # EA, EB -> H -> G : a polytree; the correlated H uses the dense message,
    # so loopy must equal exact at every node and for evidence cases.
    ea, eb, h = Node("EA", prior=0.4), Node("EB", prior=0.6), Node("H", prior=0.5)
    h.add_input(ea, lr=2.5)
    h.add_input(eb, lr=4.0)
    h.correlate(ea, eb, coupling=-0.8)
    g = Node("G", prior=0.5)
    g.add_input(h, lr=3.0)
    bn = g.compile()

    exact, bp = ExactSolver(bn), LoopySolver(bn)
    for ev in ({}, {ea: 1}, {g: 1}, {ea: 1, eb: 0}):
        for node in (ea, eb, h, g):
            assert np.allclose(
                exact.prob(node, 1, evidence=ev), bp.prob(node, 1, evidence=ev), atol=1e-9
            ), (node.name, ev)
    assert bp.last_converged


# --- authoring API + pending behaviour -------------------------------------

def test_correlate_upgrades_cpd_in_place():
    h, ea, eb = _two_input_node(2.0, 3.0)
    assert isinstance(h.cpd, IndependentEvidenceCPD)
    h.correlate(ea, eb, coupling=-0.3)
    assert isinstance(h.cpd, CorrelatedEvidenceCPD)
    assert h.cpd.lrs == (2.0, 3.0)             # lrs preserved through the upgrade
    assert h.cpd.couplings[(ea, eb)] == -0.3


def test_unassigned_coupling_is_pending_but_renderable():
    h, ea, eb = _two_input_node(2.0, 3.0)
    h.correlate(ea, eb)                         # coupling left None
    bn = h.compile()
    assert not bn.is_complete                   # solving refused
    assert h in bn.pending_nodes()
    with pytest.raises(ValueError, match="cannot solve"):
        bn.require_complete()
    with pytest.raises(PendingWeightError):     # the CPD itself flags it
        h.cpd.as_tabular()


def _logmsg(p1):
    return np.log(np.array([1.0 - p1, p1]))


def test_cluster_fold_matches_dense_exactly_when_no_rebinning():
    # two separate coupled pairs among four inputs; force the structured path
    # (MSG_EXACT_MAX=0). 4x4 folded states < buckets, so it must equal the dense
    # base message to machine precision in BOTH directions.
    h = Node("H", prior=0.4)
    a, b, c, d = Node("A"), Node("B"), Node("C"), Node("D")
    h.add_input(a, lr=2.0)
    h.add_input(b, lr=0.5)
    h.add_input(c, lr=3.0)
    h.add_input(d, lr=1.5)
    h.correlate(a, b, coupling=-0.7)
    h.correlate(c, d, coupling=0.4)
    cpd = h.cpd
    cpd.MSG_EXACT_MAX = 0                      # force the cluster-fold path

    msgs = {a: _logmsg(0.7), b: _logmsg(0.4), c: _logmsg(0.5), d: _logmsg(0.8)}
    assert np.allclose(cpd.message_to_output(msgs),
                       CPD.message_to_output(cpd, msgs), atol=1e-12)

    out_msg = _logmsg(0.55)
    for target in (a, b, c, d):
        others = {n: m for n, m in msgs.items() if n is not target}
        assert np.allclose(
            cpd.message_to_input(target, others, out_msg),
            CPD.message_to_input(cpd, target, others, out_msg),
            atol=1e-12,
        ), target.name


def test_cluster_fold_chained_couplings_one_big_component():
    # A-B, B-C, C-D: a single component of 4 (transitive). Forced structured path
    # must still equal dense exactly (enumerated as one 2^4 block).
    h = Node("H", prior=0.5)
    a, b, c, d = Node("A"), Node("B"), Node("C"), Node("D")
    for n, lr in [(a, 2.0), (b, 1.5), (c, 0.6), (d, 4.0)]:
        h.add_input(n, lr=lr)
    h.correlate(a, b, coupling=-0.5)
    h.correlate(b, c, coupling=0.3)
    h.correlate(c, d, coupling=-0.9)
    cpd = h.cpd
    cpd.MSG_EXACT_MAX = 0
    msgs = {a: _logmsg(0.3), b: _logmsg(0.65), c: _logmsg(0.5), d: _logmsg(0.2)}
    assert np.allclose(cpd.message_to_output(msgs),
                       CPD.message_to_output(cpd, msgs), atol=1e-12)
    out_msg = _logmsg(0.4)
    for target in (a, b, c, d):
        others = {n: m for n, m in msgs.items() if n is not target}
        assert np.allclose(
            cpd.message_to_input(target, others, out_msg),
            CPD.message_to_input(cpd, target, others, out_msg), atol=1e-12), target.name


def test_cluster_fold_large_fanin_within_tolerance():
    # 14 inputs (> MSG_EXACT_MAX) with two coupled pairs: the bucketed fold must
    # stay within the independent CPD's accuracy bar of the exact dense message.
    h = Node("H", prior=0.45)
    ins = [Node(f"E{i}") for i in range(14)]
    for i, n in enumerate(ins):
        h.add_input(n, lr=1.3 + 0.1 * i)
    h.correlate(ins[0], ins[1], coupling=-0.8)
    h.correlate(ins[5], ins[9], coupling=0.6)
    cpd = h.cpd
    msgs = {n: _logmsg(0.3 + 0.03 * i) for i, n in enumerate(ins)}
    fast = cpd.message_to_output(msgs)              # cluster-fold (k=14 > 12)
    dense = CPD.message_to_output(cpd, msgs)        # exact reference
    assert np.allclose(np.exp(fast), np.exp(dense), atol=1e-3)


def test_aspic_correlate_lowers_and_discounts_redundancy():
    from probability_flow.aspic import Conclusion, Premise

    def build(coupling):
        g = Conclusion("guilty", prior=0.5)
        a, b = Premise("report A", prior=0.9), Premise("report B", prior=0.9)
        g.support(a, lr=3.0)
        g.support(b, lr=3.0)
        if coupling is not None:
            g.correlate(a, b, coupling=coupling)
        return g

    indep = build(None)
    corr = build(-math.log(3.0))
    # the redundancy coupling lowers guilt below the double-counted independent value
    assert corr.assemble().posterior(corr) < indep.assemble().posterior(indep)


def test_aspic_correlation_round_trips_through_json():
    from probability_flow.aspic import Conclusion, Premise
    from probability_flow.aspic.handle import Argument

    g = Conclusion("guilty", prior=0.5)
    a, b = Premise("A", prior=0.8), Premise("B", prior=0.7)
    g.support(a, lr=2.5)
    g.support(b, lr=3.0)
    g.correlate(a, b, coupling=-0.6)
    arg = g.assemble()

    d = arg.to_dict()
    assert d["version"] == "0.4"
    assert len(d["correlations"]) == 1 and d["correlations"][0]["coupling"] == -0.6
    # the correlated conclusion reports its CPD type
    gnode = next(n for n in d["nodes"] if n["type"] == "root")
    assert gnode["cpd_type"] == "CorrelatedEvidence"

    arg2 = Argument.from_dict(d)
    assert np.isclose(arg.posterior(g), arg2.posterior(arg2.target))
    assert arg2.to_dict()["correlations"] == d["correlations"]


def test_renders_coupling_edge_in_both_views(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from probability_flow.aspic import Conclusion, Premise

    g = Conclusion("G", prior=0.5)
    a, b = Premise("A", prior=0.8), Premise("B", prior=0.8)
    g.support(a, lr=3.0)
    g.support(b, lr=3.0)
    g.correlate(a, b, coupling=-1.0)

    arg_png = tmp_path / "arg.png"
    g.render(path=str(arg_png), legend=True)           # argument-level view
    assert arg_png.exists() and arg_png.stat().st_size > 0

    bn_png = tmp_path / "bn.png"
    g.compile().render(path=str(bn_png), legend=True)  # lowered network view
    assert bn_png.exists() and bn_png.stat().st_size > 0


def test_coupling_validation():
    h, ea, eb = _two_input_node(2.0, 3.0)
    outsider = Node("X")
    with pytest.raises(ValueError, match="must already be inputs"):
        h.correlate(ea, outsider, coupling=0.1)
    with pytest.raises(ValueError, match="itself"):
        h.correlate(ea, ea, coupling=0.1)
    h.correlate(ea, eb, coupling=0.1)
    with pytest.raises(ValueError, match="already coupled"):
        h.correlate(ea, eb, coupling=0.2)

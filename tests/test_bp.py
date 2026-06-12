"""M2 tests: loopy BP. Polytrees must match the ExactSolver to numerical
precision; loops are approximate and validated as such."""
import numpy as np
import pytest

from probability_flow import (
    ExactSolver,
    IndependentEvidenceCPD,
    LoopySolver,
    Node,
    TabularCPD,
)
from probability_flow.core._logmath import normalize
from probability_flow.core.cpd.base import CPD

# --- polytree builders (BP is exact on these) ------------------------------

def _chain():
    A = Node("A", prior=0.5)
    B = Node("B")
    B.set_cpd(TabularCPD(B, [A], table=[[0.8, 0.2], [0.1, 0.9]]))
    return B, [None, {B: 1}]


def _collider():
    A, B, C = Node("A"), Node("B"), Node("C")
    C.set_cpd(TabularCPD(C, [A, B], table=[
        [[0.9, 0.1], [0.1, 0.9]],
        [[0.1, 0.9], [0.1, 0.9]],
    ]))
    return C, [None, {C: 1}, {C: 1, B: 1}]


def _indep_target():
    A, B, T = Node("A"), Node("B"), Node("T")
    T.add_input([A, B], lr=9.0)
    return T, [None, {A: 1}]


def _noisy_or():
    rain = Node("It rained", prior=0.3)
    spr = Node("Sprinkler ran", prior=0.1)
    wet = Node("Wet ground").noisy_or(leak=0.05)
    wet.add_input(rain, activation=0.9)
    wet.add_input(spr, activation=0.9)
    return wet, [None, {wet: 1}, {wet: 1, spr: 1}]


def _deep_tree():
    # target <- c1, c2 ; c1 <- g1 ; c2 <- g2  (a polytree, depth 3)
    g1, g2 = Node("g1", prior=0.7), Node("g2", prior=0.2)
    target = Node("target")
    c1 = target.add_input(Node("c1"), lr=3)
    c2 = target.add_input(Node("c2"), lr=0.5)
    c1.add_input(g1, lr=4)
    c2.add_input(g2, lr=2)
    return target, [None, {target: 1}, {g1: 0}]


@pytest.mark.parametrize(
    "builder", [_chain, _collider, _indep_target, _noisy_or, _deep_tree]
)
def test_bp_matches_exact_on_polytrees(builder):
    target, evidences = builder()
    bn = target.compile()
    exact, bp = ExactSolver(bn), LoopySolver(bn)
    for ev in evidences:
        for node in bn.nodes:
            e = exact.marginal(node, ev)
            b = bp.marginal(node, ev)
            assert np.allclose(e, b, atol=1e-9), (builder.__name__, node, ev, e, b)
        assert bp.last_converged


def test_bp_explaining_away_numbers():
    # the same collider numbers M1 pins, but reached by message passing.
    C, _ = _collider()
    A = C.cpd.inputs[0]
    bp = LoopySolver(C.compile())
    assert np.isclose(bp.prob(A, 1, evidence={C: 1}), 0.6428571, atol=1e-6)
    assert np.isclose(bp.prob(A, 1, evidence={C: 1, C.cpd.inputs[1]: 1}), 0.5, atol=1e-9)


def test_bp_premise_is_its_prior():
    x = Node("X", prior=0.7)
    assert np.allclose(LoopySolver(x.compile()).marginal(x), [0.3, 0.7])


def test_bp_loopy_diamond_is_approximate():
    # A -> B, A -> C (deterministic copies); D <- B, C. The loop A-B-D-C makes
    # BP over-count A's evidence: it converges, but past the exact marginal.
    L = 4.0
    A = Node("A", prior=0.5)
    B = Node("B")
    B.set_cpd(TabularCPD(B, [A], table=[[1.0, 0.0], [0.0, 1.0]]))
    C = Node("C")
    C.set_cpd(TabularCPD(C, [A], table=[[1.0, 0.0], [0.0, 1.0]]))
    D = Node("D")
    D.add_input([B, C], lr=L)
    bn = D.compile()

    exact = ExactSolver(bn).prob(D, 1)
    bp_solver = LoopySolver(bn)
    bp = bp_solver.prob(D, 1)

    assert np.isclose(exact, 0.7205882, atol=1e-6)
    assert bp_solver.last_converged
    assert abs(bp - exact) > 1e-3          # genuinely approximate on the loop
    assert bp > exact                      # loopy BP over-counts the shared cause
    assert np.isclose(bp, 0.7602941, atol=1e-6)


def test_bp_damping_reaches_same_fixed_point():
    L = 4.0
    A = Node("A", prior=0.5)
    B = Node("B")
    B.set_cpd(TabularCPD(B, [A], table=[[1.0, 0.0], [0.0, 1.0]]))
    C = Node("C")
    C.set_cpd(TabularCPD(C, [A], table=[[1.0, 0.0], [0.0, 1.0]]))
    D = Node("D")
    D.add_input([B, C], lr=L)
    bn = D.compile()

    plain = LoopySolver(bn).prob(D, 1)
    damped_solver = LoopySolver(bn, damping=0.5)
    damped = damped_solver.prob(D, 1)
    assert damped_solver.last_converged
    assert np.isclose(plain, damped, atol=1e-6)


def test_message_contract_direct():
    # exercise the CPD message methods directly (the engine's only entry point).
    A = Node("A")
    B = Node("B")
    cpd = TabularCPD(B, [A], table=[[0.8, 0.2], [0.1, 0.9]])
    flat = np.log([0.5, 0.5])
    delta1 = np.array([-np.inf, 0.0])

    # factor -> B with A uninformative == marginal over a flat A
    assert np.allclose(np.exp(cpd.message_to_output({A: flat})), [0.45, 0.55])
    # factor -> B with A clamped to 1 == the A=1 row
    assert np.allclose(np.exp(cpd.message_to_output({A: delta1})), [0.1, 0.9])
    # factor -> A given B observed =1 == normalized likelihood P(B=1|A)
    msg = np.exp(cpd.message_to_input(A, {}, delta1))
    assert np.allclose(msg, [0.2 / 1.1, 0.9 / 1.1])


# -- M3: structured O(k) messages match the dense reference -------------------

def _rand_msg(rng):
    return normalize(np.log(rng.random(2) + 1e-3))


def _max_msg_error(cpd, ins, rng, rounds=40):
    """Worst gap between a CPD's overridden messages and the dense base messages
    (which marginalize as_tabular), over random incoming messages, both ways."""
    worst = 0.0
    for _ in range(rounds):
        in_msgs = {i: _rand_msg(rng) for i in ins}
        out_msg = _rand_msg(rng)
        fast = np.exp(cpd.message_to_output(in_msgs))
        dense = np.exp(CPD.message_to_output(cpd, in_msgs))
        worst = max(worst, float(np.max(np.abs(fast - dense))))
        for t in ins[:3]:
            others = {i: in_msgs[i] for i in ins if i is not t}
            f = np.exp(cpd.message_to_input(t, others, out_msg))
            d = np.exp(CPD.message_to_input(cpd, t, others, out_msg))
            worst = max(worst, float(np.max(np.abs(f - d))))
    return worst


@pytest.mark.parametrize("gate", ["noisy_or", "noisy_and"])
@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_gate_messages_are_exact(gate, k):
    # the gate tables factorize over inputs, so O(k) messages are exact.
    rng = np.random.default_rng(hash((gate, k)) % 2**32)
    ins = [Node(f"i{j}") for j in range(k)]
    node = Node("Y")
    getattr(node, gate)(leak=float(rng.random() * 0.3))
    for i in ins:
        node.add_input(i, activation=float(rng.random() * 0.9 + 0.05))
    assert _max_msg_error(node.cpd, ins, rng) < 1e-12


def test_independent_evidence_bucketed_matches_dense():
    # fan-in above the exact threshold exercises the bucketed approximation,
    # including a dominant weight (where a Gaussian message would be worst).
    k = IndependentEvidenceCPD.MSG_EXACT_MAX + 2
    rng = np.random.default_rng(7)
    for lrs in ([rng.uniform(0.3, 3.0) for _ in range(k)], [8.0] + [1.02] * (k - 1)):
        ins = [Node(f"i{j}") for j in range(k)]
        node = Node("T", prior=0.4)
        for i, lr in zip(ins, lrs):
            node.add_input(i, lr=lr)
        assert _max_msg_error(node.cpd, ins, rng) < 1e-3


def test_independent_evidence_small_fanin_is_exact():
    # at or below the threshold the message is the exact dense one.
    ins = [Node("a"), Node("b")]
    node = Node("T", prior=0.3)
    node.add_input(ins[0], lr=9.0)
    node.add_input(ins[1], lr=0.25)
    rng = np.random.default_rng(3)
    assert _max_msg_error(node.cpd, ins, rng) < 1e-12


def test_independent_evidence_approx_compounds_bounded(monkeypatch):
    # The bucket error is the DEFAULT CPD's, so it must not blow up as it
    # propagates through layers of a graph. The honest way to test that on a graph
    # the exact solver can still handle is to shrink the knobs: force the
    # approximate path (MSG_EXACT_MAX) and an actual rebin (MSG_BUCKETS) at every
    # internal node, then stack two layers and compare the whole tree to exact.
    monkeypatch.setattr(IndependentEvidenceCPD, "MSG_EXACT_MAX", 1)
    monkeypatch.setattr(IndependentEvidenceCPD, "MSG_BUCKETS", 4)

    rng = np.random.default_rng(11)
    target = Node("T", prior=0.45)
    for j in range(3):                                   # target <- 3 mids <- 3 leaves
        mid = Node(f"M{j}", prior=float(rng.uniform(0.3, 0.7)))
        for ell in range(3):
            mid.add_input(Node(f"g{j}{ell}", prior=float(rng.uniform(0.2, 0.8))),
                          lr=float(rng.uniform(0.3, 3.0)))
        target.add_input(mid, lr=float(rng.uniform(0.3, 3.0)))
    bn = target.compile()                                # a polytree: loop-free

    exact, bp = ExactSolver(bn), LoopySolver(bn)
    worst = max(float(np.max(np.abs(exact.marginal(n) - bp.marginal(n))))
                for n in bn.nodes)
    assert bp.last_converged
    # even at 4 buckets over two layers the compounded error is ~1.6e-3, far below
    # any single layer's worst case: the approximation does not amplify with depth.
    assert worst < 5e-3, worst


# --- zero-probability evidence ----------------------------------------------

def test_zero_probability_evidence_raises():
    # C = A AND B with no leak: observing A=0 together with C=1 has probability
    # zero. Both solvers must raise, not return NaN beliefs.
    A = Node("A", prior=0.5)
    B = Node("B", prior=0.5)
    C = Node("C").noisy_and(leak=0.0)
    C.add_input([A, B], activation=1.0)
    bn = C.compile()
    with pytest.raises(ValueError, match="zero probability"):
        ExactSolver(bn).marginal(C, evidence={A: 0, C: 1})
    with pytest.raises(ValueError, match="zero probability"):
        LoopySolver(bn).marginal(C, evidence={A: 0, C: 1})

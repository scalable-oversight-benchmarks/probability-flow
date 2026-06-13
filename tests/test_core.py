"""Tests for the core library, seeded on the numbers from
docs/homework_bn_fundamentals.md."""
import numpy as np
import pytest

from probability_flow.core import ExactSolver, Node, TabularCPD


def solver_for(target: Node) -> ExactSolver:
    return ExactSolver(target.compile())


def test_premise_prior():
    x = Node("X", prior=0.7)
    assert np.allclose(solver_for(x).marginal(x), [0.3, 0.7])


def test_chain_forward_and_backward():
    # A -> B, P(B=1|A=0)=0.2, P(B=1|A=1)=0.9, prior A = 0.5.  (homework Part 1)
    A = Node("A", prior=0.5)
    B = Node("B")
    B.set_cpd(TabularCPD(B, [A], table=[[0.8, 0.2], [0.1, 0.9]]))
    orc = solver_for(B)
    assert np.isclose(orc.prob(B, 1), 0.55)
    assert np.isclose(orc.prob(A, 1, evidence={B: 1}), 0.8181818, atol=1e-6)


def test_collider_explaining_away():
    # A -> C <- B, C is a noisy OR: P(C=1)=0.9 if A or B else 0.1.  (Part 2)
    A, B, C = Node("A"), Node("B"), Node("C")
    table = [
        [[0.9, 0.1], [0.1, 0.9]],   # A=0: (B=0 -> 0.1), (B=1 -> 0.9)
        [[0.1, 0.9], [0.1, 0.9]],   # A=1: always 0.9
    ]
    C.set_cpd(TabularCPD(C, [A, B], table=table))
    orc = solver_for(C)
    assert np.isclose(orc.prob(A, 1, evidence={C: 1}), 0.6428571, atol=1e-6)
    # learning B explains C away -> A back to its prior
    assert np.isclose(orc.prob(A, 1, evidence={C: 1, B: 1}), 0.5, atol=1e-9)


def test_independent_evidence_target():
    # T <- A, B with LR 9 each, even priors.  (Part 3: P(T=1) = 0.821951)
    A, B, T = Node("A"), Node("B"), Node("T")
    T.add_input([A, B], lr=9.0)
    assert np.isclose(solver_for(T).prob(T, 1), 0.8219512, atol=1e-6)


def test_independent_evidence_neutral_lr():
    # lr = 1 contributes nothing; target stays at its prior.
    A, T = Node("A"), Node("T", prior=0.3)
    T.add_input(A, lr=1.0)
    assert np.isclose(solver_for(T).prob(T, 1), 0.3)


def test_shared_input_dag():
    # one node feeding two conclusions (object identity -> shared, not duplicated)
    shared = Node("shared", prior=0.5)
    target = Node("target")
    c1 = target.add_input(Node("c1"), lr=2)
    c2 = target.add_input(Node("c2"), lr=2)
    c1.add_input(shared, lr=3)
    c2.add_input(shared, lr=3)
    bn = target.compile()
    assert shared in bn.nodes
    assert len(bn.nodes) == 4  # shared counted once


def test_add_input_returns_node_and_list():
    root = Node("root")
    child = root.add_input(Node("child"), lr=4)
    assert child.name == "child" and root.inputs == (child,)
    pair = root.add_input([Node("a"), Node("b")], lr=[2, 3])
    assert [n.name for n in pair] == ["a", "b"]


def test_cycle_detected():
    A, B = Node("A"), Node("B")
    A.add_input(B)
    B.add_input(A)
    with pytest.raises(ValueError, match="cycle"):
        A.compile()


def test_set_cpd_warns_when_discarding_terms():
    B = Node("B")
    B.add_input(Node("A"), lr=5)
    with pytest.warns(UserWarning, match="discards"):
        B.set_cpd(TabularCPD(B, [Node("A2")], table=[[0.5, 0.5], [0.5, 0.5]]))


def test_noisy_or_wet_sidewalk():
    # rain & sprinkler are CAUSES of wet (cause -> effect); observe wet, infer.
    rain = Node("It rained", prior=0.3)
    sprinkler = Node("Sprinkler ran", prior=0.1)
    wet = Node("Wet ground").noisy_or(leak=0.05)
    wet.add_input(rain, activation=0.9)
    wet.add_input(sprinkler, activation=0.9)
    slv = solver_for(wet)

    assert np.isclose(slv.prob(rain, 1), 0.3)  # prior
    p_wet = slv.prob(rain, 1, evidence={wet: 1})
    p_wet_spr = slv.prob(rain, 1, evidence={wet: 1, sprinkler: 1})
    assert np.isclose(p_wet, 0.74289, atol=1e-4)       # wet raises rain
    assert np.isclose(p_wet_spr, 0.31930, atol=1e-4)   # sprinkler explains it away
    assert p_wet_spr < p_wet


def test_noisy_and_conjunction():
    A, B = Node("A"), Node("B")
    pure = Node("A and B").noisy_and(leak=0.0)
    pure.add_input([A, B], activation=1.0)
    slv = solver_for(pure)
    assert np.isclose(slv.prob(pure, 1), 0.25)                      # P(A=1,B=1)
    assert np.isclose(slv.prob(pure, 1, evidence={A: 1, B: 1}), 1.0)
    assert np.isclose(slv.prob(pure, 1, evidence={A: 0, B: 1}), 0.0)  # any absent -> off

    # noisy: each present condition succeeds w.p. 0.8 -> all-present fires at 0.64
    C, D = Node("C"), Node("D")
    soft = Node("C and D").noisy_and(leak=0.0)
    soft.add_input([C, D], activation=0.8)
    assert np.isclose(solver_for(soft).prob(soft, 1), 0.25 * 0.64)


def test_diamond_double_counting_is_exact():
    # A -> B, A -> C (B, C exact copies of A); D <- B, C with lr each.
    # The additive CPD over the two correlated copies amplifies A's signal,
    # but the EXACT solver computes the model faithfully (matches by hand).
    L = 4.0
    A = Node("A", prior=0.5)
    B = Node("B")
    B.set_cpd(TabularCPD(B, [A], table=[[1.0, 0.0], [0.0, 1.0]]))  # B == A
    C = Node("C")
    C.set_cpd(TabularCPD(C, [A], table=[[1.0, 0.0], [0.0, 1.0]]))  # C == A
    D = Node("D")
    D.add_input([B, C], lr=L)
    diamond = solver_for(D).prob(D, 1)

    A2 = Node("A2", prior=0.5)
    D2 = Node("D2")
    D2.add_input(A2, lr=L)
    single = solver_for(D2).prob(D2, 1)

    # hand: A=1 -> B=C=1 -> 2*log(L); A=0 -> 0.  0.5*sigmoid(0)+0.5*sigmoid(2 ln4)
    assert np.isclose(diamond, 0.7205882, atol=1e-6)
    assert np.isclose(single, 0.65)
    assert diamond > single  # the diamond double-counts A (a modeling property)


# --- partial (pending) networks: authored topology, weights not yet assigned ----

def test_partial_network_compiles_but_refuses_to_solve():
    from probability_flow.core import BayesianNetwork, PendingWeightError

    guilty = Node("Guilty", prior=0.5)
    motive = Node("Motive", prior=0.3)
    alibi = Node("Alibi", prior=0.6)
    guilty.add_input(motive, lr=4.0)
    guilty.add_input(alibi)                      # lr deliberately left unassigned

    # the IndependentEvidenceCPD reports the gap as a typed (catchable) error...
    with pytest.raises(PendingWeightError):
        guilty.cpd.as_tabular()

    # ...but the network still compiles, keeping the topology for inspection.
    bn = BayesianNetwork.from_nodes([guilty])
    assert not bn.is_complete
    assert bn.pending_nodes() == (guilty,)
    assert bn.compiled_cpd(guilty).log_table is None
    assert bn.compiled_cpd(motive).log_table is not None   # the assigned node is fine

    # solving is refused with an actionable message naming the offending node.
    with pytest.raises(ValueError, match="unassigned edge weights"):
        ExactSolver(bn)


def test_assigning_the_last_weight_completes_the_network():
    from probability_flow.core import BayesianNetwork

    guilty = Node("Guilty", prior=0.5)
    alibi = Node("Alibi", prior=0.6)
    guilty.add_input(alibi)                       # pending
    assert not BayesianNetwork.from_nodes([guilty]).is_complete

    guilty2 = Node("Guilty", prior=0.5)
    alibi2 = Node("Alibi", prior=0.6)
    guilty2.add_input(alibi2, lr=2.0)             # now assigned
    bn = BayesianNetwork.from_nodes([guilty2])
    assert bn.is_complete
    # P = E_alibi[sigmoid(logit(0.5) + alibi*log 2)] = 0.4*0.5 + 0.6*(2/3) = 0.6
    assert np.isclose(ExactSolver(bn).prob(guilty2, 1), 0.6)

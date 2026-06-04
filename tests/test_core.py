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

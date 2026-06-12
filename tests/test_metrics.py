"""Tests for the metrics seam (M5, first cut).

Structural metrics and loopiness are checked against hand-built graphs; the
d-separation grouping is also cross-checked against the exact solver (d-separated
inputs are numerically independent), matching the house style of validating every
claim against a brute-force reference.
"""
import numpy as np
import pytest

from probability_flow import ExactSolver, Node, metrics
from probability_flow.aspic import Conclusion, Premise

# --- fixtures: a chain and a diamond --------------------------------------

def _chain():
    """premise -> mid -> target, depth 2, all independent."""
    target = Node("target")
    mid = target.add_input(Node("mid"), lr=4)
    premise = mid.add_input(Node("premise"), lr=4)
    return target, mid, premise


def _diamond():
    """A shared premise feeds two mids that both feed the target: one undirected
    loop (target-a-shared-b-target)."""
    target = Node("target")
    a = target.add_input(Node("a"), lr=3)
    b = target.add_input(Node("b"), lr=3)
    shared = Node("shared")
    a.add_input(shared, lr=3)
    b.add_input(shared, lr=3)
    return target, a, b, shared


# --- structure -------------------------------------------------------------

def test_max_depth_and_upstream_size_on_a_chain():
    target, mid, premise = _chain()
    bn = target.compile()
    assert metrics.max_depth(bn, target) == 2
    assert metrics.max_depth(bn, mid) == 1
    assert metrics.max_depth(bn, premise) == 0
    assert metrics.upstream_size(bn, target) == 2      # mid + premise
    assert metrics.upstream_nodes(bn, target) == frozenset({mid, premise})


def test_diamond_depth_and_size():
    target, a, b, shared = _diamond()
    bn = target.compile()
    assert metrics.max_depth(bn, target) == 2          # target <- a <- shared
    assert metrics.upstream_size(bn, target) == 3      # a, b, shared (deduped)


def test_max_depth_whole_network_is_the_deepest_node():
    target, *_ = _chain()
    bn = target.compile()
    assert metrics.max_depth(bn) == 2                   # no node -> network max


# --- loopiness -------------------------------------------------------------

def test_chain_is_a_polytree():
    target, *_ = _chain()
    bn = target.compile()
    assert metrics.circuit_rank(bn) == 0
    assert metrics.is_polytree(bn) is True
    assert metrics.distance_from_tree(bn) == 0


def test_diamond_has_one_loop():
    target, *_ = _diamond()
    bn = target.compile()
    assert metrics.circuit_rank(bn) == 1               # 4 edges - 4 nodes + 1 comp
    assert metrics.is_polytree(bn) is False


def test_non_disjoint_undercut_is_loopy():
    # the attacked branch and its undercutter share a premise -> a real loop in the
    # compiled skeleton (this is the case aspic warns about as non-disjoint).
    shared = Premise("shared", 0.5)
    s = Conclusion("S", 0.5)
    s.support(shared, lr=2)
    ucon = Conclusion("Ucon", 0.3)
    ucon.support(shared, lr=2)
    t = Conclusion("T", 0.5)
    t.support(s, lr=4)
    t.undercut(s, by=ucon)
    with pytest.warns(Warning):
        bn = t.compile()
    assert metrics.circuit_rank(bn) >= 1
    assert metrics.is_polytree(bn) is False


# --- d-separation ----------------------------------------------------------

def test_independent_inputs_are_separate_groups():
    target = Node("target")
    target.add_input(Node("e1"), lr=4)
    target.add_input(Node("e2"), lr=4)
    bn = target.compile()
    groups = metrics.d_separated_groups(bn, target)
    assert len(groups) == 2
    assert sorted(len(g.parents) for g in groups) == [1, 1]
    assert sorted(len(g.nodes) for g in groups) == [1, 1]


def test_shared_ancestor_merges_into_one_group():
    target, a, b, shared = _diamond()
    bn = target.compile()
    groups = metrics.d_separated_groups(bn, target)
    assert len(groups) == 1                            # a and b share `shared`
    (g,) = groups
    assert g.parents == frozenset({a, b})
    assert g.nodes == frozenset({a, b, shared})        # shared counted once


def test_d_separation_implies_numerical_independence():
    # two independent evidence branches into the target: observing one must not
    # move the other's posterior (the exact solver is the reference).
    target = Node("target")
    e1 = target.add_input(Node("e1"), lr=5)
    e2 = target.add_input(Node("e2"), lr=5)
    bn = target.compile()
    groups = metrics.d_separated_groups(bn, target)
    assert len(groups) == 2                            # d-separated
    slv = ExactSolver(bn)
    base = slv.prob(e1, 1)
    assert np.isclose(slv.prob(e1, 1, evidence={e2: 1}), base)
    assert np.isclose(slv.prob(e1, 1, evidence={e2: 0}), base)


def test_shared_ancestor_implies_numerical_dependence():
    # the diamond's two inputs share `shared`, so they are NOT independent.
    target, a, b, shared = _diamond()
    bn = target.compile()
    slv = ExactSolver(bn)
    base = slv.prob(a, 1)
    assert not np.isclose(slv.prob(a, 1, evidence={b: 1}), base)


# --- auto-compile and the BN delegators ------------------------------------

def test_functions_accept_a_target_node_or_a_bn():
    target, *_ = _diamond()
    bn = target.compile()
    # passing the Conclusion/Node compiles internally; passing the bn reuses it.
    assert metrics.circuit_rank(target) == metrics.circuit_rank(bn)
    assert metrics.max_depth(target) == metrics.max_depth(bn, target)
    assert metrics.upstream_size(target) == metrics.upstream_size(bn, target)


def test_bn_delegator_methods_match_the_functions():
    target, *_ = _chain()
    bn = target.compile()
    assert bn.max_depth(target) == metrics.max_depth(bn, target)
    assert bn.max_depth() == metrics.max_depth(bn)
    assert bn.upstream_size(target) == metrics.upstream_size(bn, target)


def test_posterior_wrapper_matches_solver():
    p = Premise("p", 0.7)
    assert np.isclose(metrics.posterior(p), 0.7)


# --- aspic handle integration ----------------------------------------------

def test_argument_input_groups_sizes_uses_d_sep():
    target = Conclusion("T", prior=0.5)
    target.support(Premise("e1", 0.5), lr=4)
    target.support(Premise("e2", 0.5), lr=4)
    arg = target.assemble()
    assert arg.input_groups_sizes(target) == [1, 1]    # two independent branches


def test_argument_input_groups_sizes_is_none_for_a_premise():
    arg = Premise("p", 0.6).assemble()
    assert arg.input_groups_sizes(arg.target) is None


def test_input_groups_sizes_hides_lowered_helpers():
    # an undercut branch's BN cone includes the splice node, but the argument-level
    # field counts only real claims (decision 8): {lab, fault}, not the splice.
    bio = Conclusion("Biomarker", prior=0.5)
    lab = bio.support(Premise("Lab reading", 0.5), lr=18)
    bio.undercut(lab, by=Premise("Equipment fault", 0.1))
    assert bio.assemble().input_groups_sizes(bio) == [2]


def test_input_groups_sizes_drops_prior_only_divorced_backbone():
    # a strict-only conclusion divorces into {strict source, prior-only D}; the D
    # branch carries no real evidence, so it drops out -> one branch of size 1.
    g = Premise("g", 0.5)
    liable = Conclusion("Liable", prior=0.3)
    liable.strict(g)
    assert liable.assemble().input_groups_sizes(liable) == [1]

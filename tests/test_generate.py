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
from probability_flow.aspic.argument import Axiom, Conclusion, _Claim
from probability_flow.aspic.compile import _reachable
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
                    undercut_prob=0.0, undermine_prob=0.0,   # isolate leaf/mid priors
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
                    max_fanin=3, fanin_prob=1.0, undercut_prob=0.0, undermine_prob=0.0)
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


def test_sub_argument_attackers():
    # with attacker_depth_range above 1, an undercutter is itself a conclusion.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(20):
            arg = _make(s, n_support=2, n_attack=1, max_depth=2,
                        undercut_prob=1.0, attacker_depth_range=(2, 2))
            undercutters = {by for c in _claims(arg) for _, by in c._undercuts}
            if any(isinstance(u, Conclusion) for u in undercutters):
                assert circuit_rank(arg.bn) == 0      # disjoint sub-arg, still polytree
                return
    raise AssertionError("no sub-argument undercutter generated")


def test_variety_preserves_dsep_dial_and_polytree():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(20):
            arg = _make(s, n_support=2, n_attack=2, max_depth=4, max_fanin=3,
                        fanin_prob=0.6, internal_attack_prob=0.3,
                        attacker_depth_range=(1, 2))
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
            n_support=2, n_attack=1, max_depth=2, undercut_prob=0.0,
            undermine_prob=0.0, n_claims_range=(20, 28)))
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
                        share_prob=0.9, undercut_prob=0.1, undermine_prob=0.1)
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

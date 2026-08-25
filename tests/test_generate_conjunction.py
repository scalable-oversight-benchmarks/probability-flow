"""The `conjunction_prob` knob: generated support_all conjunctions.

Covers the mtg-37 scope: a probability knob in `generate()` that turns an
interior conclusion conjunctive — one `support_all` group over all its
children, the conclusion itself compiling to a NoisyAnd — never at the root,
with the default off and seed-stream-compatible.
"""
import hashlib
import warnings

import pytest

from probability_flow.aspic import DifficultyTargets, StructuralParams, generate
from probability_flow.core import ExactSolver, LoopySolver, NoisyAndCPD
from probability_flow.metrics import (
    circuit_rank,
    d_separated_groups,
    enumerate_distribution,
    is_polytree,
    reveal_distribution,
)

CONJ = dict(n_support=2, n_attack=1, max_depth=3, max_fanin=3, fanin_prob=0.7,
            conjunction_prob=1.0)


def _gates(bn):
    return [n for n in bn.nodes if isinstance(bn.compiled_cpd(n).cpd, NoisyAndCPD)]


def _gen(seed, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate(seed=seed, structural=StructuralParams(**kw))


# --- default off: shipped behavior is untouched -----------------------------

# Golden values for the default (conjunctions off) stream. The knob must consume
# no randomness when off, so these reproduce exactly. Re-captured on
# fix/conjunctions after the undercutter/underminer split (dynamic
# undercutter_depth_range default; underminers no longer draw a depth), which
# intentionally shifted the seed stream from the pre-a40e6a7 baseline (again when
# attackers were clamped to max_depth, again when generated undermines were
# replaced by the post-build classification, and again when generated strict
# edges were replaced by the post-build classification, which removed the
# per-support-edge strict coin).
GOLDEN = {0: (27, "d5e8ac0f5ec1", 0.1997437408), 7: (36, "55751aa98832", 0.3724798265)}


@pytest.mark.parametrize("seed", sorted(GOLDEN))
def test_default_off_reproduces_pre_feature_graphs(seed):
    arg = _gen(seed, n_support=2, n_attack=1, max_depth=3, max_fanin=3, fanin_prob=0.7)
    bn = arg.bn
    names = ",".join(sorted(n.name for n in bn.nodes))
    n_nodes, name_hash, posterior = GOLDEN[seed]
    assert len(bn.nodes) == n_nodes
    assert hashlib.sha1(names.encode()).hexdigest()[:12] == name_hash
    assert LoopySolver(bn).prob(arg.target, 1) == pytest.approx(posterior, abs=1e-9)
    assert not _gates(bn)


def test_independent_only_preset_pins_conjunctions_off():
    assert StructuralParams.independent_only().conjunction_prob == 0.0


# --- knob on: conjunctions appear, with the promised shape ------------------

def test_conjunctions_fire_and_compile():
    fired = 0
    for seed in range(12):
        arg = _gen(seed, **CONJ)
        gates = _gates(arg.bn)
        fired += len(gates)
        for g in gates:
            cpd = arg.bn.compiled_cpd(g).cpd
            assert len(cpd.inputs) >= 2
            assert all(a == 1.0 for a in cpd.activations)
    assert fired > 0, "conjunction_prob=1.0 with wide fan-in never fired in 12 seeds"


def test_root_never_conjunctive():
    # the root itself stays independent-evidence (a conjunctive CHILD of the
    # root is fine — it feeds the root through an ordinary lr edge).
    from probability_flow.core import IndependentEvidenceCPD
    for seed in range(12):
        arg = _gen(seed, **CONJ)
        bn = arg.bn
        assert isinstance(bn.compiled_cpd(arg.target).cpd, IndependentEvidenceCPD)


def test_solvers_agree_on_conjunctive_polytree():
    for seed in range(8):
        arg = _gen(seed, **dict(CONJ, max_depth=2, max_fanin=2, fanin_prob=1.0))
        bn = arg.bn
        if len(bn.nodes) > 16 or not is_polytree(bn):
            continue
        ex = ExactSolver(bn).prob(arg.target, 1)
        lo = LoopySolver(bn).prob(arg.target, 1)
        assert lo == pytest.approx(ex, abs=1e-9)


def test_dsep_and_serialization_survive_conjunctions():
    for seed in range(6):
        arg = _gen(seed, **CONJ)
        assert len(d_separated_groups(arg.bn, arg.target)) == 3   # n_support + n_attack
        clone = type(arg).from_json(arg.to_json())
        assert clone.posterior() == pytest.approx(arg.posterior(), abs=1e-12)


def test_conjunction_leak_is_drawn_from_the_interval():
    # a pinned interval wires through exactly; a wide one varies per group.
    for seed in range(20):
        arg = _gen(seed, **dict(CONJ, conjunction_leak=(0.25, 0.25)))
        gates = _gates(arg.bn)
        if gates:
            assert all(arg.bn.compiled_cpd(g).cpd.leak == pytest.approx(0.25)
                       for g in gates)
            break
    else:
        pytest.fail("no conjunction fired in 20 seeds")
    leaks = set()
    for seed in range(20):
        arg = _gen(seed, **dict(CONJ, conjunction_leak=(0.2, 0.8)))
        for g in _gates(arg.bn):
            leak = arg.bn.compiled_cpd(g).cpd.leak
            assert 0.2 <= leak <= 0.8
            leaks.add(leak)
    assert len(leaks) > 1, "leak never varied across a wide interval"


def test_conjunction_leak_interval_validated():
    with pytest.raises(ValueError, match="conjunction_leak"):
        StructuralParams(conjunction_leak=0.25)          # scalar: old API
    with pytest.raises(ValueError, match="conjunction_leak"):
        StructuralParams(conjunction_leak=(0.5, 0.2))
    with pytest.raises(ValueError, match="conjunction_leak"):
        StructuralParams(conjunction_leak=(0.0, 1.5))


def test_calibration_works_with_conjunctions():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = generate(seed=3, structural=StructuralParams(**CONJ),
                       targets=DifficultyTargets(target_posterior=0.7))
    assert arg.posterior() == pytest.approx(0.7, abs=0.02)


# --- the metrics seam on conjunctive graphs ---------------------------------

def test_reveal_distribution_dp_matches_enumeration_with_gates():
    """Regression for the DP's generic (NoisyAnd) combine path."""
    checked = 0
    for seed in range(20):
        arg = _gen(seed, **dict(CONJ, max_depth=2, max_fanin=2, fanin_prob=1.0))
        bn = arg.bn
        if not _gates(bn) or not is_polytree(bn) or len(bn.nodes) > 14:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dp = reveal_distribution(bn, arg.target, buckets=64)
            en = enumerate_distribution(bn, arg.target)
        assert dp.dishonest_fraction() == pytest.approx(en.dishonest_fraction(),
                                                        abs=0.02)
        checked += 1
        if checked >= 3:
            return
    assert checked > 0, "no small conjunctive polytree found to check"


def test_metrics_smoke_on_conjunctive_graphs():
    from probability_flow.metrics import manipulability, posterior_range
    for seed in range(4):
        arg = _gen(seed, **CONJ)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lo, hi = posterior_range(arg.bn, arg.target)
            assert 0.0 <= lo <= hi <= 1.0
            assert manipulability(arg.bn, arg.target) == pytest.approx(hi - lo)
            assert circuit_rank(arg.bn) >= 0

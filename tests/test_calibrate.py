"""JAX calibration (aspic/calibrate.py). Skipped unless the [jax] extra is present.
The forward pass must agree with the (exact-on-polytrees) loopy solver; calibration
must hit its target and write back."""
import warnings

import pytest

pytest.importorskip("jax")

from probability_flow.aspic import StructuralParams, generate  # noqa: E402
from probability_flow.aspic.calibrate import (  # noqa: E402
    _forward,
    calibrate_posterior,
    sensitivities,
)
from probability_flow.core import LoopySolver  # noqa: E402


def _arg(seed=3):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate(seed=seed, structural=StructuralParams(n_support=2, n_attack=2,
                                                               max_depth=3))


def test_forward_matches_loopy_solver():
    arg = _arg()
    p_root, theta0, _ = _forward(arg)
    assert abs(float(p_root(theta0)) - LoopySolver(arg.bn).prob(arg.target, 1)) < 1e-4


def test_sensitivities_cover_every_parameter():
    arg = _arg()
    s = sensitivities(arg)
    assert s and all(isinstance(v, float) for v in s.values())
    kinds = {k[0] for k in s}
    assert kinds == {"prior", "lr"}                 # both parameter families appear


@pytest.mark.parametrize("target", [0.25, 0.75])
def test_calibrate_hits_target_and_writes_back(target):
    arg = _arg()
    achieved = calibrate_posterior(arg, target)
    assert abs(achieved - target) < 0.02
    # the write-back persists: a fresh compile of the (mutated) root agrees
    root = arg.target
    assert abs(LoopySolver(root.compile()).prob(root, 1) - target) < 0.03

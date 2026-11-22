"""The weight ceiling at the BUILDER's spec, which is where it was found.

`core` pinned the ceiling against a bare GraphSpec (tests/test_weight_ceiling.py)
and deliberately left this half to the builder, because the 18.3-bit breach the
generator docstring quotes comes from the v2.4/v2.5 builder spec and not from a
bare one. A bare spec does not push hard enough to breach at most bands, which
is exactly what made the cap look inert the first time it was measured.
"""
import json
import math
import pathlib
import sys

import pytest

HARVEST = pathlib.Path(__file__).resolve().parents[1] / "harvest"
sys.path.insert(0, str(HARVEST))
sys.path.insert(0, "/Users/alexroman/projects/debate_research/debate-pipeline")

from probability_flow import to_json  # noqa: E402
from probability_flow.generation import (  # noqa: E402
    GenerationError,
    GraphSpec,
    generate,
)

CAP = math.log2(50)
SEEDS = range(40000, 40120)


def _worst_weight(graph):
    """Largest |weight| in BITS across all three kinds the rule names."""
    doc = json.loads(to_json(graph))
    worst = 0.0
    for entry in doc["cpds"]:
        cpd = entry.get("cpd") or {}
        if cpd.get("type") == "independent_evidence":
            for w in (cpd.get("weights") or {}).values():
                worst = max(worst, abs(w))
            for gate in (cpd.get("gates") or []):
                if isinstance(gate, dict) and gate.get("weight_when_gated") is not None:
                    worst = max(worst, abs(gate["weight_when_gated"]))
        elif cpd.get("type") == "table" and entry["variable"].endswith("-ve"):
            rows = cpd["rows"]
            worst = max(worst, abs(math.log2(rows[1][1] / rows[0][1])))
    return worst


@pytest.fixture(scope="module")
def spec_base():
    try:
        import build_diversity_set as B
    except Exception as exc:                       # pragma: no cover
        pytest.skip(f"builder not importable: {exc}")
    return {**B.BASE, **B.UNTARGETED["spec"],
            "target_start": (0.10, 0.14), "target_A": (0.10, 0.1875)}


def _run(spec_base, cap):
    out = []
    for seed in SEEDS:
        try:
            out.append(generate(GraphSpec(**{**spec_base, "max_weight_bits": cap}),
                                seed=seed))
        except GenerationError:
            continue
    return out


def test_the_builder_spec_breaches_without_a_ceiling(spec_base):
    """Otherwise this file would pass on a generator that cannot breach."""
    worst = [_worst_weight(g) for g in _run(spec_base, None)]
    assert worst, "no graphs built; the fixture spec is wrong"
    assert max(worst) > CAP, (
        f"nothing exceeded {CAP:.3f} bits at the builder's own spec, so the "
        "ceiling test below cannot fail and is worthless"
    )


def test_the_ceiling_binds_exactly_at_the_builder_spec(spec_base):
    worst = [_worst_weight(g) for g in _run(spec_base, CAP)]
    assert worst, "no graphs built under the ceiling"
    assert max(worst) <= CAP + 1e-9, (
        f"a weight reached {max(worst):.4f} bits against a ceiling of {CAP:.4f}"
    )


def test_the_ceiling_does_not_cost_yield_at_this_band(spec_base):
    """A ceiling that silently halved the build would be a different defect."""
    assert len(_run(spec_base, CAP)) >= len(_run(spec_base, None)) - 2

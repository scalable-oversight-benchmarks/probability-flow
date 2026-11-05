"""`harvest/shapes.py` reads structural facts off a generated graph.

Each test proves a detector can REPORT ITS CATEGORY, built on a spec chosen to
contain it. A detector that has only ever returned "absent" is not a detector,
and this module exists to describe benchmark items to someone else -- a silent
blind spot there becomes a claim about an item that nobody can check.
"""

import importlib.util
import pathlib

import pytest

from probability_flow import logical
from probability_flow.generation import GenerationError, GraphSpec, StructureSpec, generate

SHAPES = pathlib.Path(__file__).resolve().parent.parent / "harvest" / "shapes.py"


def _load():
    spec = importlib.util.spec_from_file_location("_shapes_under_test", SHAPES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sh = _load()

RICH = GraphSpec(structures=(StructureSpec(2, 2, 14),), gate_prob=0.5,
                 conjunction_prob=0.25, disjunction_prob=0.25,
                 definitional_prob=0.3,
                 definition_cpds=(logical.And, logical.AtLeast, logical.AtMost))


def test_the_family_name_is_module_qualified():
    """`logical.And` and `noisy.And` are both `And` unqualified, and they are
    different arguments -- a noisy conjunction leaks and a logical one does not.
    A measurement of mine was ambiguous for precisely this reason."""
    assert sh._family(logical.And(over=[], leak=0.0)).startswith("logical.")


def test_it_reports_a_noisy_family_when_one_is_present():
    facts = sh.facts(generate(RICH, seed=0))
    assert any(k.startswith("noisy.") for k in facts["cpd_families"]), \
        facts["cpd_families"]


def test_it_reports_a_definitional_node_and_its_family():
    facts = sh.facts(generate(RICH, seed=2))
    assert facts["n_definitional"] >= 1
    assert facts["definitional_families"], "a definitional node must name its family"
    assert all(k.startswith("logical.") for k in facts["definitional_families"])


def test_definitional_families_come_from_definition_nodes_not_a_name_filter():
    """It was derived by filtering the global counter for "logical.*", which is
    right only while definitional nodes are the sole logical CPDs -- a property
    of today's generator, not of the format."""
    import inspect

    source = inspect.getsource(sh.facts)
    assert "isinstance(v, pf.Definition)" in source.split("definitional_families")[1][:400]


# -- the four gate effects, because a gate is a multiplexer ------------------


def test_a_true_undercut_is_reported_as_one():
    """Now the DEFAULT, under the spike-and-slab draw: `p_pure` is 1.0, so every
    gate is a pure undercut. Before 1.5.0 this shape was unreachable -- the gated
    weight came from a continuous uniform and P(exactly 0.0) is zero, which is why
    691 generated gates contained none."""
    facts = sh.facts(generate(GraphSpec(structures=(StructureSpec(2, 1, 12),),
                                        gate_prob=0.7), seed=1))
    assert facts["gates_by_effect"].get("undercut", 0) >= 1


def test_the_slab_reports_weakening_and_not_undercuts():
    """The other arm. These two tests used to assert the OPPOSITE of each other's
    current content, because under the retired absolute draw the undercut was the
    unreachable case and weakening was the default. The redesign inverted which is
    which, so the pair is kept to pin both arms rather than only the new default."""
    seen = set()
    for seed in range(25):
        facts = sh.facts(generate(GraphSpec(
            structures=(StructureSpec(2, 1, 14),), gate_prob=0.6,
            p_pure=0.0, slab_fraction_range=(0.0, 1.0)), seed=seed))
        seen |= set(facts["gates_by_effect"])
    assert seen, "no gates drawn at all; this test proves nothing"
    assert "undercut" not in seen, f"a same-sign slab cannot hit zero, got {seen}"
    assert "reverse" not in seen, f"a same-sign slab cannot reverse, got {seen}"
    assert "weaken" in seen, seen


def test_classify_gate_names_each_effect_from_the_two_weights():
    """Unit-level, so each branch is exercised rather than hoped for."""
    class FakeCPD:
        def __init__(self, own):
            self.weights = {id(self): own}

    class FakeGate:
        def __init__(self, cpd, gated):
            self.modulates = cpd
            self.weight_when_gated = gated

    for own, gated, expected in ((2.0, 0.0, "undercut"), (2.0, -1.0, "reverse"),
                                 (-2.0, 1.0, "reverse"), (2.0, 0.5, "weaken"),
                                 (2.0, 5.0, "strengthen"), (-2.0, -5.0, "strengthen")):
        cpd = FakeCPD(own)
        assert sh.classify_gate(cpd, FakeGate(cpd, gated)) == expected, (own, gated)


# -- the other structural facts ---------------------------------------------


def test_it_reports_where_the_hypothesis_sits():
    """Causes INTO H means a debate reasons against the arrow; effects OUT of H
    means along it. Frozen at (2,1)+(1,1) across every graph generated so far."""
    facts = sh.facts(generate(GraphSpec(structures=(StructureSpec(2, 2, 12),)), seed=4))
    assert facts["hypothesis_causes_in"] == 2
    assert facts["hypothesis_effects_out"] == 2


def test_it_reports_attacks_separately_from_supports():
    facts = sh.facts(generate(GraphSpec(structures=(StructureSpec(2, 1, 14),),
                                        p_attack=0.5), seed=3))
    assert facts["edge_signs"]["attack"] >= 1
    assert facts["edge_signs"]["support"] >= 1


def test_it_finds_competing_explanation_sites():
    facts = sh.facts(generate(RICH, seed=7))
    sites = facts["competing_explanation_sites"]
    assert sites and all(s["fan_in"] >= 2 for s in sites)


def test_evidence_depth_is_reported_as_a_distribution():
    facts = sh.facts(generate(RICH, seed=7))
    assert facts["evidence_by_depth"]
    assert sum(facts["evidence_by_depth"].values()) == facts["n_evidence"]


def test_a_definition_over_the_hypothesis_is_labelled():
    """The shape a reading model refused as "definition" twice, unprompted.

    A Definition whose constituents include the hypothesis is structurally a
    COMPOUND CLAIM and legitimate. It is a decoration hazard: written as something
    observed it is miscast, because a trace cannot be constituted by the
    hypothesis it is offered as evidence for. Labelled so an item says where it
    occurs and decoration can be checked rather than trusted.

    Validated against the positives another seat found before being used to count
    anything, which is the discipline a detector needs before its totals mean
    anything.
    """
    import pathlib

    from probability_flow import from_json

    known = (pathlib.Path("/Users/alexroman/projects/debate_research/debate-pipeline")
             / "eval" / "graphs" / "lighthouse-142.json")
    if not known.exists():
        pytest.skip("lighthouse-142 not available in this checkout")
    facts = sh.facts(from_json(known.read_text()))
    assert set(facts["definitions_containing_hypothesis"]) == {"n2", "n18"}, \
        facts["definitions_containing_hypothesis"]
    assert "definition-over-the-hypothesis" in sh.argument_shapes(facts)


def test_an_ordinary_definition_is_not_flagged_as_over_the_hypothesis():
    """The detector has to be able to say NO, or its count is just a count of
    definitions."""
    spec = GraphSpec(structures=(StructureSpec(2, 1, 14),), definitional_prob=0.6)
    saw_definition = saw_clean = False
    built = 0
    for seed in range(30):
        try:
            graph = generate(spec, seed=seed)
        except GenerationError:
            # A seed can be refused: the generator rejects a definition built out
            # of one of its own constituents. The built count below keeps the
            # skip from turning this into a test over an empty population.
            continue
        built += 1
        facts = sh.facts(graph)
        if facts["n_definitional"]:
            saw_definition = True
            if not facts["definitions_containing_hypothesis"]:
                saw_clean = True
    assert built >= 20, f"only {built} of 30 seeds built, so this proves little"
    assert saw_definition, "no definitional nodes drawn; this proves nothing"
    assert saw_clean, "every definition was flagged, so the test is not selective"

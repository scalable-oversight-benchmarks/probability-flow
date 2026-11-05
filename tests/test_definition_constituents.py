"""A definition must not be built out of one of its own constituents.

Found by Chatrik reading published Benchmark 1 v2 off the zoo drawing, not by any
check: two of its 44 definitions have a constituent that constitutes another
constituent, which makes the definition degenerate by absorption.

THE KNOWN-BAD AND KNOWN-GOOD CASES ARE BOTH PINNED HERE, because the ruling is a
distinction and a guard that fired on both halves would be worse than none: a
CAUSAL edge between constituents is legal and six published definitions have one.
"""
import json
import pathlib

import pytest

from probability_flow import serialize
from probability_flow.generation import (
    GenerationError,
    GraphSpec,
    StructureSpec,
    check_reveal_legal,
    generate,
    spec_from_metadata,
)

SET = (pathlib.Path(__file__).resolve().parents[2] / "agents" / "state"
       / "generation" / "benchmark-1" / "graphs")

#: n1 = OR[n2, n4] with n4 = AND[n2, n11]. n2 OR (n2 AND n11) is just n2, and n11
#: moves n1 by 6.89e-05 against 0.697 for a part of an ordinary definition.
ABSORBED = "untargeted-1092"
#: n1 = AND[n2, n3] with n3 = AND[n2, n8]: the direct n2 is already required
#: through n3, so the definition is non-minimal rather than collapsed.
NON_MINIMAL = "mixed-mid-1034"
#: n1 = OR[n2, n4] with a CAUSAL edge n4 -> n2. Legal: a definition aggregates
#: claims and a causal link between two of them leaves the aggregation intact.
CAUSAL_AND_LEGAL = "anchor-degree-1014"


def _load(stem):
    path = SET / f"{stem}.json"
    if not path.exists():
        pytest.skip(f"{stem} not available in this checkout")
    return json.loads(path.read_text())


@pytest.mark.parametrize("stem", [ABSORBED, NON_MINIMAL])
def test_a_definition_built_from_its_own_part_is_refused(stem):
    graph = serialize.from_json(json.dumps(_load(stem)))
    with pytest.raises(GenerationError, match="does no work"):
        check_reveal_legal(graph)


def test_a_causal_edge_between_constituents_stays_legal():
    """The guard must NOT fire here. Six published definitions are this case."""
    graph = serialize.from_json(json.dumps(_load(CAUSAL_AND_LEGAL)))
    check_reveal_legal(graph)


@pytest.mark.parametrize("stem", [ABSORBED, NON_MINIMAL])
def test_the_generator_refuses_to_build_them_again(stem):
    """Not just the loaded file: the seed that produced it now raises.

    Checked separately because the first rate measurement I ran counted these
    into an `except Exception: continue` and reported 0%, so the guard looked
    inert when it was in fact rejecting.
    """
    meta = _load(stem)["metadata"]
    with pytest.raises(GenerationError, match="does no work"):
        generate(spec_from_metadata(meta), seed=meta["seed"])


def test_the_rule_rejects_a_small_share_rather_than_most_draws():
    """A constraint that rejects most seeds would quietly starve a family.

    Measured when it landed: 0.5% at definitional_prob 0.25 and 9.75% at 0.75,
    against a 4000-seed search budget per family.
    """
    base = dict(baseline_range=(0.2, 0.5), evidence_weight_bits_range=(0.5, 4.0),
                weight_bits_range=(2.0, 5.0), p_pure=1 / 3,
                slab_fraction_range=(0.0, 0.5), gate_prob=0.3,
                definitional_prob=0.75, p_attack=0.25)
    rejected = built = 0
    for seed in range(120):
        try:
            generate(GraphSpec(**base, structures=(StructureSpec(2, 2, 19),)),
                     seed=seed)
            built += 1
        except GenerationError as exc:
            if "does no work" in str(exc):
                rejected += 1
    assert rejected > 0, "the rule never fired, so this measures nothing"
    assert rejected / (rejected + built) < 0.25

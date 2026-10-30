"""Which documents a reader accepts, and why the MINOR is not part of that.

THE GATE CONTRADICTED ITS OWN SPECIFICATION FROM THE START. The comment above it
in `serialize.py` has always read:

    Readers should reject a document whose major version they do not know.
    Adding a CPD union member, an edge kind, or an optional field is a MINOR
    bump and stays readable; removing or repurposing a field is a MAJOR bump.

and the code rejected any document whose MAJOR.MINOR differed, so under it no
minor bump was ever readable and the second sentence was unreachable. Nothing
reconciled the two and the suite did not notice, because every document anybody
had was written by the current minor.

IT SURFACED AS A BLOCKER on 2026-10-30. A minor was spent on a generator change
-- spike-and-slab weights, so a seed no longer reproduces its old graph -- and
the gate then refused every 1.4.x graph and every run record the benchmark
owned, because a run record embeds the document it was produced from. No field
had been removed or repurposed. The `generation` seat fixed the immediate cause
by reverting the SCHEMA version, which should never have moved for a change to
what the generator draws. These tests fix the gate.

TWO INCOMPATIBILITIES WERE WEARING ONE NUMBER: "can this reader understand this
document" and "does this generator reproduce this seed". `metadata` already
carries the second, as `generator_version` and `generator_commit`.
"""

import json

import pytest

from probability_flow import from_json, serialize


def document(version):
    """A real document, restamped. Real because a synthetic one would not
    exercise the field-level checks that run after the gate."""
    path = ("/Users/alexroman/projects/debate_research/assets/"
            "causal-graphs/speeding-play.json")
    doc = json.loads(open(path).read())
    doc["version"] = version
    return json.dumps(doc)


def older_minor():
    major, minor = (int(n) for n in serialize.VERSION.split(".")[:2])
    assert minor > 0, "this test needs a minor above zero to step below"
    return f"{major}.{minor - 1}.0"


def newer_minor():
    major, minor = (int(n) for n in serialize.VERSION.split(".")[:2])
    return f"{major}.{minor + 1}.0"


def other_major():
    major = int(serialize.VERSION.split(".")[0])
    return f"{major + 1}.0.0"


# -- what must be READ -------------------------------------------------------

def test_an_older_minor_is_READ_which_is_what_stays_readable_means():
    """The case that was a blocker. A run record is immutable evidence: it
    cannot be migrated, because re-running it is not migrating it, so the reader
    has to accept it."""
    graph = from_json(document(older_minor()))
    assert len(graph.variables) > 0


def test_this_readers_own_version_is_READ():
    assert from_json(document(serialize.VERSION)) is not None


def test_a_much_older_minor_in_the_same_major_is_READ():
    assert from_json(document("1.0.1")) is not None


def test_a_reader_reads_what_it_writes():
    """The property everything else rests on, and the one a wrong gate breaks
    first. It passed throughout, which is why nothing caught the bug."""
    import probability_flow as pf
    g = pf.CausalGraph("round trip")
    a = g.add_variable("A")
    a.set_prior(0.3)
    text = pf.to_json(g)
    assert json.loads(text)["version"] == serialize.VERSION
    assert pf.to_json(from_json(text)) == text


# -- what must be REFUSED ----------------------------------------------------

def test_a_NEWER_minor_is_refused_because_it_may_carry_a_field_we_lack():
    """Not symmetry for its own sake. A newer document may use an optional field
    or a CPD type added after this reader was written, and `_reject_unknown`
    would then refuse it complaining about a stray key rather than about a
    version, which sends the reader looking in the wrong place."""
    with pytest.raises(ValueError, match="NEWER than this reader"):
        from_json(document(newer_minor()))


def test_a_DIFFERENT_MAJOR_is_refused_which_is_the_protection_that_stays():
    """A field removed or repurposed and then read as something else is worse
    than a refusal. That is the whole reason there is a gate."""
    with pytest.raises(ValueError, match="major version"):
        from_json(document(other_major()))


def test_an_OLDER_major_is_refused_too():
    with pytest.raises(ValueError, match="major version"):
        from_json(document("0.9.0"))


@pytest.mark.parametrize("junk", ["banana", "", "1", "x.y.z", None])
def test_a_version_that_cannot_be_compared_is_refused_rather_than_guessed(junk):
    with pytest.raises(ValueError):
        from_json(document(junk))


# -- the thing the gate must not become --------------------------------------

def test_the_gate_still_fires_at_all():
    """A gate that accepts everything is the failure mode opposite to the one
    being fixed, and it would pass every test above except this one."""
    refused = 0
    for version in (other_major(), newer_minor(), "0.9.0", "banana"):
        try:
            from_json(document(version))
        except ValueError:
            refused += 1
    assert refused == 4, "the gate has stopped refusing things it must refuse"

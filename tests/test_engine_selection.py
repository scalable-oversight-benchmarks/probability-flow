"""Which engine answers, and who gets to say.

The default is `auto` and BLANK IS THE NORMAL CASE: an `engine_config` with
nothing in it is what almost every document should carry. These tests pin that,
pin the override, and pin the one asymmetry that is easy to mistake for a bug --
a bad engine name from a CALL raises, and a bad one from a DOCUMENT warns.
"""

import warnings

import pytest

from probability_flow import CausalGraph, engines, junction


def chain():
    g = CausalGraph("chain")
    a, b, c = (g.add_variable(n) for n in "ABC")
    a.set_prior(0.3)
    a.causes(b)
    b.set_cpd({(False,): 0.2, (True,): 0.8})
    b.causes(c)
    c.set_cpd({(False,): 0.1, (True,): 0.9})
    g.hypothesis = c
    return g, a, b, c


# -- the default ------------------------------------------------------------

def test_blank_engine_config_is_the_normal_case():
    g, a, b, c = chain()
    assert g.engine_config == {}
    assert engines.choose(g, "posterior") == engines.ELIMINATION
    assert engines.choose(g, "marginals") == engines.JUNCTION_TREE
    assert 0.0 < float(c.posterior()) < 1.0
    assert len(g.marginals()) == 3


def test_auto_may_also_be_written_down_explicitly():
    g, a, b, c = chain()
    g.engine_config = {"engine": "auto"}
    assert engines.choose(g, "posterior") == engines.ELIMINATION
    assert engines.choose(g, "marginals") == engines.JUNCTION_TREE


def test_enumeration_is_never_the_automatic_choice():
    """It is 42x slower than looping elimination for all marginals and the least
    accurate of the three. Selectable, never selected for you."""
    g, a, b, c = chain()
    for kind in ("posterior", "marginals"):
        assert engines.choose(g, kind) != engines.ENUMERATION


# -- the override, and its precedence ---------------------------------------

@pytest.mark.parametrize("name", list(engines.NAMES))
def test_every_engine_answers_both_questions_and_they_agree(name):
    """Including the wasteful combinations: a junction tree asked for one
    variable, and elimination asked for all of them. Both are legal requests and
    an explicit override should be honoured rather than second-guessed."""
    g, a, b, c = chain()
    reference = junction.marginals(g)
    assert float(c.posterior(engine=name)) == pytest.approx(
        reference[c].p_true, abs=1e-12)
    every = g.marginals(engine=name)
    assert set(every) == set(g.variables)
    for v in g.variables:
        assert every[v].probabilities == pytest.approx(
            reference[v].probabilities, abs=1e-12)


def test_the_call_beats_the_document():
    g, a, b, c = chain()
    g.engine_config = {"engine": "enumeration"}
    assert engines.choose(g, "posterior") == engines.ENUMERATION
    assert engines.choose(g, "posterior", "elimination") == engines.ELIMINATION


def test_the_document_beats_the_default():
    g, a, b, c = chain()
    g.engine_config = {"engine": "enumeration"}
    assert engines.choose(g, "marginals") == engines.ENUMERATION


# -- the asymmetry, which is deliberate -------------------------------------

def test_a_bad_engine_in_a_CALL_raises():
    """You typed it a moment ago; a typo should surface now rather than quietly
    giving you a different engine."""
    g, a, b, c = chain()
    with pytest.raises(ValueError, match="is not one of"):
        c.posterior(engine="junction-tree")          # hyphen, not underscore
    with pytest.raises(ValueError, match="is not one of"):
        g.marginals(engine="eliminaton")             # typo


def test_a_bad_engine_in_a_DOCUMENT_warns_and_falls_back():
    """That document may have been written against a newer library, and an engine
    changes only the METHOD. Refusing to answer a question we can answer
    correctly is the worse failure, so it warns and uses auto."""
    g, a, b, c = chain()
    g.engine_config = {"engine": "cutset_conditioning_2027"}

    with pytest.warns(UserWarning, match="does not know"):
        answer = float(c.posterior())
    assert 0.0 < answer < 1.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert engines.choose(g, "posterior") == engines.ELIMINATION


def test_the_warning_names_what_it_understands():
    g, a, b, c = chain()
    g.engine_config = {"engine": "nonsense"}
    with pytest.warns(UserWarning) as caught:
        engines.choose(g, "marginals")
    text = str(caught[0].message)
    for name in engines.NAMES:
        assert name in text


# -- the budgets ------------------------------------------------------------

def test_a_document_may_carry_its_own_budget():
    """These move the line between an answer and a refusal rather than changing
    any answer: a consumer's idea of how long it will wait is not something this
    library can know for it."""
    from probability_flow import eliminate

    g, a, b, c = chain()
    assert engines.limit(g, "max_factor_entries",
                         eliminate.MAX_FACTOR_ENTRIES) == eliminate.MAX_FACTOR_ENTRIES

    g.engine_config = {"max_factor_entries": 2}
    with pytest.raises(ValueError, match="over the 2 limit"):
        c.posterior()
    # and the junction tree has its own, because it holds every clique at once
    g.engine_config = {"max_clique_entries": 2}
    with pytest.raises(ValueError, match="over the 2 limit"):
        g.marginals()


def test_a_budget_round_trips_in_the_document():
    from probability_flow import from_json, to_json

    g, a, b, c = chain()
    g.engine_config = {"engine": "elimination", "max_factor_entries": 4096}
    back = from_json(to_json(g))
    assert back.engine_config == g.engine_config
    assert engines.choose(back, "posterior") == engines.ELIMINATION

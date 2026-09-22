import pytest

from probability_flow import Variable


def test_binary_by_default():
    v = Variable("X")
    assert v.states == (False, True)
    assert v.is_binary


def test_states_are_looked_up_by_value_never_by_position():
    v = Variable("X")
    assert v.index(True) == 1 and v.index(False) == 0
    # a position is not an accepted input, even where it would coincide
    for positional in (0, 1):
        with pytest.raises((KeyError, ValueError), match="never by position"):
            v.index(positional)

    dose = Variable("Dose", states=(10, 20, 30))
    assert dose.index(10) == 0 and dose.index(30) == 2
    with pytest.raises(KeyError, match="never by position"):
        dose.index(1)                      # used to silently mean "dose = 20"


def test_multi_state():
    v = Variable("Severity", states=("none", "mild", "severe"))
    assert not v.is_binary
    assert v.index("severe") == 2
    with pytest.raises(ValueError, match="only\\n *meaningful|meaningful for a variable"):
        v.index(True)


def test_rejects_degenerate_definitions():
    with pytest.raises(ValueError, match="non-empty name"):
        Variable("  ")
    with pytest.raises(ValueError, match="at least two states"):
        Variable("X", states=("only",))
    with pytest.raises(ValueError, match="duplicate states"):
        Variable("X", states=("a", "a"))


def test_unknown_state_names_the_options():
    v = Variable("X")
    with pytest.raises(KeyError, match="no state"):
        v.index("maybe")
    with pytest.raises(KeyError, match="never by position"):
        v.index(7)

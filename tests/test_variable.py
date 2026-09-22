import pytest

from probability_flow import Variable


def test_binary_by_default():
    v = Variable("X")
    assert v.states == (False, True)
    assert v.is_binary


def test_index_accepts_label_index_and_bool():
    v = Variable("X")
    assert v.index(True) == v.index(1) == v.index(True) == 1
    assert v.index(False) == v.index(0) == v.index(False) == 0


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
    with pytest.raises(IndexError):
        v.index(7)

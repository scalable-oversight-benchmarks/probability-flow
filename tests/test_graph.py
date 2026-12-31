from math import log2

import pytest

from probability_flow import CausalGraph, Table, Variable, logical, noisy


def chain():
    g = CausalGraph("chain")
    a = g.add_variable("A")
    b = g.add_variable("B")
    g.add_edge(a, b)
    a.set_prior(0.3)
    b.set_cpd({(False,): 0.1, (True,): 0.9})
    return g, a, b


def test_roots_means_parentless_and_nothing_else():
    g, a, b = chain()
    assert g.roots() == (a,)


def test_cycles_are_refused_at_the_edge_that_closes_them():
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    g.add_edge(a, b)
    g.add_edge(b, c)
    with pytest.raises(ValueError, match="close a cycle"):
        g.add_edge(c, a)


def test_self_loops_are_refused():
    g = CausalGraph()
    a = g.add_variable("A")
    with pytest.raises(ValueError, match="cannot cause itself"):
        g.add_edge(a, a)


def test_prior_on_a_caused_variable_is_refused():
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    g.add_edge(a, b)
    with pytest.raises(ValueError, match="has no prior of its own"):
        b.set_prior(0.5)


def test_adding_a_parent_clears_a_table_with_a_warning():
    """This used to raise, and raising left no way back -- there is no clear_cpd,
    so the only recovery was rebuilding the graph. Now it clears and says so."""
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    a.set_prior(0.3)
    b.set_prior(0.4)
    g.add_edge(a, c)
    c.set_cpd({(False,): 0.1, (True,): 0.9})
    g.check()                                     # complete before

    with pytest.warns(UserWarning, match="was CLEARED"):
        g.add_edge(b, c)

    assert c.parents == (a, b)
    with pytest.raises(ValueError, match=r"still need a CPD: 'C'"):
        g.check()                                 # and loudly incomplete after
    c.set_cpd({(False, False): 0.1, (False, True): 0.2,
                  (True, False): 0.3, (True, True): 0.9})
    g.check()


def test_the_warning_says_what_was_cleared_and_what_to_do():
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    g.add_edge(a, c)
    c.set_cpd({(False,): 0.1, (True,): 0.9})
    with pytest.warns(UserWarning) as caught:
        g.add_edge(b, c)
    message = str(caught[0].message)
    assert "Table was CLEARED" in message
    assert "written for (A)" in message          # what it was written for
    assert "Set a new CPD for 'C' over (A, B)" in message
    assert "every query on this graph will fail" in message


def test_adding_a_parent_EXTENDS_an_additive_cpd_and_changes_no_answer():
    """Extend where the extension is the identity: LR 1.0 contributes nothing."""
    from probability_flow import IndependentEvidence

    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    a.set_prior(0.3)
    b.set_prior(0.4)
    g.add_edge(a, c)
    c.set_cpd(IndependentEvidence(baseline=0.05, weights={a: log2(9.0)}))
    before = float(c.posterior())

    with pytest.warns(UserWarning, match="was EXTENDED"):
        g.add_edge(b, c)

    assert c.parents == (a, b)
    g.check()                                     # no CPD was lost
    # To TOLERANCE rather than to the bit, and the distinction is the point. The
    # claim is exact in arithmetic: a new parent at the identity contributes
    # exactly zero to the sum, so the answer does not move. The BITS matched only
    # while one engine summed one fixed set of terms; adding a parent gives
    # elimination another factor to multiply, which reorders the summation and
    # moves the last digit. Pinning the bits would be pinning the engine.
    assert float(c.posterior()) == pytest.approx(before, abs=1e-14)
    assert c.cpd.weight(b) == 0.0


def test_And_and_Or_EXTEND_when_a_constituent_is_added():
    """There is nothing to invent: And is count == n and Or is count >= 1, so
    both mean the same thing over any set, which is `same_over_any_set`."""
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    for v in (a, b, c):
        v.set_prior(0.5)
    d = g.add_definition("D")
    a.constitutes(d)
    b.constitutes(d)
    d.set_cpd(logical.And(over=[a, b]))

    c.constitutes(d)                       # silent: unambiguous
    assert d.parents == (a, b, c)
    assert float(d.posterior()) == pytest.approx(0.125)


def test_a_COUNTED_operator_is_cleared_instead():
    """k counts against a particular n, so extending would re-read it against a
    new denominator. Partial reveal no longer has this problem -- it marginalises
    the unshown constituent instead -- but extension still does."""
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    for v in (a, b, c):
        v.set_prior(0.5)
    d = g.add_definition("D")
    a.constitutes(d)
    b.constitutes(d)
    d.set_cpd(logical.Exactly(1, over=[a, b]))

    with pytest.warns(UserWarning, match="k counts against a particular number"):
        c.constitutes(d)
    assert d.parents == (a, b, c)


def test_the_operator_may_be_declared_before_its_constituents():
    """`logical.Or()` says "an OR of whatever constitutes this node"."""
    g = CausalGraph()
    d = g.add_definition("D")
    d.set_cpd(logical.Or())                # legal, and incomplete

    with pytest.raises(ValueError, match="nothing constitutes it"):
        d.posterior()                      # refused at query time, not before

    for name in "ABC":
        v = g.add_variable(name)
        v.set_prior(0.1)
        v.constitutes(d)
    assert [p.name for p in d.parents] == ["A", "B", "C"]
    assert float(d.posterior()) == pytest.approx(1 - 0.9 ** 3)


def test_an_input_less_declaration_adopts_constituents_already_there():
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.5)
    b.set_prior(0.5)
    d = g.add_definition("D")
    a.constitutes(d)
    b.constitutes(d)
    d.set_cpd(logical.Or())                # adopts A and B
    assert d.parents == (a, b)
    assert float(d.posterior()) == pytest.approx(0.75)


def test_extending_with_a_multi_state_constituent_is_refused():
    g = CausalGraph()
    a = g.add_variable("A")
    t = g.add_variable("T", states=("cold", "warm", "hot"))
    a.set_prior(0.5)
    t.set_prior((0.5, 0.3, 0.2))
    d = g.add_definition("D")
    a.constitutes(d)
    d.set_cpd(logical.Or(over=[a]))
    with pytest.raises(ValueError, match="which of them satisfies"):
        t.constitutes(d)
    assert d.parents == (a,)
    assert t.children == ()
    g.check()


def test_failed_noisy_or_extension_leaves_the_graph_unchanged():
    g = CausalGraph()
    t = g.add_variable("Temp", states=("cold", "warm", "hot"))
    a, b, d = (g.add_variable(n) for n in "ABD")
    t.set_prior((0.5, 0.3, 0.2))
    for parent in (a, b):
        parent.set_prior(0.5)
        parent.causes(d)
    d.set_cpd(noisy.Or({a: 0.9, b: 0.9}))
    before = g.to_json()
    posterior = float(d.posterior())

    with pytest.raises(ValueError, match="which states count"):
        t.causes(d)

    assert d.parents == d.cpd.parents == (a, b)
    assert t.children == ()
    assert g.to_json() == before
    g.check()
    assert float(d.posterior()) == pytest.approx(posterior)


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize("extend", [False, True])
def test_a_warning_raised_as_an_error_leaves_the_edge_and_cpd_untouched(extend):
    g, a, b = chain()
    c = g.add_variable("C")
    c.set_prior(0.5)
    if extend:
        b.set_cpd(noisy.Or({a: 0.9}))
    original = b.cpd
    with pytest.raises(UserWarning, match="was EXTENDED" if extend else "was CLEARED"):
        g.add_edge(c, b)
    assert b.cpd is original
    assert b.parents == (a,)
    assert c.children == ()
    g.check()


def test_check_rejects_a_cpd_over_a_different_parent_with_the_same_states():
    g, _, b = chain()
    c = g.add_variable("C")
    c.set_prior(0.5)
    # The rows are valid even with the wrong parent, so CPD.validate() alone passes.
    b.cpd.parents = (c,)
    b.cpd.validate()
    with pytest.raises(ValueError, match="CPD for 'B'.*parents"):
        g.check()


def test_cpd_must_condition_on_exactly_the_parents():
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    g.add_edge(a, c)
    stray = Table(c, [a, b], {k: 0.5 for k in
                              [(False, False), (False, True),
                               (True, False), (True, True)]})
    with pytest.raises(ValueError, match="exactly the variable's parents"):
        c.set_cpd(stray)


def test_duplicate_names_are_refused():
    g = CausalGraph()
    g.add_variable("A")
    with pytest.raises(ValueError, match="already here"):
        g.add_variable("A")


def test_duplicate_edges_are_refused():
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    g.add_edge(a, b)
    with pytest.raises(ValueError, match="already here"):
        g.add_edge(a, b)


def test_a_variable_from_ANOTHER_graph_is_refused():
    g, a, b = chain()
    elsewhere = CausalGraph("elsewhere")
    stranger = elsewhere.add_variable("Stranger")
    with pytest.raises(ValueError, match="not in this graph"):
        g.add_edge(stranger, b)


def test_a_variable_in_no_graph_says_so():
    other = Variable("A")
    with pytest.raises(ValueError, match="not been added to a graph"):
        other.parents


def test_topological_order_puts_causes_first():
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    g.add_edge(b, c)
    g.add_edge(a, b)
    order = g.topological_order()
    assert order.index(a) < order.index(b) < order.index(c)


def test_check_names_what_is_missing():
    g = CausalGraph()
    g.add_variable("A")
    g.add_variable("B")
    assert not g.is_complete
    with pytest.raises(ValueError, match="still need a CPD"):
        g.check()


def test_lookup_by_name():
    g, a, b = chain()
    assert g.by_name("A") is a
    with pytest.raises(KeyError, match="no variable named"):
        g.by_name("Nope")


def test_the_graph_stores_no_hypothesis():
    """Being the hypothesis is a property of the question, not the graph."""
    g, a, b = chain()
    state = repr(g) + repr(g.variables) + repr(g.edges())
    for word in ("hypothesis", "target", "root="):
        assert word not in state.lower()


def test_a_cycle_is_reported_as_a_cycle_even_when_the_node_has_a_cpd():
    """A cycle is structurally impossible; a stale CPD is only a workflow
    complaint. The impossible one has to win, or a genuine cycle gets reported
    as 'build the structure first'."""
    g = CausalGraph()
    x, y, z = (g.add_variable(n) for n in "XYZ")
    x.set_prior(0.5)            # a prior is x's CPD
    x.causes(y)
    y.causes(z)
    with pytest.raises(ValueError, match="would close a cycle"):
        z.causes(x)


# -- renaming, and the two indexes that have to move with it -----------------

def test_renaming_moves_the_name_index_with_it():
    """The bug: the index was built on add and never updated.

    After a rename the subscript FAILED on the current name and silently
    SUCCEEDED on the obsolete one -- returning the right object under a key that
    no longer described it. Renaming is the NL wrapper's entire job.
    """
    g = CausalGraph("rename")
    v = g.add_variable("placeholder A")

    v.name = "Alice took the key"

    assert g.by_name("Alice took the key") is v
    with pytest.raises(KeyError, match="no variable named 'placeholder A'"):
        g.by_name("placeholder A")
    assert "placeholder A" not in g._by_name


def test_renaming_leaves_the_id_alone():
    """Both keys, as asked: the id is what survives the rename."""
    g = CausalGraph("rename")
    v = g.add_variable("placeholder A")
    ident = v.id

    v.name = "Alice took the key"

    assert g[ident] is v
    assert g.by_id(ident) is v
    assert g.by_name(v.name) is v
    assert v.id == ident


def test_renaming_to_a_taken_name_is_refused():
    """`add` refuses a duplicate; a rename that could do what add forbids would
    leave the name index unable to represent the result."""
    g = CausalGraph("rename")
    a, b = g.add_variable("A"), g.add_variable("B")
    with pytest.raises(ValueError, match="a variable with that name is already here"):
        b.name = "A"
    assert g.by_name("A") is a and g.by_name("B") is b


def test_renaming_to_its_own_name_is_a_no_op():
    g = CausalGraph("rename")
    a = g.add_variable("A")
    a.name = "A"
    assert g.by_name("A") is a


def test_a_variable_can_be_renamed_before_it_joins_a_graph():
    from probability_flow import Variable

    v = Variable("draft")
    v.name = "final"
    g = CausalGraph("rename")
    g.add(v)
    assert g.by_name("final") is v


def test_the_subscript_takes_ids_and_says_so_when_given_a_name():
    g = CausalGraph("subscript")
    a = g.add_variable("Rain")
    assert g["v0"] is a
    with pytest.raises(KeyError, match="is a NAME, not an id"):
        g["Rain"]
    with pytest.raises(KeyError, match="no variable with id 'v9'"):
        g["v9"]


def test_by_name_says_so_when_given_an_id():
    g = CausalGraph("subscript")
    g.add_variable("Rain")
    with pytest.raises(KeyError, match="is an ID, not a name"):
        g.by_name("v0")


def test_an_id_cannot_be_rewritten_once_the_variable_is_in_a_graph():
    g = CausalGraph("ident")
    a = g.add_variable("Rain")
    with pytest.raises(ValueError, match="ids are stable by construction"):
        a.id = "v99"
    assert a.id == "v0" and g["v0"] is a


def test_an_id_may_be_set_before_joining_a_graph():
    from probability_flow import Variable

    v = Variable("Rain")
    v.id = "mine"
    CausalGraph("ident").add(v)
    assert v.id == "mine"


def test_the_reader_leaves_no_phantom_id_behind():
    """`add_evidence` inserts with an auto id, then the reader restores the
    document's. The old key must GO, not merely be joined by the new one."""
    g = CausalGraph("ev")
    x = g.add_variable("X")
    x.set_prior(0.3)
    x.add_evidence("witness", p_if=0.9, p_if_not=0.2)

    back = CausalGraph.from_json(g.to_json())
    assert sorted(back._by_id) == [v.id for v in back.variables]
    assert len(back._by_id) == len(back.variables)
    for v in back.variables:
        assert back[v.id] is v

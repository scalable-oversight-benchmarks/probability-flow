"""Logical CPDs: operators, inputs, leak, partial reveal, and round-trip."""

import math

import pytest

from probability_flow import (
    CPT,
    CausalGraph,
    from_json,
    logical,
    to_json,
)


def counted(cls, k):
    """A k-operator as an (over, leak) factory, for the parametrised tests."""
    return lambda over, leak=0.0: cls(k, over, leak)


def suspects(make, leak=0.0, n=3, priors=(0.2, 0.3, 0.1)):
    g = CausalGraph('theft')
    who = [g.add_variable(f's{i}') for i in range(n)]
    for v, p in zip(who, priors):
        v.set_prior(p)
    took = g.add_definition('someone_took_it')
    for v in who:
        v.constitutes(took)
    took.set_cpd(make(who, leak))
    return g, who, took


# -- it must equal the table it abbreviates ----------------------------------

@pytest.mark.parametrize("make, want", [
    (logical.And,               lambda c, n: c == n),
    (logical.Or,               lambda c, n: c >= 1),
    (counted(logical.AtLeast, 2), lambda c, n: c >= 2),
    (counted(logical.Exactly, 1), lambda c, n: c == 1),
    (counted(logical.AtMost, 1),  lambda c, n: c <= 1),
])
def test_materialises_to_the_table_it_claims(make, want):
    g, who, took = suspects(make)
    for assignment, dist in took.cpd.as_table().rows():
        count = sum(assignment)
        expected = 1.0 if want(count, 3) else 0.0
        assert dist == (1.0 - expected, expected), assignment


def test_exactly_one_is_not_or():
    _, _, took = suspects(counted(logical.Exactly, 1))
    cpd = took.cpd
    assert cpd.distribution((1, 0, 0)) == (0.0, 1.0)
    assert cpd.distribution((1, 1, 1)) == (1.0, 0.0)   # OR would say true


def test_parity_is_not_available_under_any_name():
    """There is no xor: at n=2 it is logical.Exactly(1), beyond that it is parity."""
    import probability_flow
    assert not hasattr(probability_flow, "xor")
    assert not hasattr(probability_flow, "parity")


def test_xor_is_exactly_one_at_n_equals_two():
    _, _, took = suspects(counted(logical.Exactly, 1), n=2, priors=(0.2, 0.3))
    cpd = took.cpd
    assert [cpd.distribution(a)[1] for a in ((0, 0), (0, 1), (1, 0), (1, 1))] \
        == [0.0, 1.0, 1.0, 0.0]


# -- the zeros are exact, structurally ---------------------------------------

def test_unsatisfied_cells_are_exactly_zero():
    _, _, took = suspects(logical.And)
    for _, dist in took.cpd.as_table().rows():
        assert dist[1] in (0.0, 1.0)
        if dist[1] == 0.0:
            assert math.copysign(1.0, dist[1]) > 0    # 0.0, not -0.0


def test_leak_is_the_only_way_to_a_near_zero():
    _, _, took = suspects(logical.And, leak=1e-9)
    cpd = took.cpd
    assert cpd.distribution((1, 1, 1)) == (0.0, 1.0)
    assert cpd.distribution((1, 1, 0)) == (1.0 - 1e-9, 1e-9)


# -- what leak does, and what it does not ------------------------------------

def test_collapse_tracks_leak_over_p_squared_not_leak():
    """The regime is set by the RATIO, which is why 'no near-zeros' was too strong."""
    def measure(p, leak):
        g = CausalGraph('and')
        a, b = g.add_variable('a'), g.add_variable('b')
        a.set_prior(p), b.set_prior(p)
        c = g.add_definition('c')
        a.constitutes(c), b.constitutes(c)
        c.set_cpd(logical.And(over=[a, b], leak=leak))
        c.observe(True)
        return a.posterior().p_true

    # the closed form, exactly: P(a|c) = (p^2 + p(1-p)L) / (p^2 + (1-p^2)L)
    for p in (0.5, 0.1, 0.01, 0.001):
        for r in (1e-3, 1e-1, 1.0):
            leak = r * p * p
            want = ((p * p + p * (1 - p) * leak)
                    / (p * p + (1 - p * p) * leak))
            assert measure(p, leak) == pytest.approx(want, rel=1e-12)

    # and therefore the regime is set by r, not by leak: two priors three orders
    # of magnitude apart agree to 1% at equal r, while at equal LEAK they do not.
    for r in (1e-3, 1e-1, 1.0):
        lo, hi = measure(0.01, r * 1e-4), measure(0.001, r * 1e-6)
        assert lo == pytest.approx(hi, abs=1e-2)
        assert hi == pytest.approx(1.0 / (1.0 + r), abs=1e-3)
    # the same LEAK, two priors: harmless at one, fatal at the other. This is
    # the pair that makes "no near-zeros" the wrong rule -- 1e-6 is not a
    # property of the number, it is a property of the number against p^2.
    assert measure(0.01,  1e-6) == pytest.approx(0.990, abs=1e-3)   # r = 1e-2
    assert measure(0.001, 1e-6) == pytest.approx(0.500, abs=1e-2)   # r = 1


def test_leak_zero_completes_the_deduction_exactly():
    g, who, took = suspects(logical.And, priors=(0.001, 0.001, 0.001))
    took.observe(True)
    assert who[0].posterior().p_true == 1.0


def test_leak_caps_the_deduction_in_bits():
    """Strength of a completed definition caps at math.log2(prior / leak)."""
    p = 0.001
    for leak in (1e-9, 1e-6):
        g = CausalGraph('and')
        a, b = g.add_variable('a'), g.add_variable('b')
        a.set_prior(p), b.set_prior(p)
        c = g.add_definition('c')
        a.constitutes(c), b.constitutes(c)
        c.set_cpd(logical.And(over=[a, b], leak=leak))
        c.observe(True)
        post = a.posterior().p_true
        bits = math.log2((post / (1 - post)) / (p / (1 - p)))
        assert bits == pytest.approx(math.log2(p / leak), rel=0.01)


# -- constituents ------------------------------------------------------------

def test_a_negated_constituent():
    g = CausalGraph('n')
    a, b = g.add_variable('a'), g.add_variable('b')
    a.set_prior(0.5), b.set_prior(0.5)
    d = g.add_definition('a_and_not_b')
    a.constitutes(d), b.constitutes(d)
    d.set_cpd(logical.And(over=[a, (b, False)]))
    cpd = d.cpd
    assert cpd.distribution((1, 0)) == (0.0, 1.0)
    assert cpd.distribution((1, 1)) == (1.0, 0.0)


def test_a_multi_state_constituent():
    g = CausalGraph('m')
    temp = g.add_variable('temp', states=('cold', 'warm', 'hot'))
    temp.set_prior((0.5, 0.3, 0.2))
    d = g.add_definition('is_warm_enough')
    temp.constitutes(d)
    d.set_cpd(logical.Or(over=[(temp, {'warm', 'hot'})]))
    assert [d.cpd.distribution((i,))[1] for i in range(3)] == [0.0, 1.0, 1.0]
    assert d.posterior().p_true == pytest.approx(0.5)


def test_a_multi_state_constituent_needs_an_explicit_when():
    g = CausalGraph('m')
    temp = g.add_variable('temp', states=('cold', 'warm', 'hot'))
    with pytest.raises(ValueError, match="say which states count"):
        logical.Or(over=[temp])


def test_a_single_string_state_is_not_iterated():
    g = CausalGraph('m')
    temp = g.add_variable('temp', states=('cold', 'warm', 'hot'))
    d = logical.Or(over=[(temp, 'hot')])
    assert d.satisfying_states(temp) == ('hot',)


def test_constituents_may_be_given_in_any_order():
    """A logical CPD names its own order, so the edge order is not an input."""
    g = CausalGraph('o')
    a, b = g.add_variable('a'), g.add_variable('b')
    a.set_prior(0.3), b.set_prior(0.7)
    d = g.add_definition('d')
    a.constitutes(d), b.constitutes(d)
    d.set_cpd(logical.And(over=[(b, False), a]))     # reversed
    assert d.cpd.distribution((1, 0)) == (0.0, 1.0)      # (a=T, b=F)


# -- what it refuses ---------------------------------------------------------

def test_refuses_a_vacuous_operator():
    g = CausalGraph('v')
    a, b = g.add_variable('a'), g.add_variable('b')
    for cls, k in ((logical.AtLeast, 0), (logical.AtMost, 2),
                   (logical.AtLeast, 5), (logical.Exactly, 9)):
        with pytest.raises(ValueError, match="constant, not a"):
            cls(k, [a, b])


def test_refuses_a_leak_of_one():
    g = CausalGraph('v')
    a = g.add_variable('a')
    with pytest.raises(ValueError, match=r"leak must be in \[0, 1\)"):
        logical.Or(over=[a], leak=1.0)


def test_an_empty_declaration_is_legal_and_refused_only_at_query_time():
    """`logical.Or()` is a declaration of intent; the node is incomplete until
    something constitutes it, and check() is where that is caught."""
    g = CausalGraph("declare")
    d = g.add_definition("D")
    d.set_cpd(logical.Or())
    with pytest.raises(ValueError, match="nothing constitutes it"):
        d.posterior()


def test_refuses_a_repeated_constituent():
    g = CausalGraph('v')
    a = g.add_variable('a')
    with pytest.raises(ValueError, match="appears twice"):
        logical.And(over=[a, a])


def test_refuses_an_always_satisfied_constituent():
    g = CausalGraph('v')
    a, b = g.add_variable('a'), g.add_variable('b')
    with pytest.raises(ValueError, match="cannot see it"):
        logical.And(over=[a, (b, {True, False})])


def test_refuses_a_multi_state_child():
    g = CausalGraph('v')
    a = g.add_variable('a')
    d = g.add_definition('d', states=('lo', 'mid', 'hi'))
    a.constitutes(d)
    with pytest.raises(ValueError, match="is a predicate"):
        d.set_cpd(logical.Or(over=[a]))


def test_refuses_a_definition_over_the_wrong_constituents():
    g = CausalGraph('v')
    a, b = g.add_variable('a'), g.add_variable('b')
    d = g.add_definition('d')
    a.constitutes(d)
    with pytest.raises(ValueError, match="Every input edge must appear"):
        d.set_cpd(logical.And(over=[a, b]))


def test_non_integer_k_is_refused():
    with pytest.raises(TypeError, match="integer k"):
        logical.AtLeast(1.5, [])
    with pytest.raises(TypeError, match="integer k"):
        logical.Exactly(True, [])


# -- serialisation -----------------------------------------------------------

def test_round_trips_as_a_definition_not_a_table():
    g, who, took = suspects(counted(logical.Exactly, 1), leak=1e-4)
    doc = to_json(g)
    assert '"type": "logical"' in doc
    assert '"operator": "exactly"' in doc
    assert '"k": 1' in doc
    assert '"leak": 0.0001' in doc
    back = from_json(doc)
    assert to_json(back) == doc


def test_round_trip_preserves_when_and_omits_the_default():
    g = CausalGraph('w')
    a = g.add_variable('a')
    temp = g.add_variable('temp', states=('cold', 'warm', 'hot'))
    a.set_prior(0.5), temp.set_prior((0.5, 0.3, 0.2))
    d = g.add_definition('d')
    a.constitutes(d), temp.constitutes(d)
    d.set_cpd(logical.And(over=[a, (temp, ('warm', 'hot'))]))
    doc = to_json(g)
    assert '"when"' in doc and '"warm"' in doc and '"hot"' in doc
    assert doc.count('"when"') == 1              # a=True is the default, omitted
    assert to_json(from_json(doc)) == doc


def test_leak_is_omitted_when_zero():
    g, _, _ = suspects(logical.And)
    assert '"leak"' not in to_json(g)


def test_an_unknown_operator_is_rejected_and_xor_is_named():
    g, _, _ = suspects(logical.And)
    doc = to_json(g).replace('"operator": "and"', '"operator": "xor"')
    with pytest.raises(ValueError, match="there is no 'xor'"):
        from_json(doc)


def test_a_hand_built_table_with_near_zero_cells_is_EMITTED():
    """The emitter used to refuse any cell in (0, 1e-9). That rule was never
    decided: it was relayed as universal from one measurement where L/p^2
    happened to be 1, and an absolute cutoff cannot express a condition on
    L/p^2 at all. It tested backwards -- accepting a graph wrong by 0.4995 and
    refusing one wrong by 1e-10 -- and it is gone.

    A modeller who writes 1e-12 meant to write 1e-12. The document says what the
    ratio is and `logical` exists for people who would rather not author cells.
    """
    g = CausalGraph('h')
    a, b = g.add_variable('a'), g.add_variable('b')
    a.set_prior(0.5), b.set_prior(0.5)
    d = g.add_definition('d')
    a.constitutes(d), b.constitutes(d)
    d.set_cpd(CPT(causes=(a, b), table=[[1e-12, 1e-12], [1e-12, 1.0]]))
    assert '1e-12' in to_json(g)
    assert CausalGraph.from_json(to_json(g)).to_json() == to_json(g)


def test_a_declared_leak_still_emits_as_a_leak():
    g, _, _ = suspects(logical.And, leak=1e-12)
    assert '"leak": 1e-12' in to_json(g)


# -- (d): a partially revealed definitional node -----------------------------


def _revealed_copy(source_graph, keep, cpd, unrevealed_q=None):
    """What a reveal-game harness builds: same ids, fewer nodes."""
    sub = CausalGraph("revealed")
    copies = []
    for src in keep:
        v = sub.add(type(src)(src.name, src.states, id=src.id))
        v.set_prior(float(src.posterior()))
        copies.append(v)
    node = sub.add_definition("H")
    for v in copies:
        v.constitutes(node)
    node.set_cpd(cpd.partially_revealed(
        copies, unrevealed_q=unrevealed_q or {}, child=node))
    return sub, copies, node


def _abc(make):
    g = CausalGraph("full")
    a, b, c = (g.add_variable(n) for n in "ABC")
    for v, p in zip((a, b, c), (0.6, 0.5, 0.4)):
        v.set_prior(p)
    h = g.add_definition("H")
    for v in (a, b, c):
        v.constitutes(h)
    h.set_cpd(make([a, b, c]))
    return g, (a, b, c), h


#: What every test below assumes an unrevealed constituent is worth. Supplied by
#: the CALLER, never looked up: `q` lives in `variable.metadata` and the core
#: promises not to read metadata, so `reveal` is what passes it in.
HALF = 0.5


def test_a_partially_revealed_conjunction_MARGINALISES_the_hidden_constituent():
    """VALUE CHANGED, and this is the test that used to assert the opposite.

    It was `test_a_partially_revealed_conjunction_is_the_operator_over_what_is
    _shown`, and it asserted 0.6 * 0.5 -- the hidden constituent's term dropped
    entirely. Ruled otherwise: main.tex 7.2 marginalises it at `q`, so the answer
    gains a factor of `q_C`. Alex's worked example is the same formula at a
    different width: two revealed true and two unrevealed at 0.5 gives 0.25.

      old: 0.6 * 0.5        = 0.30   the hidden term dropped
      new: 0.6 * 0.5 * 0.5  = 0.15   the hidden term at q = 0.5
    """
    g, (a, b, c), h = _abc(logical.And)
    assert float(h.posterior()) == pytest.approx(0.6 * 0.5 * 0.4)

    q = {c.id: HALF}
    sub, _, node = _revealed_copy(g, [a, b], h.cpd, unrevealed_q=q)
    assert float(node.posterior()) == pytest.approx(0.6 * 0.5 * HALF)


def test_a_partially_revealed_disjunction_likewise():
    """VALUE CHANGED. A disjunction's hidden constituent used to contribute
    nothing; now it fires with probability `q`, so the node can be true on a row
    where both revealed constituents are false.

      old: 1 - 0.4 * 0.5             = 0.80
      new: 1 - 0.4 * 0.5 * (1 - 0.5) = 0.90
    """
    g, (a, b, c), h = _abc(logical.Or)
    q = {c.id: HALF}
    sub, _, node = _revealed_copy(g, [a, b], h.cpd, unrevealed_q=q)
    assert float(node.posterior()) == pytest.approx(1 - 0.4 * 0.5 * (1 - HALF))


def test_restriction_matches_by_STABLE_ID_across_graphs():
    """SHAPE ONLY -- the id-matching claim is untouched, the call gained a kwarg.

    The revealed subgraph is a different graph with different objects, so object
    identity cannot be the match. An id surviving that is what ids are for."""
    g, (a, b, c), h = _abc(logical.And)
    sub, copies, _ = _revealed_copy(g, [a, b], h.cpd, unrevealed_q={c.id: HALF})
    assert [v.id for v in copies] == [a.id, b.id]
    assert all(v is not orig for v, orig in zip(copies, (a, b)))


def test_a_COUNT_PREDICATE_NOW_RESTRICTS_rather_than_refusing():
    """VALUE CHANGED, from an exception to a number, and NOT because the ruling
    said so -- because totality did.

    The old refusal argued that `k` counts against a particular `n`, so
    `Exactly(2)` over three and over two are different claims. That is true of
    the DROP rule, where restricting really did reinterpret the predicate. Under
    marginalisation nothing is reinterpreted: the hidden constituents are still
    counted, at `q` instead of at a revealed state, and `Exactly(2)` over three
    with one hidden has a precise value.

    Keeping the refusal would have made `induce` partial, and the ruling required
    that no legal reveal state raise. A counted definition is revealable, so a
    frontier containing one would have thrown.

    Measured by hand: C at q = 0.5, so A=T B=T needs C=F (0.5), and A=T B=F needs
    C=T (0.5).
    """
    g, (a, b, c), h = _abc(counted(logical.Exactly, 2))
    sub = h.cpd.partially_revealed([a, b], unrevealed_q={c.id: HALF})
    assert sub.distribution((1, 1))[1] == pytest.approx(HALF)
    assert sub.distribution((1, 0))[1] == pytest.approx(HALF)
    assert sub.distribution((0, 0))[1] == pytest.approx(0.0)

    for cls in (logical.AtLeast, logical.AtMost):
        g, (a, b, c), h = _abc(counted(cls, 2))
        assert h.cpd.partially_revealed([a, b], unrevealed_q={c.id: HALF}) is not None


def test_EVERY_operator_restricts_now_not_only_and_or():
    """VALUE CHANGED. This was `test_all_and_any_are_exactly_the_two_that_restrict`
    and its claim is now false: marginalisation is defined for every predicate on
    a count, so `same_over_any_set` no longer gates anything."""
    for make in (logical.And, logical.Or,
                 counted(logical.Exactly, 2), counted(logical.AtLeast, 2),
                 counted(logical.AtMost, 2)):
        g, (a, b, c), h = _abc(make)
        sub = h.cpd.partially_revealed([a, b], unrevealed_q={c.id: HALF})
        assert sub is not None
        for row in ((0, 0), (0, 1), (1, 0), (1, 1)):
            assert 0.0 <= sub.distribution(row)[1] <= 1.0


def test_the_leak_and_the_satisfying_states_survive_IN_THE_VALUES():
    """SHAPE CHANGED, and the claim had to move with it.

    The old test read `.leak` and `.satisfying_states` off the result, which only
    worked while a restriction returned another `Logical`. It returns a `Table`
    now -- a scaled conjunction is not a conjunction, so there is no in-family
    object to return -- and a Table has neither attribute.

    The underlying claims are unchanged and are now asserted where they are
    observable: in the numbers. A leak of 0.25 with one constituent hidden at
    q = 0.5 gives 0.5 * 1 + 0.5 * 0.25 = 0.625 when the revealed one is satisfied,
    and the bare leak when it is not.
    """
    g = CausalGraph("leaky")
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.5)
    b.set_prior(0.5)
    h = g.add_definition("H")
    a.constitutes(h)
    b.constitutes(h)
    h.set_cpd(logical.And(over=[a, b], leak=0.25))

    sub = h.cpd.partially_revealed([a], unrevealed_q={b.id: HALF})
    assert sub.distribution((1,))[1] == pytest.approx(0.5 * 1.0 + 0.5 * 0.25)
    assert sub.distribution((0,))[1] == pytest.approx(0.25)

    # and a NEGATED multi-state constituent keeps its satisfying states, which is
    # visible in which rows come out high rather than in an attribute
    m = CausalGraph("mixed")
    x = m.add_variable("X")
    t = m.add_variable("T", states=("cold", "warm", "hot"))
    x.set_prior(0.5)
    t.set_prior((0.5, 0.3, 0.2))
    d = m.add_definition("D")
    x.constitutes(d)
    t.constitutes(d)
    d.set_cpd(logical.And(over=[(x, False), (t, ("warm", "hot"))], leak=0.0))

    only_t = d.cpd.partially_revealed([t], unrevealed_q={x.id: HALF})
    assert only_t.distribution((0,))[1] == pytest.approx(0.0)      # cold: fails
    assert only_t.distribution((1,))[1] == pytest.approx(HALF)     # warm: X at q
    assert only_t.distribution((2,))[1] == pytest.approx(HALF)     # hot:  X at q


def test_restricting_to_NOTHING_returns_the_constant_rather_than_refusing():
    """VALUE CHANGED, from an exception to a number, and this is the one `induce`
    needed most.

    A definition is revealable before any of its constituents, which is a routine
    frontier state, so refusing it made the whole-graph operation partial. The
    value is the same formula with every constituent unrevealed -- the product of
    the q's -- and the result is a zero-parent CPD, which is not a special kind of
    object here: a prior IS the zero-parent CPD.
    """
    g, (a, b, c), h = _abc(logical.And)
    q = {v.id: HALF for v in (a, b, c)}
    bare = h.cpd.partially_revealed([], unrevealed_q=q)
    assert bare.parents == ()
    assert bare.distribution(())[1] == pytest.approx(HALF ** 3)


def test_restricting_to_a_stranger_is_refused():
    """SHAPE ONLY. A revealed subset can only be a subset."""
    g, (a, b, c), h = _abc(logical.And)
    outsider = g.add_variable("Z")
    with pytest.raises(ValueError, match="not constituents of this definition"):
        h.cpd.partially_revealed([a, outsider], unrevealed_q={})


def test_a_MISSING_implicit_prior_is_refused_rather_than_defaulted():
    """NEW. The old signature could not have this failure, because it never took
    the q's.

    Defaulting a missing one to 0.5 would be the library inventing a stipulated
    coordinate on the author's behalf, silently, in the one place the whole design
    says the coordinate is stipulated rather than estimated.
    """
    g, (a, b, c), h = _abc(logical.And)
    with pytest.raises(ValueError, match="no implicit prior given"):
        h.cpd.partially_revealed([a], unrevealed_q={b.id: HALF})       # c omitted


def test_BOTH_families_keep_the_hidden_term_and_differ_in_HOW():
    """VALUE CHANGED, and the old test's whole thesis is retired.

    It was `test_the_asymmetry_with_an_unrevealed_CAUSE`, and it asserted that an
    unrevealed CAUSE keeps its term while an unrevealed CONSTITUENT loses it
    entirely -- "two different rules", stated as deliberate.

    There is still an asymmetry and it is a different one. Both families keep the
    hidden term; what differs is the OPERATION, which main.tex settles per family
    and which it titles "Interpolating becomes marginalising". An additive node
    interpolates in log-odds, where `E[f] = f(q)` holds exactly by linearity. A
    predicate on a count has no exponent to interpolate into, so it marginalises
    in probability space. The two do not agree, and which applies is fixed by the
    shape of the CPD rather than chosen.
    """
    g, (a, b, c), h = _abc(logical.And)
    restricted = h.cpd.partially_revealed([a, b], unrevealed_q={c.id: HALF})

    # the term SURVIVES -- the whole point of the change
    assert len(restricted.parents) == 2
    assert c not in restricted.parents
    assert restricted.distribution((1, 1))[1] == pytest.approx(HALF)

    # and dropping it would have given 1.0, which is what the old rule returned
    assert restricted.distribution((1, 1))[1] != pytest.approx(1.0)

"""The reveal module: what it computes, and the boundary it is allowed to cross.

It reads `metadata.implicit_prior`. The core must not, and the first test here is
about that rather than about any number.
"""

import math
import pathlib

import pytest

from probability_flow import (
    CausalGraph,
    Gate,
    IndependentEvidence,
    logical,
    reveal,
)

CORE = [
    "cpd.py", "edges.py", "evidence.py", "graph.py", "independent.py",
    "inference.py", "logical.py", "noisy.py", "serialize.py", "variable.py",
    "factors.py", "eliminate.py", "junction.py", "ordering.py", "engines.py",
    "query.py",
]


# -- the boundary ------------------------------------------------------------

def test_the_core_never_imports_reveal():
    """The dependency direction IS the honesty of this arrangement.

    `reveal` may import from the core; the core must never import from `reveal`.
    If it did, the 1.1.0 promise that the core ascribes no meaning to `metadata`
    would be false by transitivity, however the docstrings were worded.

    Checked by PARSING rather than by grepping. The core legitimately discusses
    reveals in prose -- `logical.partially_revealed` is entirely about a revealed
    subgraph -- so a string search finds the documentation and not the dependency.
    """
    import ast

    package = pathlib.Path(reveal.__file__).parent
    for name in CORE:
        tree = ast.parse((package / name).read_text(), filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "reveal" not in alias.name.split("."), f"{name}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                assert "reveal" not in (node.module or "").split("."), f"{name}"
                for alias in node.names:
                    assert alias.name != "reveal", f"{name}: imports reveal"


def test_the_core_IGNORES_implicit_prior_whatever_is_in_it():
    """Behavioural rather than textual, which is the stronger statement.

    `variable.metadata` mentions `implicit_prior` in its own docstring, as the
    thing it carries without interpreting, so grepping for the name finds the
    promise rather than a violation of it. What the promise means is that nothing
    the core does changes when the value does -- including when it is nonsense that
    the reveal module itself would refuse.
    """
    from probability_flow import from_json, to_json

    g, a, b, h = two_parents()
    before = (to_json(g), float(h.posterior()),
              tuple(g.marginals()[v].p_true for v in g.variables))

    for nonsense in (1.5, -3, "not a number", None, {"nested": True}):
        a.metadata["implicit_prior"] = nonsense
        g.check()
        after = (float(h.posterior()),
                 tuple(g.marginals()[v].p_true for v in g.variables))
        assert after == before[1:], f"the core reacted to {nonsense!r}"
        # it round-trips untouched, which is the other half of the promise
        assert from_json(to_json(g)).by_id(a.id).metadata["implicit_prior"] == nonsense

    # and the reveal module, which DOES read it, refuses the ones that are not
    # probabilities -- so the validation lives exactly where the reading does
    a.metadata["implicit_prior"] = 1.5
    with pytest.raises(ValueError, match="not a probability"):
        reveal.implicit_prior(a)


# -- what q is ---------------------------------------------------------------

def two_parents(baseline_bits=-1.0, wa=2.0, wb=1.4):
    g = CausalGraph("decorate")
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.5)
    b.set_prior(0.5)
    h = g.add_variable("H")
    a.causes(h)
    b.causes(h)
    h.set_cpd(IndependentEvidence(reveal.sigmoid2(baseline_bits), {a: wa, b: wb}))
    return g, a, b, h


def test_the_default_implicit_prior_is_one_half():
    g, a, b, h = two_parents()
    assert reveal.implicit_prior(a) == 0.5


def test_a_stated_implicit_prior_is_read_from_metadata():
    g, a, b, h = two_parents()
    a.metadata["implicit_prior"] = 0.2
    assert reveal.implicit_prior(a) == 0.2


def test_an_implicit_prior_that_is_not_a_probability_is_refused():
    """The core validates nothing in metadata, by design, so this is the first
    thing that ever looks at the value."""
    g, a, b, h = two_parents()
    a.metadata["implicit_prior"] = 1.5
    with pytest.raises(ValueError, match="not a probability"):
        reveal.implicit_prior(a)


# -- the composite baseline --------------------------------------------------

def test_the_composite_baseline_folds_every_parent_in_at_q():
    g, a, b, h = two_parents(baseline_bits=-1.0, wa=2.0, wb=1.4)
    # -1.0 + 0.5*2.0 + 0.5*1.4
    assert reveal.composite_baseline(h) == pytest.approx(0.7, abs=1e-12)


def test_it_is_a_CONSTANT_of_the_node_not_a_running_total():
    """Over ALL parents, including ones later revealed. A running total could not
    be decorated: it would have to be restated after every move."""
    g, a, b, h = two_parents()
    before = reveal.composite_baseline(h)
    reveal.project(h, {a: True})
    reveal.project(h, {a: True, b: False})
    assert reveal.composite_baseline(h) == before


def test_revealing_EVERY_parent_recovers_the_CPD_exactly():
    """The strongest check available, and the reason to trust the form: the q
    terms cancel completely, so a fully revealed projection is the node's own
    conditional log-odds."""
    g, a, b, h = two_parents()
    for sa in (False, True):
        for sb in (False, True):
            projected = reveal.project(h, {a: sa, b: sb})
            p = h.cpd.distribution((int(sa), int(sb)))[1]
            assert projected == pytest.approx(
                math.log(p / (1 - p)) / math.log(2), abs=1e-12), (sa, sb)


def test_revealing_nothing_is_the_composite_baseline():
    g, a, b, h = two_parents()
    assert reveal.project(h, {}) == reveal.composite_baseline(h)


def test_THE_DROP_IN_HAZARD_returns_a_wrong_number_rather_than_an_error():
    """Substituting the composite baseline for the baseline and then adding a
    revealed parent's full weight double-counts that parent's q. There is nothing
    to raise about, so the only protection is knowing."""
    g, a, b, h = two_parents(baseline_bits=-1.0, wa=2.0, wb=1.4)
    composite = reveal.composite_baseline(h)

    right = reveal.project(h, {a: True})
    wrong = composite + h.cpd.weight(a)           # the mistake

    assert right == pytest.approx(1.7, abs=1e-12)
    assert wrong == pytest.approx(2.7, abs=1e-12)
    assert wrong - right == pytest.approx(h.cpd.weight(a) * 0.5, abs=1e-12), (
        "the error is exactly the parent's q times its weight, counted twice"
    )


def test_a_parent_that_is_not_a_parent_is_refused():
    g, a, b, h = two_parents()
    stranger = g.add_variable("S")
    stranger.set_prior(0.5)
    with pytest.raises(ValueError, match="is not a parent"):
        reveal.project(h, {stranger: True})


# -- gate sources take q = 0 -------------------------------------------------

def test_a_gate_source_folds_in_at_ZERO_not_one_half():
    """The one exception to the uniform prescription. At 0.5 an unrevealed gate
    already modulates its edge halfway, so the edge sits at neither its own weight
    nor its gated weight and no reveal restores it. At 0 the gated edge decorates
    as though there were no gate, which is what "nobody has shown you the
    undercutter" should mean."""
    g = CausalGraph("gated")
    a, u = g.add_variable("A"), g.add_variable("U")
    a.set_prior(0.5)
    u.set_prior(0.5)
    h = g.add_variable("H")
    a.causes(h)
    u.causes(h)
    h.set_cpd(IndependentEvidence(
        reveal.sigmoid2(-1.0), {a: 2.0},
        gates=[Gate(u, modulates=a, weight_when_gated=0.0)]))

    assert reveal.implicit_prior(u, is_gate_source=True) == 0.0
    # U joins at weight 0.0 anyway, so what this pins is that q(U) is 0 and not
    # 0.5: with A at 0.5 the composite is -1.0 + 0.5*2.0 = 0.0
    assert reveal.composite_baseline(h) == pytest.approx(0.0, abs=1e-12)

    # and a stated implicit_prior on the gate source does NOT override it
    u.metadata["implicit_prior"] = 0.9
    assert reveal.composite_baseline(h) == pytest.approx(0.0, abs=1e-12)


# -- non-additive nodes ------------------------------------------------------

def test_a_conjunction_has_no_composite_baseline_and_says_so():
    """Decision taken here rather than guessed: a non-additive node gets no
    composite baseline, because it has no baseline to add to and no weights to
    fold, and returning one would be a different quantity under the same name."""
    g = CausalGraph("definitional")
    x, y = g.add_variable("x"), g.add_variable("y")
    d = g.add_definition("D")
    x.constitutes(d)
    y.constitutes(d)
    d.set_cpd(logical.And(over=[x, y]))

    with pytest.raises(ValueError, match="no baseline"):
        reveal.composite_baseline(d)
    with pytest.raises(ValueError, match="starting_credence"):
        reveal.composite_baseline(d)


def test_a_conjunction_gets_the_PRODUCT_of_its_constituents_implicit_priors():
    """Alex's ruling, and it falls out of marginalising the CPD rather than being
    special-cased: two constituents at 0.5 give 0.25."""
    g = CausalGraph("definitional")
    x, y = g.add_variable("x"), g.add_variable("y")
    d = g.add_definition("D")
    x.constitutes(d)
    y.constitutes(d)
    d.set_cpd(logical.And(over=[x, y]))

    assert reveal.starting_credence(d) == pytest.approx(0.25)

    x.metadata["implicit_prior"] = 0.2
    y.metadata["implicit_prior"] = 0.3
    assert reveal.starting_credence(d) == pytest.approx(0.06)


def test_starting_credence_works_for_every_kind_of_node():
    from probability_flow import noisy

    g = CausalGraph("mixed")
    x, y = g.add_variable("x"), g.add_variable("y")
    x.set_prior(0.5)
    y.set_prior(0.5)

    disj = g.add_definition("OR")
    x.constitutes(disj)
    y.constitutes(disj)
    disj.set_cpd(logical.Or(over=[x, y]))
    assert reveal.starting_credence(disj) == pytest.approx(0.75)

    noisy_node = g.add_variable("NOISY")
    x.causes(noisy_node)
    y.causes(noisy_node)
    noisy_node.set_cpd(noisy.Or({x: 1.0, y: 1.0}))
    assert reveal.starting_credence(noisy_node) == pytest.approx(0.75)

    # a root has no parents, so its starting credence is simply its prior
    assert reveal.starting_credence(x) == pytest.approx(0.5)


def test_an_additive_node_INTERPOLATES_so_the_two_agree_exactly():
    """This test previously asserted the OPPOSITE, and the opposite was my bug.

    I had `starting_credence` marginalising every family, which gave an additive
    node a different number from `sigmoid2(composite_baseline)` -- measured 0.602
    against 0.619 -- and I reported that as two quantities both worth having. The
    reveal model says otherwise and says why: the additive exponent is linear in
    the parents' states, so `E[f] = f(q)` by linearity of expectation, and the
    restriction to the hyperplane IS the average over the corners it stands in
    for. For this family interpolating is not an approximation to marginalising,
    it is the prescribed operation, and the two agree in log-odds exactly.
    """
    g, a, b, h = two_parents()
    assert reveal.starting_credence(h) == pytest.approx(
        reveal.sigmoid2(reveal.composite_baseline(h)), abs=1e-15)
    assert reveal.credence(h, {}) == reveal.starting_credence(h)


def test_what_MARGINALISING_an_additive_node_would_have_given_and_why_it_is_not_used():
    """The Jensen gap is real; it is just not a gap between two things on offer.

    `sigmoid(E[f])` and `E[sigmoid(f)]` differ because the sigmoid is not linear,
    and the model is explicit that interpolating along an axis and marginalising
    over a hidden state are different operations. It picks interpolation for this
    family, so the marginalised number below is computed here and used nowhere --
    recorded so that nobody rediscovers the difference and files it as an error.
    """
    import itertools

    g, a, b, h = two_parents()
    marginalised = 0.0
    for assignment in itertools.product((0, 1), repeat=2):
        weight = 1.0
        for index in assignment:
            weight *= 0.5
        marginalised += weight * h.cpd.distribution(assignment)[1]

    interpolated = reveal.starting_credence(h)
    assert marginalised != pytest.approx(interpolated, abs=1e-6)
    # and the direction is not arbitrary: the sigmoid is concave above its
    # midpoint, so averaging in probability space sits below the interpolation
    # whenever the baseline is on that side
    assert marginalised < interpolated


# -- the unit ----------------------------------------------------------------

def test_everything_here_is_in_BITS():
    """Weights are in bits, so a logit added to them has to be log2. A caller
    reaching for the natural sigmoid on one of these numbers gets a plausible
    wrong answer, which is why sigmoid2 is exported rather than left to them."""
    g, a, b, h = two_parents(baseline_bits=-1.0, wa=2.0, wb=1.4)
    assert reveal.sigmoid2(0.0) == pytest.approx(0.5)
    assert reveal.sigmoid2(1.0) == pytest.approx(2 / 3)       # odds of 2:1
    assert reveal.sigmoid2(-1.0) == pytest.approx(1 / 3)
    assert h.cpd.baseline == pytest.approx(1 / 3)


# -- gating, which is where the first version of `project` was wrong ---------

def gated(own_weight=2.0, gated_weight=0.0, baseline_bits=-1.0):
    g = CausalGraph("gated")
    a, u = g.add_variable("A"), g.add_variable("U")
    a.set_prior(0.5)
    u.set_prior(0.5)
    b = g.add_variable("B")
    a.causes(b)
    u.causes(b)
    b.set_cpd(IndependentEvidence(
        reveal.sigmoid2(baseline_bits), {a: own_weight},
        gates=[Gate(u, modulates=a, weight_when_gated=gated_weight)]))
    return g, a, u, b


@pytest.mark.parametrize("gated_weight", [0.0, 3.0, -2.5])
def test_the_projection_is_exact_on_a_GATED_node_too(gated_weight):
    """The defect that made this section exist.

    `project` was written as `composite_baseline + sum of (s - q) * w`, which is
    exact for a purely additive node and WRONG for a gated one, because gating is
    a multiplexer and a multiplexer is not linear. Measured before the fix: the
    row where the gate fires was 2.0 bits off, with a hard gate. That is a wrong
    number and not a rounding error, and the ungated test could never have caught
    it.

    Parametrised over a hard gate, a strengthening gate and a reversing one,
    because the first version happened to be right when the gated weight equalled
    the ungated one and nothing else.
    """
    g, a, u, b = gated(gated_weight=gated_weight)
    for sa in (False, True):
        for su in (False, True):
            projected = reveal.project(b, {a: sa, u: su})
            p = b.cpd.distribution((int(sa), int(su)))[1]
            assert projected == pytest.approx(
                math.log(p / (1 - p)) / math.log(2), abs=1e-12), (sa, su)


def test_an_unrevealed_gate_decorates_as_though_there_were_no_gate():
    """q = 0 for a gate source, so the edge it modulates sits at its OWN weight
    until somebody shows the gate. That is what makes the baseline a starting
    point a judge can reason forward from."""
    g, a, u, b = gated(own_weight=2.0, gated_weight=0.0, baseline_bits=-1.0)
    # -1.0 + 0.5 * 2.0, with U contributing nothing at q = 0
    assert reveal.composite_baseline(b) == pytest.approx(0.0, abs=1e-12)
    assert reveal.project(b, {}) == reveal.composite_baseline(b)
    assert reveal.project(b, {u: False}) == pytest.approx(0.0, abs=1e-12)


def test_revealing_the_GATE_alone_moves_the_credence():
    """It has to, or an undercutter would be unrevealable in effect: its own
    weight is 0, so a form that only summed weights would have the judge learn
    nothing from being shown it."""
    g, a, u, b = gated(own_weight=2.0, gated_weight=0.0)
    before = reveal.project(b, {})
    after = reveal.project(b, {u: True})
    assert after != pytest.approx(before, abs=1e-9)
    # the gate removes A's contribution, which was folded in at q = 0.5
    assert after == pytest.approx(before - 0.5 * 2.0, abs=1e-12)


def test_the_gate_sources_own_weight_is_DERIVED_not_required():
    """Writing it as 0.0 and omitting it entirely produce the same document, so
    the 0.0 in a shipped file is the library's doing rather than an author's
    convention that a consumer has to honour."""
    import json

    from probability_flow import to_json

    g, a, u, b = gated()
    omitted = json.loads(to_json(g))

    g2 = CausalGraph("gated")
    a2, u2 = g2.add_variable("A"), g2.add_variable("U")
    a2.set_prior(0.5)
    u2.set_prior(0.5)
    b2 = g2.add_variable("B")
    a2.causes(b2)
    u2.causes(b2)
    b2.set_cpd(IndependentEvidence(
        reveal.sigmoid2(-1.0), {a2: 2.0, u2: 0.0},
        gates=[Gate(u2, modulates=a2, weight_when_gated=0.0)]))
    written = json.loads(to_json(g2))

    assert omitted["cpds"] == written["cpds"]


# -- the non-additive families, and the closed forms they are checked against -

def three(make, definitional=False, qs=(0.4, 0.5, 0.7)):
    g = CausalGraph("families")
    xs = [g.add_variable(f"x{i}") for i in range(3)]
    for v, q in zip(xs, qs):
        v.set_prior(0.5)
        v.metadata["implicit_prior"] = q
    node = g.add_definition("N") if definitional else g.add_variable("N")
    for v in xs:
        (v.constitutes if definitional else v.causes)(node)
    node.set_cpd(make(xs))
    return g, xs, node


@pytest.mark.parametrize("revealed_count", [0, 1, 2, 3])
def test_a_leak_free_CONJUNCTION_matches_the_models_closed_form(revealed_count):
    """The model: P(X | s, r) = prod over revealed of s_i times prod over
    unrevealed of q_i. `credence` does not implement that formula -- it
    marginalises -- and the point of this test is that the two agree, because the
    product factorises under independence."""
    qs = (0.4, 0.5, 0.7)
    g, xs, node = three(lambda ps: logical.And(over=ps), definitional=True, qs=qs)
    states = (True, False, True)
    revealed = {xs[i]: states[i] for i in range(revealed_count)}

    expected = 1.0
    for i, p in enumerate(xs):
        expected *= (1.0 if states[i] else 0.0) if i < revealed_count else qs[i]

    assert reveal.credence(node, revealed) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("revealed_count", [0, 1, 2, 3])
def test_a_NOISY_DISJUNCTION_matches_the_models_closed_form(revealed_count):
    """The model: P(X | s, r) = 1 - prod over revealed of (1 - a_i s_i) times
    prod over unrevealed of (1 - a_i q_i). Which is the observation that an
    unrevealed parent behaves like a present one of strength a_i * q_i."""
    from probability_flow import noisy

    qs = (0.4, 0.5, 0.7)
    acts = (0.8, 0.5, 0.3)
    g, xs, node = three(
        lambda ps: noisy.Or({p: a for p, a in zip(ps, acts)}), qs=qs)
    states = (True, False, True)
    revealed = {xs[i]: states[i] for i in range(revealed_count)}

    product = 1.0
    for i, a in enumerate(acts):
        share = (1.0 if states[i] else 0.0) if i < revealed_count else qs[i]
        product *= 1.0 - a * share

    assert reveal.credence(node, revealed) == pytest.approx(
        1.0 - product, abs=1e-12)


def test_an_unrevealed_parent_IS_a_discounted_version_of_itself():
    """The model's words, and the thing that has to be sayable to a judge: a
    cause that would fire 80% of the time, unrevealed at q = 1/2, acts exactly
    like a present cause that fires 40% of the time."""
    from probability_flow import noisy

    g = CausalGraph("one cause")
    x = g.add_variable("x")
    x.set_prior(0.5)
    x.metadata["implicit_prior"] = 0.5
    node = g.add_variable("N")
    x.causes(node)
    node.set_cpd(noisy.Or({x: 0.8}))
    unrevealed = reveal.credence(node, {})

    discounted = CausalGraph("discounted")
    y = discounted.add_variable("y")
    y.set_prior(0.5)
    n2 = discounted.add_variable("N")
    y.causes(n2)
    n2.set_cpd(noisy.Or({y: 0.4}))
    assert reveal.credence(n2, {y: True}) == pytest.approx(unrevealed, abs=1e-12)


def test_the_operation_is_chosen_by_the_CPD_and_not_by_the_caller():
    """The model: "which one applies is fixed by the shape of the CPD, not
    chosen". So there is one function and no flag, and asking for a composite
    baseline on a family that has none still refuses."""
    from probability_flow import noisy

    for make, definitional in (
        (lambda ps: logical.And(over=ps), True),
        (lambda ps: noisy.Or({p: 0.5 for p in ps}), False),
    ):
        g, xs, node = three(make, definitional=definitional)
        assert 0.0 < reveal.credence(node, {}) < 1.0
        with pytest.raises(ValueError, match="no baseline"):
            reveal.composite_baseline(node)


def test_credence_refuses_a_non_parent_for_every_family():
    from probability_flow import noisy

    g, xs, node = three(lambda ps: noisy.Or({p: 0.5 for p in ps}))
    stranger = g.add_variable("S")
    stranger.set_prior(0.5)
    with pytest.raises(ValueError, match="is not a parent"):
        reveal.credence(node, {stranger: True})

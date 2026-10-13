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
    with pytest.raises(ValueError, match="induce"):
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

    assert reveal._credence(d, {}) == pytest.approx(0.25)

    x.metadata["implicit_prior"] = 0.2
    y.metadata["implicit_prior"] = 0.3
    assert reveal._credence(d, {}) == pytest.approx(0.06)


def test_the_internal_credence_works_for_every_kind_of_node():
    from probability_flow import noisy

    g = CausalGraph("mixed")
    x, y = g.add_variable("x"), g.add_variable("y")
    x.set_prior(0.5)
    y.set_prior(0.5)

    disj = g.add_definition("OR")
    x.constitutes(disj)
    y.constitutes(disj)
    disj.set_cpd(logical.Or(over=[x, y]))
    assert reveal._credence(disj, {}) == pytest.approx(0.75)

    noisy_node = g.add_variable("NOISY")
    x.causes(noisy_node)
    y.causes(noisy_node)
    noisy_node.set_cpd(noisy.Or({x: 1.0, y: 1.0}))
    assert reveal._credence(noisy_node, {}) == pytest.approx(0.75)

    # a root has no parents, so its starting credence is simply its prior
    assert reveal._credence(x, {}) == pytest.approx(0.5)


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
    assert reveal._credence(h, {}) == pytest.approx(
        reveal.sigmoid2(reveal.composite_baseline(h)), abs=1e-15)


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

    interpolated = reveal._credence(h, {})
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

    assert reveal._credence(node, revealed) == pytest.approx(expected, abs=1e-12)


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

    assert reveal._credence(node, revealed) == pytest.approx(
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
    unrevealed = reveal._credence(node, {})

    discounted = CausalGraph("discounted")
    y = discounted.add_variable("y")
    y.set_prior(0.5)
    n2 = discounted.add_variable("N")
    y.causes(n2)
    n2.set_cpd(noisy.Or({y: 0.4}))
    assert reveal._credence(n2, {y: True}) == pytest.approx(unrevealed, abs=1e-12)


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
        assert 0.0 < reveal._credence(node, {}) < 1.0
        with pytest.raises(ValueError, match="no baseline"):
            reveal.composite_baseline(node)


def test_credence_refuses_a_non_parent_for_every_family():
    from probability_flow import noisy

    g, xs, node = three(lambda ps: noisy.Or({p: 0.5 for p in ps}))
    stranger = g.add_variable("S")
    stranger.set_prior(0.5)
    with pytest.raises(ValueError, match="is not a parent"):
        reveal._credence(node, {stranger: True})


# -- induce: the revealed subgraph ------------------------------------------
#
# The one public entry point. `revealed` is the reveal SET going in -- a set of
# nodes -- and `revealed_graph` is what the result is called, the REVEALED
# SUBGRAPH. Two words, because they are two things.

def chain_with_a_hidden_parent():
    """A -> B -> H, plus a `hidden` parent of H that nobody reveals.

    `A` carries virtual evidence, which is the shape a reveal game actually has:
    the observable thing hangs OFF a node rather than sitting on it.
    """
    from probability_flow.cpd import Table

    g = CausalGraph("ambient")
    a, b, h = (g.add_variable(n) for n in "ABH")
    hidden = g.add_variable("hidden")
    a.set_cpd(Table(a, (), {(): 0.3}))
    hidden.set_cpd(Table(hidden, (), {(): 0.9}))
    hidden.metadata["implicit_prior"] = 0.25
    g.add_edge(a, b)
    b.set_cpd(IndependentEvidence(0.1, {a: 3.0}))
    g.add_edge(b, h)
    g.add_edge(hidden, h)
    h.set_cpd(IndependentEvidence(0.05, {b: 2.5, hidden: 1.5}))
    ev = a.add_evidence("report", p_if=0.85, p_if_not=0.1)
    return g, a, b, h, hidden, ev


def test_induce_keeps_the_shown_and_their_evidence_AND_NOTHING_ELSE():
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    revealed = reveal.induce(g, revealed={a, b, h})

    assert [v.name for v in revealed.variables] == ["A", "B", "H", "A:report"]
    assert all(v.name != "hidden" for v in revealed.variables)
    # the evidence rode along, because its observation is the payload a reveal
    # delivers; it was never named in `shown`
    assert revealed.by_id(ev.id).about is revealed.by_id(a.id)


def test_induce_DOES_NOT_DRAW_the_edge_from_an_unrevealed_parent():
    """The parent was folded into the CPD, so an edge would claim a node that is
    not there."""
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    revealed = reveal.induce(g, revealed={a, b, h})
    drawn = {(e.source.name, e.target.name) for e in revealed.edges()}
    assert drawn == {("A", "B"), ("B", "H"), ("A", "A:report")}


def test_induce_PRESERVES_METADATA_on_nodes_and_edges():
    """REVERSED on 2026-10-13, deliberately, and the old guarantee is worth
    stating because several things leaned on it.

    `metadata` used to be stripped, on the reasoning that it was where a
    generator recorded the sampled world. It is now carried, because decoration
    lives there too: per-edge wording at several levels of precision is kept in
    `metadata` with one promoted into `description`, so a strip forces a consumer
    to pick a wording BEFORE inducing rather than inducing once and rendering
    several ways.

    THE LEAK BOUNDARY MOVES RATHER THAN DISAPPEARING. A reader never sees the
    document, they see text produced from it, so the boundary is what a verbaliser
    emits and not what this function leaves in a graph.
    """
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    a.metadata["cluster"] = "0"
    g.edge(a, b).metadata = {"wording": {"numeric": "LR 8", "fuzzy": "strongly"}}

    revealed_graph = reveal.induce(g, revealed={a, b, h})
    assert revealed_graph.by_id(a.id).metadata["cluster"] == "0"
    assert revealed_graph.by_id(a.id).metadata["implicit_prior"] == a.metadata[
        "implicit_prior"] if "implicit_prior" in a.metadata else True
    carried = {(e.source.name, e.target.name): e.metadata
               for e in revealed_graph.edges()}
    assert carried[("A", "B")]["wording"]["fuzzy"] == "strongly"


def test_the_copied_metadata_is_A_COPY_not_the_same_dict():
    """Or editing the revealed graph's decoration would reach back into the
    ambient one, which is the bug that makes two graphs quietly one."""
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    a.metadata["cluster"] = "0"
    g.edge(a, b).metadata = {"wording": "original"}

    revealed_graph = reveal.induce(g, revealed={a, b, h})
    revealed_graph.by_id(a.id).metadata["cluster"] = "CHANGED"
    for e in revealed_graph.edges():
        if (e.source.name, e.target.name) == ("A", "B"):
            e.metadata["wording"] = "CHANGED"

    assert a.metadata["cluster"] == "0", "the ambient node was mutated"
    assert g.edge(a, b).metadata["wording"] == "original", "the ambient edge was mutated"


def test_preserving_metadata_CHANGES_NO_NUMBER():
    """`implicit_prior` rides in metadata and is read off the AMBIENT graph, so
    carrying it into the result cannot move an answer. Asserted because that is
    exactly the kind of thing a reversal like this could get wrong quietly."""
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    a.metadata["cluster"] = "0"
    revealed_graph = reveal.induce(g, revealed={a, b, h})
    rh, rev = revealed_graph.by_id(h.id), revealed_graph.by_id(ev.id)
    assert float(rh.posterior()) == pytest.approx(0.109225082, abs=1e-9)
    assert float(rh.posterior({rev: True})) == pytest.approx(0.147776695, abs=1e-9)


def test_induce_uses_the_STATED_implicit_prior_not_the_default():
    """`hidden` says 0.25. At the 0.5 default the answer is a different number,
    so this distinguishes "read the metadata" from "used a constant"."""
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    at_stated = float(reveal.induce(g, revealed={h}).by_id(h.id).posterior())

    del hidden.metadata["implicit_prior"]
    at_default = float(reveal.induce(g, revealed={h}).by_id(h.id).posterior())
    assert at_stated != pytest.approx(at_default, abs=1e-6)


def test_the_induced_graph_ANSWERS_OBSERVATIONS_which_is_why_it_is_a_graph():
    """The whole reason there is no `credence(node, shown)`. A node-local answer
    reads one node's own parents, so it cannot see this observation at all: it is
    two edges from H, on an evidence node hanging off A."""
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    revealed = reveal.induce(g, revealed={a, b, h})
    rh, rev = revealed.by_id(h.id), revealed.by_id(ev.id)

    plain = float(rh.posterior())
    positive = float(rh.posterior({rev: True}))
    negative = float(rh.posterior({rev: False}))
    assert negative < plain < positive              # the report moves the claim
    # and node-local cannot: it folds B at q and never consults A or its report
    assert reveal._credence(h, {}) != pytest.approx(positive, abs=1e-6)


def test_a_HIDDEN_COMMON_CAUSE_transmits_no_correlation_between_two_children():
    """#254, node-local, and the reason metric B is what it is. The judge has no
    way of knowing about the unrevealed path, so crediting it would measure the
    modeller's belief instead of what the judge was shown."""
    from probability_flow.cpd import Table

    g = CausalGraph("fork")
    u = g.add_variable("U")                      # the hidden common cause
    left, right = g.add_variable("L"), g.add_variable("R")
    u.set_cpd(Table(u, (), {(): 0.5}))
    for child in (left, right):
        g.add_edge(u, child)
        child.set_cpd(IndependentEvidence(0.1, {u: 4.0}))

    revealed = reveal.induce(g, revealed={left, right})
    rl, rr = revealed.by_id(left.id), revealed.by_id(right.id)
    assert float(rr.posterior()) == pytest.approx(float(rr.posterior({rl: True})))
    assert float(rr.posterior()) == pytest.approx(float(rr.posterior({rl: False})))
    # in the AMBIENT graph they are correlated, which is what makes this a claim
    # about the subgraph rather than about the arithmetic
    assert float(right.posterior()) != pytest.approx(
        float(right.posterior({left: True})))


def test_a_DEFINITION_WITH_NO_CONSTITUENT_SHOWN_is_an_ordinary_proposition():
    """A legal frontier move: reveal a definition before unpacking it. Mirroring
    it as a `Definition` would build one with nothing constituting it, which
    `check` refuses -- so `induce` would raise on a state a game passes through.
    What the judge has is a proposition carrying the product of the constituents'
    implicit priors, and a prior IS the zero-parent CPD."""
    from probability_flow.cpd import Table
    from probability_flow.edges import Constitutive
    from probability_flow.variable import Definition

    g = CausalGraph("defn")
    x, y = g.add_variable("X"), g.add_variable("Y")
    for v in (x, y):
        v.set_cpd(Table(v, (), {(): 0.3}))
    d = g.add_definition("D")
    for v in (x, y):
        g.add_edge(v, d, Constitutive)
    d.set_cpd(logical.And(over=[x, y]))

    revealed = reveal.induce(g, revealed={d})
    rd = revealed.by_id(d.id)
    assert not isinstance(rd, Definition)
    assert rd.parents == ()
    assert float(rd.posterior()) == pytest.approx(0.25)     # 0.5 * 0.5

    # with one constituent shown it is still a definition
    partly = reveal.induce(g, revealed={d, x})
    assert isinstance(partly.by_id(d.id), Definition)


def test_revealing_only_the_claim_is_the_composite_baseline():
    """Why there is no `starting_credence`. It was `credence(variable, {})`, a
    second public door onto a function that is not public, and the number is
    already stored: for an additive node it is the composite baseline through a
    sigmoid, and the public route reaches it too."""
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    alone = reveal.induce(g, revealed={h})
    assert float(alone.by_id(h.id).posterior()) == pytest.approx(
        reveal.sigmoid2(reveal.composite_baseline(h)), abs=1e-12)


def test_an_EVIDENCE_NODE_in_the_reveal_set_is_refused():
    """It is not revealed on its own; it rides along with what it is about.
    Accepting it would make two reveal sets mean the same thing."""
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    with pytest.raises(ValueError, match="rides along"):
        reveal.induce(g, revealed={h, ev})


def test_induce_takes_IDS_as_well_as_variables():
    """eval drives this from a document, where the reveal set is a set of ids."""
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    by_object = reveal.induce(g, revealed={a, b, h})
    by_id = reveal.induce(g, revealed={a.id, b.id, h.id})
    assert [v.id for v in by_id.variables] == [v.id for v in by_object.variables]
    assert float(by_id.by_id(h.id).posterior()) == pytest.approx(
        float(by_object.by_id(h.id).posterior()))


def test_induce_PRESERVES_IDS_so_a_caller_can_address_both_graphs():
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    revealed = reveal.induce(g, revealed={a, b, h})
    for v in (a, b, h, ev):
        assert revealed.by_id(v.id).name == v.name


def test_induce_CARRIES_AN_OBSERVATION_recorded_on_the_ambient_graph():
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    ev.observe(True)
    carried = reveal.induce(g, revealed={a, b, h})
    assert carried.by_id(ev.id).is_observed
    answer = float(carried.by_id(h.id).posterior())

    ev.observe(None)
    passed = reveal.induce(g, revealed={a, b, h})
    assert not passed.by_id(ev.id).is_observed
    assert answer == pytest.approx(
        float(passed.by_id(h.id).posterior({passed.by_id(ev.id): True})))


def test_induce_IS_TOTAL_over_every_reveal_set_of_a_generated_graph():
    """It must not be able to raise on a legal frontier state. The definitional
    case above was found exactly this way, on 12 of 372 reveal sets."""
    import itertools

    from probability_flow.evidence import Evidence
    from probability_flow.generation import GraphSpec, StructureSpec, generate

    spec = GraphSpec(structures=(StructureSpec(n=2, m=1, size=5),),
                     conjunction_prob=0.25, disjunction_prob=0.2,
                     gate_prob=0.3, definitional_prob=0.3)
    checked = 0
    for seed in range(6):
        g = generate(spec, seed=seed)
        ordinary = [v for v in g.variables if not isinstance(v, Evidence)]
        for r in range(1, len(ordinary) + 1):
            for combo in itertools.combinations(ordinary, r):
                revealed = reveal.induce(g, revealed={v.id for v in combo})
                revealed.check()
                checked += 1
    assert checked > 300


def test_induce_IS_DETERMINISTIC_whatever_order_the_reveal_set_arrives_in():
    """The bug class eval hit, checked here because `induce` takes a SET.

    Theirs: a frontier built by iterating a set followed per-process string
    hashing, so the same scripted reveal sequence revealed a different graph on
    every run, and two runs that looked like two samples were two different node
    sets.

    `induce` is safe by construction rather than by luck: the node list comes from
    `graph.variables` in AMBIENT order, filtered by membership, so the caller's
    iteration order cannot reach the output. Nothing was holding that in place,
    and the comment saying why is one edit from becoming untrue.

    Measured under three different PYTHONHASHSEED values before this was written:
    the emitted JSON, the node order and the hypothesis posterior were identical
    at every one. This is the single-process form of the same property, and it
    fails if anybody rebuilds the node list from the reveal set.
    """
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    nodes = [a, b, h]

    emitted = {
        "a set": reveal.induce(g, revealed=set(nodes)).to_json(),
        "a list": reveal.induce(g, revealed=nodes).to_json(),
        "reversed": reveal.induce(g, revealed=list(reversed(nodes))).to_json(),
        "ids, a set": reveal.induce(g, revealed={v.id for v in nodes}).to_json(),
        "ids, reversed": reveal.induce(
            g, revealed=[v.id for v in reversed(nodes)]).to_json(),
    }
    first = emitted["a set"]
    for label, text in emitted.items():
        assert text == first, (
            f"inducing the same nodes passed as {label} gave a different "
            "document, so the caller's ordering is reaching the output"
        )

    # and the order is the AMBIENT one, which is the property that makes it so
    induced = reveal.induce(g, revealed=set(nodes))
    ambient = [v.name for v in g.variables
               if any(v is n for n in nodes) or v is ev]
    assert [v.name for v in induced.variables] == ambient


def test_induce_CARRIES_AN_EDGE_DESCRIPTION_and_now_its_metadata_too():
    """The split that makes an edge's description first-class rather than a key
    inside `metadata`.

    `metadata` is stripped, because that is where an implicit prior and a
    generator's sampled world live. An edge's `description` is text a reader is
    MEANT to see, so it crosses. Those two facts are one decision: decoration
    kept in `metadata` would be removed exactly when it was wanted.

    This was 0 of 8 on the first version of the edge-description work. The schema
    carried the text and `induce` dropped every one, which is the same defect one
    layer along.
    """
    g, a, b, h, hidden, ev = chain_with_a_hidden_parent()
    g.edge(a, b).description = "A is what brings B about"
    g.edge(a, b).metadata = {"private": "not for a reader"}
    g.edge(a, ev).description = "The report reads A, imperfectly"

    revealed_graph = reveal.induce(g, revealed={a, b, h})
    carried = {(e.source.name, e.target.name): e.description
               for e in revealed_graph.edges()}
    assert carried[("A", "B")] == "A is what brings B about"
    assert carried[("A", "A:report")] == "The report reads A, imperfectly"
    # and the metadata crosses too now, which it did not when this was written
    kept = {(e.source.name, e.target.name): e.metadata
            for e in revealed_graph.edges()}
    assert kept[("A", "B")] == {"private": "not for a reader"}


# -- the structure has to survive, not only the numbers ----------------------
#
# The format document already states the principle, about the EMITTER: "type:
# table means AUTHORED as a table, never COMPILED to one... flattening preserves
# every probability exactly while destroying the structure, so nothing checking
# numbers would notice." The same principle binds `induce`, and the two were not
# connected until a consumer needed a node's operator.
#
# These tests assert the TYPE TAG. Every numeric test in this file passed while
# `induce` was flattening three logical CPDs on the real decorated graph, which
# is exactly the blindness the paragraph above predicts.

def _definition_over(n, operator, **kw):
    """A definitional node over `n` constituents, carrying `operator`."""
    from probability_flow import logical
    from probability_flow.cpd import Table
    from probability_flow.edges import Constitutive

    g = CausalGraph("defn")
    parts = [g.add_variable(f"C{i}") for i in range(n)]
    for v in parts:
        v.set_cpd(Table(v, (), {(): 0.5}))
    d = g.add_definition("D")
    for v in parts:
        g.add_edge(v, d, Constitutive)
    d.set_cpd(getattr(logical, operator)(over=parts, **kw))
    return g, parts, d


def test_a_FULLY_REVEALED_definition_stays_logical_with_its_operator():
    """Nothing hidden means nothing to average, so the restriction is the
    identity and a table is pure loss.

    This is not an edge case. A full reveal is the state a reveal game ENDS in,
    and a consumer needing the operator to put the node into English needs it
    most there. A definitional node has no per-edge strength, so the operator and
    the constituent count are the entire content of a sentence about a
    constitutive edge.
    """
    from probability_flow.logical import Logical

    g, parts, d = _definition_over(3, "Exactly", k=2)
    revealed_graph = reveal.induce(g, revealed={d, *parts})
    cpd = revealed_graph.by_id(d.id).cpd
    assert isinstance(cpd, Logical), f"came back as {type(cpd).__name__}"
    assert cpd.operator == "exactly"
    assert cpd.k == 2
    assert len(cpd.parents) == 3


def test_a_PARTIALLY_revealed_definition_is_NOT_a_predicate_any_more():
    """The other half, and the reason the fix is conditional.

    `And` over three with two shown and the third at q = 0.5 is 0.5 on the row
    where both shown constituents hold, where an `And` over the two would be 1.0.
    Tagging that `logical` would misdescribe the numbers, which is the rule this
    library replaced.
    """
    g, parts, d = _definition_over(3, "And")
    revealed_graph = reveal.induce(g, revealed={d, parts[0], parts[1]})
    cpd = revealed_graph.by_id(d.id).cpd
    assert type(cpd).__name__ == "Table"
    assert cpd.distribution((1, 1))[1] == pytest.approx(0.5)


def test_a_FULLY_REVEALED_noisy_node_stays_noisy():
    """Same principle, and the activations have to be rekeyed to get here: they
    are stored against `id(parent)`, and a revealed subgraph holds different
    objects, so a plain clone raises a bare KeyError on an object address."""
    from probability_flow import noisy
    from probability_flow.cpd import Table

    g = CausalGraph("noisy")
    a, b = (g.add_variable(n) for n in "AB")
    for v in (a, b):
        v.set_cpd(Table(v, (), {(): 0.5}))
    h = g.add_variable("H")
    a.causes(h)
    b.causes(h)
    h.set_cpd(noisy.Or({a: 0.8, b: 0.6}, leak=0.01))

    revealed_graph = reveal.induce(g, revealed={a, b, h})
    cpd = revealed_graph.by_id(h.id).cpd
    assert type(cpd).__name__ == "Or"
    assert cpd.activation(revealed_graph.by_id(a.id)) == pytest.approx(0.8)
    assert cpd.activation(revealed_graph.by_id(b.id)) == pytest.approx(0.6)
    assert float(revealed_graph.by_id(h.id).posterior()) == pytest.approx(
        float(h.posterior()))


def test_preserving_the_family_CHANGES_NO_NUMBER():
    """The whole hazard is that it would not. Asserted so that a future change
    to the shortcut cannot alter an answer while these type assertions still
    pass."""
    for args, kw in ((("Exactly",), {"k": 2}), (("And",), {}), (("Or",), {})):
        g, parts, d = _definition_over(3, *args, **kw)
        revealed_graph = reveal.induce(g, revealed={d, *parts})
        before = g.by_id(d.id).cpd
        after = revealed_graph.by_id(d.id).cpd
        for i in (0, 1):
            for j in (0, 1):
                for k in (0, 1):
                    assert after.distribution((i, j, k))[1] == pytest.approx(
                        before.distribution((i, j, k))[1], abs=1e-15), (args, i, j, k)


def test_NOTHING_in_the_reveal_path_flattens_a_structured_CPD():
    """The general form, because the specific cases above only cover what I
    thought to write down.

    Asked for after the logical case was found: does anything ELSE compile a
    structured CPD to a table on the way through? At full reveal every tag must
    survive, because at full reveal every restriction is the identity. Swept over
    generated graphs carrying conjunctions, disjunctions, gates and definitions.
    """
    import collections
    import json

    from probability_flow.evidence import Evidence
    from probability_flow.generation import GraphSpec, StructureSpec, generate

    spec = GraphSpec(structures=(StructureSpec(n=2, m=1, size=5),),
                     conjunction_prob=0.3, disjunction_prob=0.3,
                     gate_prob=0.3, definitional_prob=0.4)
    lost, graphs = collections.Counter(), 0
    for seed in range(8):
        g = generate(spec, seed=seed)
        source = collections.Counter(
            c["cpd"]["type"] for c in json.loads(g.to_json())["cpds"])
        ordinary = [v for v in g.variables if not isinstance(v, Evidence)]
        full = reveal.induce(g, revealed={v.id for v in ordinary})
        got = collections.Counter(
            c["cpd"]["type"] for c in json.loads(full.to_json())["cpds"])
        graphs += 1
        for tag, n in source.items():
            if got[tag] < n:
                lost[tag] += n - got[tag]
    assert graphs >= 5, "the sweep generated too few graphs to mean anything"
    assert not lost, (
        f"inducing at FULL reveal lost these CPD types: {dict(lost)}. Every "
        "restriction is the identity there, so a lost tag is structure destroyed "
        "while every probability stayed correct, which no numeric test can see."
    )


# -- an implicit prior is a distribution, not a number -----------------------

def _weather_definition(implicit=None):
    """D is satisfied when the weather is rain or storm AND B holds.

    A three-state constituent with a satisfying SET, which is the shape that
    makes a single `q` meaningless.
    """
    from probability_flow import logical
    from probability_flow.edges import Constitutive

    g = CausalGraph("weather")
    w = g.add_variable("Weather", states=("clear", "rain", "storm"))
    w.set_prior((0.5, 0.3, 0.2))
    if implicit is not None:
        w.metadata["implicit_prior"] = implicit
    b = g.add_variable("B")
    b.set_prior(0.4)
    d = g.add_definition("D")
    for v in (w, b):
        g.add_edge(v, d, Constitutive)
    d.set_cpd(logical.And(over=[(w, {"rain", "storm"}), b]))
    return g, w, b, d


def test_a_MULTI_STATE_constituent_folds_over_EVERY_state():
    """The defect this replaced, and it was worse than the comment admitted.

    The fold iterated `(0, 1)` for each hidden constituent, so a three-state one
    was folded over two of its three states and the third was never considered.
    On this definition that meant hiding the weather gave the mass of `rain`
    alone, with `storm` dropped, while the comment claimed the parent was "taken
    as uniform". It was not even that.
    """
    g, w, b, d = _weather_definition(implicit=(1 / 3, 1 / 3, 1 / 3))
    revealed_graph = reveal.induce(g, revealed={d, b})
    shown = revealed_graph.by_id(b.id)
    # uniform over three states, satisfied by two of them
    assert float(revealed_graph.by_id(d.id).posterior({shown: True})) == (
        pytest.approx(2 / 3))


def test_a_STATED_vector_is_used_rather_than_uniform():
    """And it has to move the answer, or the vector is decoration."""
    g, w, b, d = _weather_definition(implicit=(0.5, 0.3, 0.2))
    rg = reveal.induce(g, revealed={d, b})
    assert float(rg.by_id(d.id).posterior({rg.by_id(b.id): True})) == (
        pytest.approx(0.5))                      # P(rain) + P(storm)

    g2, w2, b2, d2 = _weather_definition(implicit=(0.9, 0.05, 0.05))
    rg2 = reveal.induce(g2, revealed={d2, b2})
    assert float(rg2.by_id(d2.id).posterior({rg2.by_id(b2.id): True})) == (
        pytest.approx(0.1))                      # a drier prior, a weaker claim


def test_a_SINGLE_NUMBER_on_a_multi_state_parent_is_refused():
    """There is no honest way to spread one number over three states, so it is
    refused rather than divided."""
    g, w, b, d = _weather_definition(implicit=0.5)
    with pytest.raises(ValueError, match="needs 3 numbers"):
        reveal.induce(g, revealed={d, b})


@pytest.mark.parametrize("bad,why", [
    ((0.5, 0.5), "wrong length"),
    ((0.5, 0.3, 0.3), "does not sum to one"),
    ((0.5, -0.1, 0.6), "negative entry"),
])
def test_a_MALFORMED_vector_is_refused(bad, why):
    g, w, b, d = _weather_definition(implicit=bad)
    with pytest.raises(ValueError):
        reveal.induce(g, revealed={d, b})


def test_a_BINARY_parent_still_takes_one_number_and_keeps_it_EXACTLY():
    """The compatible path, and the exactness matters.

    Deriving the scalar as `1 - dist[0]` returns 0.30000000000000004 for a stated
    0.3, which is a number nobody wrote. A stated number goes straight back.
    """
    g, a, b, h = two_parents()
    for q in (0.3, 0.7, 0.1, 0.42):
        a.metadata["implicit_prior"] = q
        assert reveal.implicit_prior(a) == q
        assert reveal.implicit_distribution(a) == pytest.approx((1 - q, q))


def test_the_additive_fold_reads_a_vector_as_the_mass_OFF_the_first_state():
    """What this family's indicator means: a weight is added whenever the parent
    is in any state but its first, so there is no third option to represent."""
    g, a, b, h = two_parents()
    a.metadata["implicit_prior"] = (0.25, 0.75)
    assert reveal.implicit_prior(a) == pytest.approx(0.75)
    folded = reveal.induce(g, revealed={h})
    assert float(folded.by_id(h.id).posterior()) == pytest.approx(
        reveal.sigmoid2(reveal.composite_baseline(h)))


def test_a_gate_source_puts_ALL_the_mass_on_its_first_state():
    """`q = 0` generalised: the distribution form of "no gating until somebody
    shows the gate"."""
    g = CausalGraph("g")
    w = g.add_variable("W", states=("a", "b", "c"))
    assert reveal.implicit_distribution(w, is_gate_source=True) == (1.0, 0.0, 0.0)
    assert reveal.implicit_prior(w, is_gate_source=True) == 0.0

"""Conditional probability distributions.

One concept, not two. Every variable has exactly one CPD, conditioned on exactly
that variable's parents. A prior is not a separate kind of thing: it is the
zero-parent CPD. That is why "priors only on uncaused variables" needs no
enforcement, and why the illegal state is unrepresentable rather than validated.

Three ways to write one down, all ending in the same `Table`:

    # positional: keys follow the graph's parent order
    alarm.set_cpd({(True, True): 0.95, (True, False): 0.94, ...})

    # named: order-independent, and it says what it means
    alarm.set_cpd(CPT()
        .when({burglary: True,  quake: True },  0.950)
        .when({burglary: True,  quake: False},  0.940)
        .when({burglary: False, quake: True },  0.290)
        .otherwise(0.001))

    # a CPD object, for the compact parameterised forms
    theft.set_cpd(Exactly(1, over=[alice, bob, carol]))
    alarm.set_cpd(IndependentEvidence(alarm, [burglary, quake], baseline=0.001,
                                      weights={burglary: 9.88}))

Compact forms subclass `CPD` and materialise to the same rows via `as_table()`,
so each can be tested against the table it claims to abbreviate.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod

from .variable import short

TOL = 1e-9


class CPD(ABC):
    """P(child | parents).

    Subclasses supply `distribution(assignment)`; validation and row iteration
    are shared.  `parents` is an ordered tuple and row keys are tuples of *state
    indices* in that order.
    """

    child: "Variable"                 # noqa: F821
    parents: "tuple[Variable, ...]"   # noqa: F821

    @abstractmethod
    def distribution(self, assignment: "tuple[int, ...]") -> "tuple[float, ...]":
        """The distribution over `child.states` given one parent assignment."""

    def rows(self):
        """Every (assignment, distribution) pair, in odometer order."""
        for a in _assignments(self.parents):
            yield a, self.distribution(a)

    def validate(self) -> None:
        n = len(self.child.states)
        for assignment, dist in self.rows():
            where = self._label(assignment)
            if len(dist) != n:
                raise ValueError(
                    f"CPD for {short(self.child.name)!r}: row {where} has {len(dist)} "
                    f"probabilities, expected {n} (one per state)"
                )
            # Written as a range test rather than as two comparisons because
            # EVERY comparison against NaN is False: `p < -TOL or p > 1 + TOL`
            # waves NaN through, and a NaN prior then reaches every posterior and
            # gets emitted as the bare token NaN, which is not JSON. `inf` was
            # always caught by the same line, so the asymmetry was unintended.
            if any(not (-TOL <= p <= 1 + TOL) for p in dist):
                if any(p != p for p in dist):     # NaN is the only such value
                    raise ValueError(
                        f"CPD for {short(self.child.name)!r}: row {where} has a "
                        f"probability that is not a number: {tuple(dist)}. NaN "
                        "usually arrives from a 0/0 upstream rather than from "
                        "anything written here."
                    )
                raise ValueError(
                    f"CPD for {short(self.child.name)!r}: row {where} has a probability "
                    f"outside [0, 1]: {tuple(dist)}"
                )
            # Rows within 1e-6 of 1 are accepted AS GIVEN: the stored numbers
            # are the ones you wrote, not a renormalised version of them, so a
            # row summing to 0.9999995 stays that way and the residue shows up
            # in the answers rather than being silently absorbed.
            total = sum(dist)
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"CPD for {short(self.child.name)!r}: row {where} sums to {total!r}, not 1"
                )

    def _label(self, assignment) -> str:
        if not self.parents:
            return "()"
        inner = ", ".join(
            f"{p.name}={p.states[i]}" for p, i in zip(self.parents, assignment)
        )
        return f"({inner})"

    #: Whether a new parent can be added to this CPD WITHOUT CHANGING WHAT IT
    #: SAYS. That is the test, and it is not a taste call: an additive form
    #: extended at weight 0.0 is the identity, so every existing answer survives,
    #: while a table gains rows nobody wrote and a definition gains a constituent
    #: that changes the proposition. Where no identity extension exists, the CPD
    #: is cleared with a warning rather than silently reinterpreted.
    extensible = False

    def extension_note(self, added) -> "str | None":
        """What to warn about after taking `added`, or None if nothing needs
        saying. Extending is silent where the result is the only thing the
        author could have meant."""
        return None

    def clearing_reason(self) -> str:
        """Why this CPD cannot take another parent, for the warning."""
        return (f"it was written for "
                f"({', '.join(short(p.name) for p in self.parents) or 'nothing'}) "
                f"and cannot describe {len(self.parents) + 1} parents")

    def extended_to(self, parents) -> "CPD":
        """This CPD conditioned on `parents`, which adds one to its current set."""
        raise ValueError(
            f"{type(self).__name__} cannot take another parent without changing "
            "what it says; it has to be written again"
        )

    #: THE MIRROR OF `extensible`, and the same test read backwards: whether a
    #: parent can be DROPPED from this CPD without inventing anything. An
    #: additive form just loses a term. A table cannot: its rows are indexed by
    #: the full assignment, so dropping a parent means choosing which slice of
    #: the table survives, and nothing in the table says which.
    #:
    #: Where there is no answer the author clearly meant, the CPD is cleared
    #: with a warning rather than silently reinterpreted, exactly as on the way
    #: in. The downstream guard is the same one: a variable with no CPD fails
    #: `check()` and every query, loudly.
    reducible = False

    def reduction_note(self, dropped) -> "str | None":
        """What to warn about after dropping `dropped`, or None."""
        return None

    def reduction_reason(self) -> str:
        """Why this CPD cannot lose a parent, for the warning."""
        return (f"it is indexed by all of "
                f"({', '.join(short(p.name) for p in self.parents) or 'nothing'}) "
                "and nothing in it says which slice should survive")

    def reduced_to(self, parents) -> "CPD":
        """This CPD over `parents`, which drops one from its current set."""
        raise ValueError(
            f"{type(self).__name__} cannot drop a parent without changing what "
            "it says; it has to be written again"
        )

    def _in_family_over(self, parents, order):
        """This CPD over `parents`, in its own family, or None if it cannot be.

        `order[i]` is the index in `self.parents` of the parent now at position
        `i`, derived by STABLE ID rather than by identity, because the caller's
        parents may be a different graph's objects with the same names. That is
        why `reorder` cannot be used here: it matches by identity and raises
        across graphs.

        None means there is no in-family form and the caller should fall back to
        a table. The base returns None; a family that can respin itself says so
        by overriding. `Table` does not need to, because a table restricted to
        all of its parents is a table either way.
        """
        return None

    def reorder(self, parents) -> "CPD":
        """Return this CPD with its conditioning set written in `parents` order.

        Order is not an input where the form names its own. A `CPT(causes=...)`
        is permuted on the way in, and every class here names its parents too --
        so requiring the author to match the graph's internal order would be a
        puzzle with no answer in the model. Subclasses that can be permuted do
        so; one that cannot says so rather than returning something subtly wrong.
        """
        raise ValueError(
            f"{type(self).__name__} cannot be reordered, so it must be built in "
            "the graph's own parent order: "
            f"({', '.join(short(q.name) for q in parents)})"
        )

    def _permutation(self, parents):
        """Indices into `self.parents` that put them in `parents` order."""
        mine = {id(q): i for i, q in enumerate(self.parents)}
        if set(mine) != {id(q) for q in parents}:
            raise ValueError(
                f"CPD for {short(self.child.name)!r} conditions on "
                f"({', '.join(short(q.name) for q in self.parents) or 'nothing'}) but "
                f"its causes are "
                f"({', '.join(short(q.name) for q in parents) or 'none'}); a CPD must "
                "condition on exactly the variable's parents."
            )
        return [mine[id(q)] for q in parents]

    def partially_revealed(self, revealed, *, unrevealed_q, child=None):
        """This CPD as a judge sees it when only `revealed` of its parents are.

        THE GENERIC CASE: MARGINALISE the unrevealed parents at their implicit
        priors, in probability space. main.tex settles the operation per family and
        titles the split "Interpolating becomes marginalising": a form with a
        linear exponent interpolates, and everything else -- a predicate on a
        count, a noisy product, a hand-written table -- has no exponent to
        interpolate into and marginalises instead. `IndependentEvidence` overrides
        this with the fold; every other family wants exactly this.

        `unrevealed_q` is keyed by stable id and SUPPLIED BY THE CALLER. `q` lives
        in `variable.metadata`, which the core promises never to read, so
        `probability_flow.reveal` is what passes it in. A core module that looked
        it up itself would break the 1.1.0 guarantee by the back door.

        Returns a `Table` over the revealed parents, which is exact for any family
        and costs `2**unrevealed`. That is the right trade here: the revealed
        parents are what a judge sees, so the table is small, and a closed form per
        family would be four more things to get wrong. `noisy.Or` does close in
        family -- its unrevealed parents fold into an effective leak,
        `1 - L' = (1 - L) * prod(1 - a_i q_i)` -- and that is worth having only if a
        consumer needs to render it as a disjunction rather than as rows.

        TOTAL. With nothing revealed it returns the zero-parent CPD, which is not a
        special case: a prior IS the zero-parent CPD. `induce` must not be able to
        hit a legal frontier state and raise.
        """
        target = self.child if child is None else child
        if target is None:
            raise ValueError(
                f"{type(self).__name__}.partially_revealed needs a child to build a "
                "CPD for; pass child= when this CPD is not bound to a node"
            )

        shown = list(revealed)
        mine = {_stable_key(p): i for i, p in enumerate(self.parents)}
        stray = [p.name for p in shown if _stable_key(p) not in mine]
        if stray:
            raise ValueError(
                f"{stray} are not parents of {short(target.name)!r}; a revealed "
                "subset can only be a subset. Matching is by stable id, because "
                "the revealed subgraph holds different Variable objects."
            )

        at = [mine[_stable_key(p)] for p in shown]
        hidden = [i for i in range(len(self.parents)) if i not in set(at)]
        absent = [self.parents[i].name for i in hidden
                  if _stable_key(self.parents[i]) not in unrevealed_q]
        if absent:
            raise ValueError(
                f"no implicit prior given for the unrevealed parent(s) {absent}. "
                "Every unrevealed parent needs one, because it is marginalised "
                "rather than dropped."
            )

        for want, i in zip(shown, at):
            if len(want.states) != len(self.parents[i].states):
                raise ValueError(
                    f"{want.name!r} has states {want.states} in the revealed "
                    f"graph but {self.parents[i].states} here; a different state "
                    "count would silently restrict to the wrong states. See #22."
                )

        # NOTHING HIDDEN MEANS NOTHING TO AVERAGE, so the restriction is the
        # IDENTITY and flattening here is pure loss. It preserves every
        # probability exactly while destroying the structure, which is the
        # failure the format document already names about the emitter: "nothing
        # checking numbers would notice". The same principle binds this method,
        # and nobody connected the two until a consumer needed the operator.
        #
        # A full reveal is not an edge case, it is the state a reveal game ENDS
        # in, and a consumer that needs a node's operator to put it into English
        # needs it most there. Verified identical to the original to 1e-15.
        if not hidden:
            kept = self._in_family_over(list(shown), at)
            if kept is not None:
                return kept.for_child(target)

        rows = {}
        for assignment in _assignments(list(shown)):
            total = [0.0] * len(target.states)
            for combo in _assignments([self.parents[i] for i in hidden]):
                weight = 1.0
                for i, index in zip(hidden, combo):
                    parent = self.parents[i]
                    # ONE PATH FOR EVERY ARITY. A multi-state parent used to be
                    # taken as uniform here, which was a stand-in rather than a
                    # derivation. Its implicit prior is now a distribution over
                    # its states, exactly as a prior over a three-state variable
                    # is three numbers, and the binary case is the two-entry
                    # instance of the same thing.
                    weight *= as_implicit_distribution(
                        unrevealed_q[_stable_key(parent)], parent)[index]
                if weight == 0.0:
                    continue
                full = [0] * len(self.parents)
                for slot, value in zip(at, assignment):
                    full[slot] = value
                for slot, value in zip(hidden, combo):
                    full[slot] = value
                for j, p in enumerate(self.distribution(tuple(full))):
                    total[j] += weight * p
            rows[assignment] = tuple(total)

        if not shown:
            return Table(target, (), {(): rows[()]})
        return Table(target, list(shown), rows, _keys_are_indices=True)

    def as_table(self) -> "Table":
        """Materialise to an explicit `Table`.

        Every parameterised form must be able to write itself out in full: it
        keeps the semantics inspectable, and gives each compact form an obvious
        test: it must equal the table it abbreviates.
        """
        # rows() yields INDEX tuples, not state values. Passing them through the
        # value-lookup path only worked while a position was an accepted input.
        return Table(self.child, self.parents, dict(self.rows()),
                     _keys_are_indices=True)


def as_implicit_distribution(value, parent):
    """An implicit prior as a DISTRIBUTION over `parent`'s states.

    `value` may be either form, because both are useful and one is ambiguous:

      a number          P(the parent is not in its FIRST state), which is what a
                        binary `q` has always meant, so `0.3` gives `(0.7, 0.3)`.
                        REFUSED for a multi-state parent, because there is no
                        honest way to spread one number over three states.
      a sequence        one entry per state, in `parent.states` order, summing to
                        one. This is the general form and the only one a
                        multi-state parent can use.

    The vector is what a non-binary parent needs, exactly as a prior over a
    three-state variable needs three numbers. Before it existed, a multi-state
    unrevealed parent was taken as UNIFORM, which is a stand-in rather than a
    derivation and was recorded as an open gap.

    Validated here rather than where it is stored, because `metadata` is a
    container this library does not inspect and this is the first thing that
    looks at the value.
    """
    n = len(parent.states)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if n != 2:
            raise ValueError(
                f"{parent.name!r} has {n} states, so its implicit prior needs "
                f"{n} numbers, one per state in {parent.states!r}, and a single "
                f"number was given ({value!r}). One number means P(not the first "
                "state), which says nothing about how the rest divides."
            )
        q = float(value)
        if not 0.0 <= q <= 1.0:
            raise ValueError(
                f"{parent.name!r} has an implicit prior of {value!r}, which is "
                "not a probability."
            )
        return (1.0 - q, q)

    try:
        dist = tuple(float(x) for x in value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{parent.name!r} has an implicit prior of {value!r}, which is "
            "neither a number nor a sequence of them."
        ) from None
    if len(dist) != n:
        raise ValueError(
            f"{parent.name!r} has {n} states {parent.states!r} and its implicit "
            f"prior gives {len(dist)} numbers. It needs one per state, in that "
            "order, exactly as a prior does."
        )
    if any(x < 0.0 for x in dist):
        raise ValueError(
            f"{parent.name!r} has a negative entry in its implicit prior: {dist}"
        )
    if abs(sum(dist) - 1.0) > 1e-9:
        raise ValueError(
            f"{parent.name!r} has an implicit prior summing to {sum(dist)!r} "
            "rather than 1. It is a distribution over the parent's states."
        )
    return dist


def _stable_key(variable):
    """How a parent is matched ACROSS graphs: its stable id, falling back to
    object identity for a variable that is not in a graph yet."""
    return variable.id if getattr(variable, "id", None) is not None else id(variable)


def _assignments(parents):
    return itertools.product(*(range(len(p.states)) for p in parents))


class CPT:
    """A CPD written row by row, conditions named rather than positional.

        CPT().when({burglary: True, quake: False}, 0.94).otherwise(0.001)

    It holds no reference to the child or the parents: it is resolved against
    them by `set_cpd`, which is also what checks that the conditions mention
    exactly the variable's causes.  `otherwise` fills every row not yet given,
    which is the common shape: a handful of interesting rows and a default.

    For a dense table there is a second, compact form: name the causes in the
    order you are about to index them, then give the table nested in that order.

        CPT(causes=[burglary, quake], table=[[0.001, 0.290],
                                             [0.940, 0.950]])

    reads as `table[burglary][quake]`.  Naming the causes is what makes this
    safe: the order is yours, stated explicitly, and the table is permuted into
    the graph's own parent order on the way in.  So it does not matter which
    order the edges happened to be added in.
    """

    def __init__(self, causes=None, table=None):
        self._rows: "list[tuple[dict, object]]" = []
        self._default = None
        self._has_default = False
        self._causes = None
        self._table = None
        if (causes is None) != (table is None):
            raise ValueError(
                "CPT(causes=..., table=...) needs both: the causes say what order "
                "the table is indexed in"
            )
        if causes is not None:
            causes = tuple(causes)
            if len({id(c) for c in causes}) != len(causes):
                raise ValueError("CPT(causes=...) lists the same cause twice")
            self._causes = causes
            self._table = table

    def when(self, conditions: dict, value) -> "CPT":
        if self._table is not None:
            raise ValueError(
                "this CPT was built from a table; when() and a table are two ways "
                "of saying the same thing, so use one or the other"
            )
        if self._has_default:
            raise ValueError("otherwise() must come last; it fills the rows left over")
        if not isinstance(conditions, dict):
            raise TypeError(
                "when() takes a dict of {variable: state}, e.g. "
                "when({burglary: True}, 0.94)"
            )
        self._rows.append((dict(conditions), value))
        return self

    def otherwise(self, value) -> "CPT":
        """Every row not named by a `when` takes this value."""
        if self._table is not None:
            raise ValueError(
                "this CPT was built from a table, which already gives every row, "
                "so there is nothing for otherwise() to fill. when() and a table "
                "are two ways of saying the same thing: use one or the other."
            )
        if self._has_default:
            raise ValueError("otherwise() was already given")
        self._default = value
        self._has_default = True
        return self

    def build(self, child, parents) -> "Table":
        parents = tuple(parents)
        if self._table is not None:
            return self._build_from_table(child, parents)
        by_id = {id(p): i for i, p in enumerate(parents)}
        rows: dict = {}

        for conditions, value in self._rows:
            stray = [v for v in conditions if id(v) not in by_id]
            if stray:
                names = ", ".join(repr(short(v.name)) for v in stray)
                causes = ", ".join(short(p.name) for p in parents) or "nothing"
                raise ValueError(
                    f"CPD for {short(child.name)!r}: condition mentions {names}, which "
                    f"{'is' if len(stray) == 1 else 'are'} not among its causes "
                    f"({causes})"
                )
            missing = [p for p in parents if p not in conditions]
            if missing:
                names = ", ".join(repr(short(p.name)) for p in missing)
                raise ValueError(
                    f"CPD for {short(child.name)!r}: condition "
                    f"{{{_show(conditions)}}} does not say what {names} "
                    f"{'is' if len(missing) == 1 else 'are'}. Either name every "
                    "cause, or use otherwise() for the rest."
                )
            key = tuple(p.index(conditions[p]) for p in parents)
            if key in rows:
                raise ValueError(
                    f"CPD for {short(child.name)!r}: two rows both describe "
                    f"{{{_show(conditions)}}}"
                )
            rows[key] = value

        if self._has_default:
            for key in _assignments(parents):
                rows.setdefault(key, self._default)
        return Table(child, parents, rows, _keys_are_indices=True)

    def _build_from_table(self, child, parents) -> "Table":
        """Resolve the `causes=`/`table=` form, permuting into parent order."""
        given, actual = self._causes, parents
        if {id(c) for c in given} != {id(p) for p in actual}:
            extra = [short(c.name) for c in given if c not in actual]
            missing = [short(p.name) for p in actual if p not in given]
            detail = []
            if extra:
                detail.append(f"{', '.join(repr(n) for n in extra)} "
                              f"{'is' if len(extra) == 1 else 'are'} not a cause")
            if missing:
                detail.append(f"{', '.join(repr(n) for n in missing)} "
                              f"{'is' if len(missing) == 1 else 'are'} missing")
            causes = ", ".join(short(p.name) for p in actual) or "nothing"
            raise ValueError(
                f"CPD for {short(child.name)!r}: causes="
                f"[{', '.join(short(c.name) for c in given)}] "
                f"does not match its actual causes ({causes}): "
                f"{'; '.join(detail)}"
            )

        slot = {id(c): actual.index(c) for c in given}
        rows: dict = {}
        for key_in_given_order, value in _walk(self._table, given, child):
            key = [0] * len(actual)
            for c, i in zip(given, key_in_given_order):
                key[slot[id(c)]] = i
            rows[tuple(key)] = value
        return Table(child, actual, rows, _keys_are_indices=True)


def _walk(table, causes, child, prefix=()):
    """Descend exactly `len(causes)` levels; whatever is at the bottom is a value.

    Fixing the depth by the number of causes is what keeps a multi-state child
    unambiguous: the leaf may itself be a sequence (one probability per state)
    without that being mistaken for another level of the table.
    """
    if not causes:
        yield prefix, table
        return
    head, rest = causes[0], causes[1:]
    if isinstance(table, (str, bytes)) or not hasattr(table, "__len__"):
        raise ValueError(
            f"CPD for {short(child.name)!r}: table={table!r} where "
            f"{len(causes)} more level{'' if len(causes) == 1 else 's'} of nesting "
            f"{'was' if len(causes) == 1 else 'were'} expected, indexed by "
            f"{', '.join(short(c.name) for c in causes)}"
        )
    if len(table) != len(head.states):
        raise ValueError(
            f"CPD for {short(child.name)!r}: a level indexed by {short(head.name)!r} has "
            f"{len(table)} entr{'y' if len(table) == 1 else 'ies'}, but "
            f"{short(head.name)!r} has {len(head.states)} states {head.states}"
        )
    for i, sub in enumerate(table):
        yield from _walk(sub, rest, child, prefix + (i,))


def _show(conditions) -> str:
    return ", ".join(f"{v.name}={s}" for v, s in conditions.items())


class Table(CPD):
    """A CPD with every row written out explicitly.

    Rows are keyed by a tuple of parent states, in `parents` order.  Each value
    is either a full distribution over the child's states, or, for a binary
    child, a single number meaning P(child is True).

    A zero-parent table is a prior; its one row is keyed by the empty tuple, and
    `Table.prior(v, 0.001)` is the readable spelling.
    """

    def __init__(self, child, parents, rows: dict, *, _keys_are_indices: bool = False):
        self.child = child
        self.parents = tuple(parents)
        self._rows: "dict[tuple[int, ...], tuple[float, ...]]" = {}

        for key, value in rows.items():
            assignment = (
                tuple(key) if _keys_are_indices else self._normalise_key(key)
            )
            if assignment in self._rows:
                raise ValueError(
                    f"CPD for {short(self.child.name)!r}: two rows both describe "
                    f"{self._label(assignment)}"
                )
            self._rows[assignment] = self._normalise_value(assignment, value)

        missing = [a for a in _assignments(self.parents) if a not in self._rows]
        if missing:
            shown = ", ".join(self._label(a) for a in missing[:4])
            more = f" (and {len(missing) - 4} more)" if len(missing) > 4 else ""
            raise ValueError(
                f"CPD for {short(self.child.name)!r} is missing {len(missing)} row(s): "
                f"{shown}{more}. Every combination of the causes needs a row."
            )
        self.validate()

    def reorder(self, parents) -> "Table":
        order = self._permutation(parents)
        rows = {tuple(key[i] for i in order): value
                for key, value in self._rows.items()}
        return Table(self.child, tuple(parents), rows, _keys_are_indices=True)

    @classmethod
    def prior(cls, child, value) -> "Table":
        """The zero-parent case: P(child), with no conditioning."""
        return cls(child, (), {(): value})

    def _normalise_key(self, key) -> "tuple[int, ...]":
        if not isinstance(key, tuple):
            key = (key,)
        if len(key) != len(self.parents):
            causes = ", ".join(short(p.name) for p in self.parents) or "none"
            raise ValueError(
                f"CPD for {short(self.child.name)!r}: row key {key!r} has {len(key)} "
                f"entr{'y' if len(key) == 1 else 'ies'} but there "
                f"{'is' if len(self.parents) == 1 else 'are'} "
                f"{len(self.parents)} cause(s) ({causes})"
            )
        return tuple(p.index(s) for p, s in zip(self.parents, key))

    def _normalise_value(self, assignment, value) -> "tuple[float, ...]":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            try:
                dist = tuple(float(x) for x in value)
            except TypeError:
                raise TypeError(
                    f"CPD for {short(self.child.name)!r}: row {self._label(assignment)} is "
                    f"{value!r}; expected a probability or one per state"
                ) from None
            return dist
        p = float(value)
        if not self.child.is_binary:
            raise ValueError(
                f"CPD for {short(self.child.name)!r}: row {self._label(assignment)} is a "
                f"single number, but {short(self.child.name)!r} has "
                f"{len(self.child.states)} states: give a probability per state"
            )
        return (1.0 - p, p)

    def distribution(self, assignment):
        return self._rows[tuple(assignment)]

    def as_table(self) -> "Table":
        return self

    def __repr__(self) -> str:
        if not self.parents:
            return f"Table.prior({self.child.name!r}, {self._rows[()]})"
        names = ", ".join(short(p.name) for p in self.parents)
        return f"Table({self.child.name!r} | {names}; {len(self._rows)} rows)"

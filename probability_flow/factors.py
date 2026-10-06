"""Factors, and variable elimination over them.

The first half of #12. Enumeration sums over the whole joint; elimination sums
one variable out at a time, keeping only the factors that mention it, so the cost
is the largest intermediate factor rather than the product of every variable.

NOTHING HERE IS WIRED INTO `posterior` OR `marginals` YET, deliberately. It is
checked against the enumerator through `tests/test_engine_agreement.py` as a third
implementation on the same generated graphs, and it becomes a query path only once
the structured CPDs are handled natively rather than materialised. See
`docs/engine-decisions.md`, D6: a factor built by walking a CPD's parent set is
exponential in that parent count, which is flattening under another name, and
`noisy.Or` over thirty causes exists precisely so that node is writable.

So read this module as the elimination machinery, correct and checkable, and not
yet as the engine.

EVERYTHING IS IN THE LOG DOMAIN, with a scale carried per factor rather than one
scale for the whole sum. The enumerator keeps a single running rescale because it
has one accumulator; here each factor can be rescaled independently and the
scales add, which is strictly better conditioned and is why the two engines agree
to float noise rather than bit-for-bit.
"""

from __future__ import annotations

import itertools
import math

_NEG_INF = float("-inf")


class Factor:
    """A function from an assignment of `variables` to a non-negative number.

    Stored as logs, flat, in odometer order over `variables`: the last variable
    varies fastest, which is the same convention `CPD.rows()` uses, so a CPD
    converts without a permutation.

    `scale` is a log-domain constant factored out front. Multiplying factors adds
    scales; nothing reads the scale until the very end, where it cancels in the
    normalisation. It exists so a long product cannot drift toward the bottom of
    float64 the way a plain product does.
    """

    __slots__ = ("variables", "log_values", "scale")

    def __init__(self, variables, log_values, scale: float = 0.0):
        self.variables = tuple(variables)
        self.log_values = list(log_values)
        self.scale = float(scale)
        expected = 1
        for v in self.variables:
            expected *= len(v.states)
        if len(self.log_values) != expected:
            raise AssertionError(
                f"a factor over {[v.name for v in self.variables]} needs "
                f"{expected} entries, got {len(self.log_values)}"
            )

    # -- construction --------------------------------------------------------

    @classmethod
    def from_cpd(cls, variable, cpd) -> "Factor":
        """P(variable | its parents), as a factor over (parents..., variable).

        The child goes LAST so that the flat layout is exactly the concatenation
        of `cpd.rows()`, which yields parent assignments in odometer order and a
        full distribution over the child for each. No index arithmetic, which is
        the step most likely to be silently wrong.
        """
        logs = []
        for _, distribution in cpd.rows():
            for p in distribution:
                logs.append(math.log(p) if p > 0.0 else _NEG_INF)
        return cls(tuple(cpd.parents) + (variable,), logs)

    @classmethod
    def evidence(cls, variable, index) -> "Factor":
        """An indicator: 1 on the observed state, 0 elsewhere.

        Conditioning as an ordinary factor rather than as a special case. The
        enumerator pins observed variables by narrowing their range, which is the
        same arithmetic; doing it with a factor keeps elimination uniform and
        means a zero-probability observation shows up in the same place as any
        other impossible combination.
        """
        logs = [_NEG_INF] * len(variable.states)
        logs[index] = 0.0
        return cls((variable,), logs)

    # -- the two operations elimination needs ---------------------------------

    def __mul__(self, other: "Factor") -> "Factor":
        """The pointwise product over the union of the two variable sets."""
        variables = list(self.variables)
        for v in other.variables:
            if not any(v is u for u in variables):
                variables.append(v)
        variables = tuple(variables)

        mine = self._strides(variables)
        theirs = other._strides(variables)
        logs = []
        for assignment in _assignments(variables):
            a = sum(assignment[i] * s for i, s in mine)
            b = sum(assignment[i] * s for i, s in theirs)
            x, y = self.log_values[a], other.log_values[b]
            logs.append(_NEG_INF if x == _NEG_INF or y == _NEG_INF else x + y)
        return Factor(variables, logs, self.scale + other.scale)

    def summed_out(self, variable) -> "Factor":
        """This factor with `variable` marginalised away.

        The sum is done with the log-sum-exp shift, so a factor whose entries are
        all tiny does not lose them to underflow. A row that is entirely -inf
        stays -inf rather than becoming nan, which is the case an impossible
        observation produces.
        """
        keep = tuple(v for v in self.variables if v is not variable)
        if len(keep) == len(self.variables):
            raise AssertionError(
                f"{variable.name!r} is not in this factor, so there is nothing "
                "to sum out; the elimination order and the factor bucket have "
                "gone out of step"
            )
        strides = self._strides(self.variables)
        position = next(i for i, v in enumerate(self.variables) if v is variable)
        stride = dict(strides)[position]

        logs = []
        for assignment in _assignments(keep):
            base = 0
            j = 0
            for i, v in enumerate(self.variables):
                if v is variable:
                    continue
                base += assignment[j] * dict(strides)[i]
                j += 1
            terms = [self.log_values[base + k * stride]
                     for k in range(len(variable.states))]
            logs.append(_log_sum_exp(terms))
        return Factor(keep, logs, self.scale)

    def rescaled(self) -> "Factor":
        """The same factor with its largest entry at 0.0, the excess in `scale`.

        Called after each elimination step. Without it a long chain of products
        walks steadily downward and the smallest entries are the first to be
        lost; with it the magnitude lives in a float that is only ever added to.
        """
        finite = [x for x in self.log_values if x != _NEG_INF]
        if not finite:
            return self
        shift = max(finite)
        if shift == 0.0:
            return self
        return Factor(
            self.variables,
            [x - shift if x != _NEG_INF else _NEG_INF for x in self.log_values],
            self.scale + shift,
        )

    # -- internals -----------------------------------------------------------

    def _strides(self, variables):
        """(index into `variables`, stride in my flat layout) for each of mine.

        Only my own variables appear, so a product over a wider set reads the
        same entry for every assignment of the variables I do not mention, which
        is what broadcasting means here.
        """
        sizes = [len(v.states) for v in self.variables]
        strides, running = [], 1
        for size in reversed(sizes):
            strides.append(running)
            running *= size
        strides.reverse()
        out = []
        for mine, v in enumerate(self.variables):
            where = next(i for i, u in enumerate(variables) if u is v)
            out.append((where, strides[mine]))
        return out

    def __repr__(self) -> str:
        names = ", ".join(v.name for v in self.variables)
        return f"Factor({names}; {len(self.log_values)} entries, scale={self.scale:.4g})"


def _assignments(variables):
    return itertools.product(*(range(len(v.states)) for v in variables))


def _log_sum_exp(terms):
    finite = [t for t in terms if t != _NEG_INF]
    if not finite:
        return _NEG_INF
    shift = max(finite)
    return shift + math.log(sum(math.exp(t - shift) for t in finite))

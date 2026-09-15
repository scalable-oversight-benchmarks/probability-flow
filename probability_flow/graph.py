"""The causal graph.

A `CausalGraph` is a DAG of `Variable`s whose edges mean **cause -> effect**, plus
one CPD per variable conditioned on that variable's parents.

Two things this deliberately does *not* have:

- **No node types.**  Nothing marks a variable as the hypothesis, the target, or
  the root.  Which variable you are asking about is an argument to
  `posterior()`, not a property of the graph -- so there is no node-type field
  that could drift out of step with the structure.  `roots()` means exactly
  "parentless", and nothing else competes for the word.
- **No separate prior field.**  A prior is the zero-parent CPD.  See `cpd.py`.

Structure comes before parameters: adding a parent to a variable that already has
a CPD is an error, because that CPD was written against a different set of
parents.  Getting told immediately beats discovering it at query time.
"""

from __future__ import annotations

from .cpd import CPD, CPT, Table
from .variable import BINARY, Variable


class CausalGraph:
    def __init__(self, name: "str | None" = None):
        self.name = name
        self._variables: "list[Variable]" = []
        self._by_name: "dict[str, Variable]" = {}
        self._parents: "dict[int, list[Variable]]" = {}
        self._children: "dict[int, list[Variable]]" = {}
        self._cpds: "dict[int, CPD]" = {}

    # -- structure ---------------------------------------------------------

    def add_variable(self, name, states=BINARY) -> Variable:
        """Create a variable and add it.  Returns it, so it can be named inline."""
        return self.add(Variable(name, states))

    def add(self, variable: Variable) -> Variable:
        if variable.name in self._by_name:
            raise ValueError(f"a variable named {variable.name!r} is already here")
        if variable._graph is not None:
            raise ValueError(
                f"{variable.name!r} already belongs to another graph; a variable "
                "belongs to exactly one"
            )
        variable._graph = self
        self._variables.append(variable)
        self._by_name[variable.name] = variable
        self._parents[id(variable)] = []
        self._children[id(variable)] = []
        return variable

    def add_edge(self, cause: Variable, effect: Variable) -> None:
        """Add a causal edge `cause -> effect`."""
        self._require(cause)
        self._require(effect)
        if cause is effect:
            raise ValueError(f"{cause.name!r} cannot cause itself")
        if cause in self._parents[id(effect)]:
            raise ValueError(f"{cause.name!r} -> {effect.name!r} is already here")
        if id(effect) in self._cpds:
            raise ValueError(
                f"cannot add the parent {cause.name!r} to {effect.name!r}: it already "
                f"has a CPD, which was written for the parents "
                f"({', '.join(p.name for p in self._parents[id(effect)]) or 'none'}). "
                "Build the structure first, then set CPDs."
            )
        from .evidence import Evidence
        if isinstance(cause, Evidence):
            raise ValueError(
                f"{cause.name!r} is an observation, so it cannot cause anything. "
                "Observations are leaves: that is what makes an unobserved one "
                "cost nothing and change nothing."
            )
        if self._reaches(effect, cause):
            raise ValueError(
                f"{cause.name!r} -> {effect.name!r} would close a cycle "
                f"({effect.name!r} already causes {cause.name!r}); a causal graph "
                "must be acyclic"
            )
        self._parents[id(effect)].append(cause)
        self._children[id(cause)].append(effect)

    def _reaches(self, start: Variable, goal: Variable) -> bool:
        """Is `goal` downstream of `start`?"""
        seen, stack = set(), [start]
        while stack:
            v = stack.pop()
            if v is goal:
                return True
            if id(v) in seen:
                continue
            seen.add(id(v))
            stack.extend(self._children[id(v)])
        return False

    # -- parameters --------------------------------------------------------

    def set_prior(self, variable: Variable, value) -> None:
        """P(variable), for a variable with no causes.

        Raises if it has any -- a caused variable's probability depends on its
        causes, so a bare prior for it would be meaningless.  Use `set_cpd`.
        """
        self._require(variable)
        parents = self._parents[id(variable)]
        if parents:
            raise ValueError(
                f"{variable.name!r} is caused by "
                f"{', '.join(p.name for p in parents)}, so it has no prior of its "
                "own -- give it a CPD conditioned on its causes via set_cpd()"
            )
        self._cpds[id(variable)] = Table.prior(variable, value)

    def set_cpd(self, variable: Variable, cpd_or_rows) -> None:
        """P(variable | its causes).

        Accepts any of:

        - a `CPT` builder -- rows named by condition, order-independent;
        - a mapping of positional keys, in the order the causes were added;
        - a list of `(conditions, value)` pairs, the same thing `CPT.when` takes;
        - a ready-made `CPD` (a compact parameterised form, say).
        """
        self._require(variable)
        parents = tuple(self._parents[id(variable)])
        if isinstance(cpd_or_rows, CPT):
            cpd = cpd_or_rows.build(variable, parents)
        elif isinstance(cpd_or_rows, list):
            builder = CPT()
            for entry in cpd_or_rows:
                try:
                    conditions, value = entry
                except (TypeError, ValueError):
                    raise TypeError(
                        f"CPD for {variable.name!r}: expected (conditions, value) "
                        f"pairs, got {entry!r}"
                    ) from None
                builder.when(conditions, value)
            cpd = builder.build(variable, parents)
        elif isinstance(cpd_or_rows, CPD):
            cpd = cpd_or_rows
            if cpd.child is not variable:
                raise ValueError(
                    f"that CPD is for {cpd.child.name!r}, not {variable.name!r}"
                )
            if tuple(cpd.parents) != parents:
                raise ValueError(
                    f"CPD for {variable.name!r} conditions on "
                    f"({', '.join(p.name for p in cpd.parents) or 'nothing'}) but its "
                    f"causes are ({', '.join(p.name for p in parents) or 'none'}); a "
                    "CPD must condition on exactly the variable's parents"
                )
            cpd.validate()
        else:
            cpd = Table(variable, parents, cpd_or_rows)
        self._cpds[id(variable)] = cpd

    def cpd(self, variable: Variable) -> CPD:
        self._require(variable)
        try:
            return self._cpds[id(variable)]
        except KeyError:
            raise KeyError(f"{variable.name!r} has no CPD yet") from None

    # -- queries about shape ----------------------------------------------

    @property
    def variables(self) -> "tuple[Variable, ...]":
        return tuple(self._variables)

    def __len__(self) -> int:
        return len(self._variables)

    def __iter__(self):
        return iter(self._variables)

    def __contains__(self, variable) -> bool:
        return isinstance(variable, Variable) and id(variable) in self._parents

    def __getitem__(self, name: str) -> Variable:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(
                f"no variable named {name!r}; this graph has "
                f"{', '.join(sorted(self._by_name)) or 'none'}"
            ) from None

    def parents(self, variable: Variable) -> "tuple[Variable, ...]":
        self._require(variable)
        return tuple(self._parents[id(variable)])

    def children(self, variable: Variable) -> "tuple[Variable, ...]":
        self._require(variable)
        return tuple(self._children[id(variable)])

    def roots(self) -> "tuple[Variable, ...]":
        """The uncaused variables -- exactly the ones that carry a prior."""
        return tuple(v for v in self._variables if not self._parents[id(v)])

    def edges(self) -> "tuple[tuple[Variable, Variable], ...]":
        return tuple(
            (p, v) for v in self._variables for p in self._parents[id(v)]
        )

    def topological_order(self) -> "tuple[Variable, ...]":
        """Causes before effects.  Ties broken by insertion order, so it is stable."""
        remaining = {id(v): len(self._parents[id(v)]) for v in self._variables}
        order, ready = [], [v for v in self._variables if remaining[id(v)] == 0]
        while ready:
            v = ready.pop(0)
            order.append(v)
            for c in self._children[id(v)]:
                remaining[id(c)] -= 1
                if remaining[id(c)] == 0:
                    ready.append(c)
        if len(order) != len(self._variables):   # unreachable: add_edge blocks cycles
            raise AssertionError("graph contains a cycle")
        return tuple(order)

    # -- completeness ------------------------------------------------------

    @property
    def is_complete(self) -> bool:
        return not self.missing_cpds()

    def missing_cpds(self) -> "tuple[Variable, ...]":
        return tuple(v for v in self._variables if id(v) not in self._cpds)

    def check(self) -> None:
        """Raise unless the graph is ready to be queried."""
        if not self._variables:
            raise ValueError("this graph has no variables")
        missing = self.missing_cpds()
        if missing:
            names = ", ".join(repr(v.name) for v in missing)
            raise ValueError(
                f"{len(missing)} variable(s) still need a CPD: {names}. "
                "Uncaused variables take set_prior(); caused ones take set_cpd()."
            )
        for v in self._variables:
            self._cpds[id(v)].validate()

    def _require(self, variable) -> None:
        if not isinstance(variable, Variable):
            raise TypeError(f"expected a Variable, got {type(variable).__name__}")
        if id(variable) not in self._parents:
            raise ValueError(
                f"{variable.name!r} is not in this graph (a Variable belongs to the "
                "graph it was added to; two variables with the same name are two "
                "variables)"
            )

    def __repr__(self) -> str:
        label = f" {self.name!r}" if self.name else ""
        return (
            f"<CausalGraph{label}: {len(self._variables)} variables, "
            f"{len(self.edges())} edges"
            f"{'' if self.is_complete else ', incomplete'}>"
        )

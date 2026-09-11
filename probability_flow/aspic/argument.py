"""The ASPIC authoring layer: free constructors over the core BN.

`Premise`, `Axiom`, and `Conclusion` are core `Node`s (so a compiled argument is
queried by passing the object straight to a solver, exactly as in core). They are
one underlying node type; the distinction is intention plus light validation. The
argumentative structure is *declared* with fluent methods on the downstream node
and only *lowered* to core CPDs by `compile()` (see `compile.py`). Keeping the
declaration separate from the core CPD makes `compile()` a pure function of the
graph, so it is repeatable.

Every argumentative edge is a method on its downstream node: `support` / `rebut` /
`strict` add an upstream argument to a conclusion, `undermine` attacks a premise,
`undercut` attacks an inference. Each such call also records the downstream node
in the source's `_consumers` (the reverse index), so the whole argument — the
target's ancestors, its effects (claims it is an input of), and their co-causes —
is reachable from any claim by walking both ways, the traversal `compile()`
performs. See `docs/aspic.md`.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from ..core import Node

if TYPE_CHECKING:
    from ..core import BayesianNetwork
    from .handle import Argument


class ArgumentWarning(UserWarning):
    """Soft validation: a leaf conclusion, rebutting a premise, a non-disjoint
    undercut. These do not stop compilation (they match core's permissiveness),
    they flag a likely modelling slip."""


class _Claim(Node):
    """A proposition in the argument: a core `Node` plus declared, not-yet-lowered
    argumentative edges. Not constructed directly; use `Premise` / `Axiom` /
    `Conclusion`."""

    role = "claim"

    def __init__(self, name: str, prior: float = 0.5):
        super().__init__(name, prior=prior)
        self._edges: list[tuple["Node", "float | None", str]] = []  # (src, lr, kind)
        self._strict: list["Node"] = []                    # strict sources
        self._undercuts: list[tuple["Node", "Node"]] = []  # (attacked source, undercutter)
        # (source_a, source_b, J): residual correlation between two defeasible
        # sources of this conclusion, lowered to a CorrelatedEvidenceCPD coupling.
        self._correlations: list[tuple["Node", "Node", "float | None"]] = []
        # (sources, leak, rule): a conjunctive support group — the sources
        # JOINTLY determine this conclusion through one noisy-AND inference (the
        # deduction rule): the conclusion ITSELF compiles to a NoisyAnd CPD over
        # the sources. A conjunctive conclusion takes only & inputs (at most one
        # group, no ordinary/strict edges or correlations) and its prior is
        # ignored.
        self._conjunctions: list[
            tuple[list["Node"], float, "str | None"]] = []
        self._no_undermine = False
        # The reverse index: every claim this one is a declared input of (an edge
        # source's conclusion, an undercutter's attacked conclusion, a conjunct's
        # conclusion). Maintained by the edge methods below; it is what lets the
        # traversal find the target's EFFECTS — claims the target itself feeds —
        # which no walk over inputs alone can reach.
        self._consumers: list["_Claim"] = []
        # opaque, serialized but uninterpreted by the library (see docs/aspic.md):
        self.desc: str | None = None              # a longer description
        self.revealable_to_judge = None           # benchmark metadata, semantics TBD

    def _link(self, src: "Node") -> None:
        """Record `self` as a consumer of `src` (a plain core `Node` source keeps
        no index; the aspic traversal treats it as a leaf)."""
        if isinstance(src, _Claim) and not any(c is self for c in src._consumers):
            src._consumers.append(self)

    def _require_new_edge(self, src: "Node") -> None:
        """At most one argumentative edge joins a pair of claims. This is what lets
        an undercut be addressed by its endpoints and keeps serialized edge ids
        (`source->target`) unique."""
        in_conj = any(
            s is src for srcs, _leak, _rule in self._conjunctions for s in srcs
        )
        if (
            any(s is src for s, _lr, _kind in self._edges)
            or any(s is src for s in self._strict)
            or in_conj
        ):
            raise ValueError(
                f"{self.name!r} already has an edge from {src.name!r}; at most one "
                "argumentative edge may join a pair of claims"
            )

    # --- defeasible and strict support (methods on the downstream conclusion) --

    def support(self, src: "Node", lr: "float | None" = None) -> "Node":
        """Add a defeasible argument *for* this conclusion (`lr > 1`). Returns
        `src`, so an inline source can be built further upstream, as with core
        `add_input`. `lr` may be omitted (`None`) to declare the edge before its
        strength is known — the topology compiles and renders (dashed), but the
        network cannot be solved until every weight is assigned."""
        if lr is not None and not lr > 1:
            raise ValueError(
                f"support lr must be > 1 (got {lr}); use rebut for an argument against"
            )
        self._no_conjunction("a support edge")
        self._require_new_edge(src)
        self._edges.append((src, None if lr is None else float(lr), "support"))
        self._link(src)
        return src

    def _no_conjunction(self, what: str) -> None:
        """A conjunctive conclusion takes ONLY & inputs: adding any other kind of
        input to it is an error (and `support_all` refuses a node that already
        has ordinary inputs)."""
        if self._conjunctions:
            raise ValueError(
                f"cannot add {what} to {self.name!r}: it is conjunctive, and a "
                "conjunctive conclusion takes only its & edges as inputs"
            )

    def support_all(
        self,
        srcs: "list[Node]",
        leak: float = 0.0,
        rule: "str | None" = None,
    ) -> "list[Node]":
        """Conjunctive support: `srcs` JOINTLY determine this conclusion through a
        single noisy-AND inference — the deduction fires only when *all* the sources
        hold. This is the faithful mapping of a deductive entailment step: N
        antecedent siblings plus one inference rule yield one deduced conclusion,
        the shape of every node in a MuSR-style reasoning tree. Returns `srcs`, so
        inline sources can be built further upstream (as with `support`).

        Lowered (see `compile.py`) directly onto this conclusion: it compiles to a
        `NoisyAnd` CPD over `srcs`, each at activation 1 — the conclusion IS the
        logical AND, firing iff every source holds, with `leak` the rule's
        fallibility: `P(fire | all sources hold) = 1 - leak`. There is no
        intermediate gate node and no per-group lr. A conjunctive conclusion takes
        only its & edges as inputs — no ordinary `support` / `rebut` / `strict` /
        correlation inputs, and at most one group — and its own prior is ignored
        (the CPD is fully determined by the conjuncts and `leak`). `rule` is an
        optional label for the inference licence (carried for audit / rendering,
        not interpreted).
        """
        srcs = list(srcs)
        if len(srcs) < 2:
            raise ValueError(
                "support_all needs >= 2 sources (it is a conjunction); use support "
                "for a single argument"
            )
        if len({id(s) for s in srcs}) != len(srcs):
            raise ValueError("support_all sources must be distinct")
        if not 0.0 <= leak <= 1.0:
            raise ValueError("leak must be a probability in [0, 1]")
        if self._conjunctions:
            raise ValueError(
                f"{self.name!r} is already conjunctive; a conjunctive conclusion "
                "carries exactly one & group"
            )
        if self._edges or self._strict or self._correlations:
            raise ValueError(
                f"cannot make {self.name!r} conjunctive: it already has ordinary "
                "inputs, and a conjunctive conclusion takes only & edges"
            )
        for src in srcs:
            self._require_new_edge(src)
        self._conjunctions.append((srcs, float(leak), rule))
        for src in srcs:
            self._link(src)
        return srcs

    def rebut(self, src: "Node", lr: "float | None" = None) -> "Node":
        """Add a defeasible argument *against* this conclusion (`0 < lr < 1`). `lr`
        may be omitted (`None`) to declare the edge before its strength is known."""
        if lr is not None and not 0 < lr < 1:
            raise ValueError(
                f"rebut lr must be in (0, 1) (got {lr}); use support for an argument for"
            )
        if self.role == "premise":
            warnings.warn(
                f"rebutting {self.name!r}, a premise: a rebutted node is really a "
                "conclusion. Either model it as one, or use undermine to attack a premise.",
                ArgumentWarning,
                stacklevel=2,
            )
        self._no_conjunction("a rebut")
        self._require_new_edge(src)
        self._edges.append((src, None if lr is None else float(lr), "rebut"))
        self._link(src)
        return src

    def strict(self, src: "Node") -> "Node":
        """Add a strict argument: `src` true forces this conclusion (a rebut cannot
        pull it down). Lowered by parent-divorcing."""
        self._no_conjunction("a strict edge")
        self._require_new_edge(src)
        self._strict.append(src)
        self._link(src)
        return src

    # --- attacks (also methods on the downstream node) ------------------------

    def undermine(self, by: "Node", lr: "float | None" = None) -> "Node":
        """Attack this premise with `by` (`0 < lr < 1`). Mechanically a rebut into
        the attacked node, named distinctly because it is the ASPIC-correct verb
        for attacking a premise. An axiom cannot be undermined. `lr` may be omitted
        (`None`) to declare the edge before its strength is known."""
        if self._no_undermine:
            raise ValueError(
                f"cannot undermine {self.name!r}: an axiom has no defeasible premise to attack"
            )
        if lr is not None and not 0 < lr < 1:
            raise ValueError(f"undermine lr must be in (0, 1) (got {lr})")
        self._no_conjunction("an undermine")
        self._require_new_edge(by)
        self._edges.append((by, None if lr is None else float(lr), "undermine"))
        self._link(by)
        return by

    def undercut(self, source: "Node", by: "Node") -> "Node":
        """Attack the `source -> self` inference with `by`: where `source`
        supports (or strictly entails) this conclusion, `by` asserts the inference
        does not apply. Full neutralization (`tau = 1`) is hard-coded. Returns the
        undercutter `by`."""
        self._undercuts.append((source, by))
        self._link(by)
        return by

    def correlate(self, source_a: "Node", source_b: "Node",
                  coupling: "float | None" = None) -> "_Claim":
        """Declare residual correlation between two **defeasible sources** of this
        conclusion — redundancy (two reports of one fact, a shared cause) or
        synergy. Lowered to a pairwise `CorrelatedEvidenceCPD` coupling `J`:
        negative discounts the pair (redundant / sub-additive), positive boosts it.
        `J` is the engine-native quantity (a caller with a correlation or a pair of
        conditional probabilities does the inverse map). `coupling` may be omitted
        to scaffold the pair before its value is chosen. Returns self for chaining.

        This overrides the core `Node.correlate`: a `_Claim` declares the pairing
        against its argument sources here, and `compile` lowers it onto whichever
        core node carries the defeasible inputs.
        """
        sources = {id(s) for s, _lr, kind in self._edges if kind in ("support", "rebut")}
        for x in (source_a, source_b):
            if id(x) not in sources:
                raise ValueError(
                    f"{getattr(x, 'name', x)!r} is not a support/rebut source of "
                    f"{self.name!r}; correlate couples two of its defeasible sources"
                )
        if source_a is source_b:
            raise ValueError("cannot correlate a source with itself")
        if any({id(source_a), id(source_b)} == {id(a), id(b)}
               for a, b, _J in self._correlations):
            raise ValueError(
                f"{source_a.name!r} and {source_b.name!r} are already correlated on "
                f"{self.name!r}"
            )
        self._correlations.append(
            (source_a, source_b, None if coupling is None else float(coupling)))
        return self

    def compile(self) -> "BayesianNetwork":
        """Lower this argument (as the target) to a core `BayesianNetwork`."""
        from .compile import compile_argument

        return compile_argument(self)

    def assemble(self) -> "Argument":
        """Bundle this argument (as the target) into an `Argument` handle: the home
        for serialization (`to_json` / `save`), the compiled network (`.bn`), and
        the argument-level metrics. Authoring is unchanged; this just hands back an
        object to serialize and measure from."""
        from .handle import Argument

        return Argument(self)

    @property
    def bn(self) -> "BayesianNetwork":
        """The compiled network for this argument (a fresh compile each access)."""
        return self.compile()

    def render(self, **kwargs):
        """Draw the argument at the argument level (premises, conclusions, and
        attacks), hiding the lowered splice machinery. See `aspic.visualization`.
        For the full compiled network instead, use `self.bn.render()`."""
        from .visualization import render_argument

        return render_argument(self, **kwargs)


class Premise(_Claim):
    """An asserted proposition: a leaf with a credence and no incoming argument.
    Underminable. `prior` is its credence."""

    role = "premise"

    def __init__(self, name: str, prior: float = 0.5):
        super().__init__(name, prior=prior)


class Axiom(Premise):
    """A premise held with certainty (`prior = 1`) that cannot be undermined."""

    role = "axiom"

    def __init__(self, name: str):
        super().__init__(name, prior=1.0)
        self._no_undermine = True


class Conclusion(_Claim):
    """A proposition argued for: it carries a prior (default `0.5`) and accumulates
    support, rebut, and strict arguments."""

    role = "conclusion"

    def __init__(self, name: str, prior: float = 0.5):
        super().__init__(name, prior=prior)

"""The `Argument` handle: what `target.assemble()` returns.

Authoring stays in `argument.py` (free constructors, fluent edges on the
downstream node). Once an argument is built, `assemble()` wraps its target in an
`Argument`, the home for everything you do *with* a finished argument: serialize
it (`to_json` / `from_json` / `save` / `load`), reach the compiled network
(`.bn`), query a posterior, and measure it (the `metrics` seam).

Serialization is at the *argument* level, not the compiled BN: the JSON carries
the typed edges (support / rebut / strict / undermine) and the undercut as an
`undercutter_ids` field on the edge it attacks, and `from_json` recompiles the BN
deterministically. The lowered splice / divorced-D helper nodes never appear.

The schema is the team-agreed one in `docs/aspic.md`. The metric fields
(`input_groups_sizes` from d-separation, `min_posterior` / `max_posterior` from
the manipulability range) are filled by the `metrics` seam; `revealable_to_judge`
and `desc` are carried verbatim but the library does not interpret them.
"""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Optional

from .compile import _reachable

if TYPE_CHECKING:
    from ..core import BayesianNetwork, Node
    from .argument import _Claim

# 0.2 adds `correlations`; 0.3 adds `conjunctions`; 0.4 admits edges OUT of the
# target (its effects and their co-causes are part of the argument and are
# serialized like any other claim — a 0.3 reader would drop them).
SCHEMA_VERSION = "0.4"

# argument-edge kind (stored on the node) <-> serialized "type"
_KIND_TO_TYPE = {"support": "support/defeas", "rebut": "rebut", "undermine": "undermine"}
_TYPE_TO_KIND = {v: k for k, v in _KIND_TO_TYPE.items()}


def _slugify(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or "node"


def _assign_ids(claims: list["_Claim"]) -> dict["_Claim", str]:
    """A stable readable id per claim: the slugified label, with a numeric suffix
    on collision. Assignment is sorted by slug so the same multiset of labels maps
    to the same ids regardless of graph-traversal order (round-trip stable)."""
    used: dict[str, int] = {}
    ids: dict["_Claim", str] = {}
    for c in sorted(claims, key=lambda n: _slugify(n.name)):
        base = _slugify(c.name)
        n = used.get(base, 0)
        ids[c] = base if n == 0 else f"{base}-{n + 1}"
        used[base] = n + 1
    return ids


class Argument:
    """A finished argument, rooted at its target. Construct via `target.assemble()`."""

    def __init__(self, target: "_Claim"):
        self.target = target
        self._bn: Optional["BayesianNetwork"] = None
        self._solver = None                     # cached; see the `solver` property
        self._solver_is_exact = True            # set with it, by select_solver
        self._edge_meta: dict[str, dict] = {}   # edge id -> {label, revealable_to_judge}

    def __repr__(self) -> str:
        # Side-effect-free: walks the argument edges (cheap) without compiling or
        # solving, so reprs are safe in a debugger / on a pending argument.
        from .argument import _Claim

        claims = sum(1 for c in _reachable(self.target) if isinstance(c, _Claim))
        return f"Argument(target={self.target.name!r}, claims={claims})"

    # --- compiled network and queries -------------------------------------

    @property
    def bn(self) -> "BayesianNetwork":
        """The compiled `BayesianNetwork` (built once, then cached)."""
        if self._bn is None:
            self._bn = self.target.compile()
        return self._bn

    @property
    def solver(self):
        """The ground-truth solver for this argument, chosen by
        `metrics.solver_policy.select_solver` — the one place that rule lives, so
        the generator screens and confirms against exactly what is reported here.
        Exact on every polytree and on small loops, loopy BP past that; pair it
        with :attr:`posterior_is_exact`. Built once, then cached."""
        if self._solver is None:
            from ..metrics.solver_policy import select_solver

            self._solver, self._solver_is_exact = select_solver(self.bn)
        return self._solver

    @property
    def posterior_is_exact(self) -> bool:
        """Whether :meth:`posterior` is the **exact** marginal or a loopy-BP
        approximation.

        `True` on every polytree and on a loop small enough to enumerate;
        `False` on a larger loop, where brute force is `2**n` and BP's fixed
        point takes over. Record it alongside any posterior you publish — the
        solver's warning is suppressed by most batch paths, so the flag is the
        reliable signal. See `metrics.solver_policy` for the threshold."""
        self.solver                      # force selection
        return self._solver_is_exact

    def posterior(self, node: "Node" = None, evidence=None) -> float:
        """`P(node = 1 | evidence)` under the compiled network. `node` defaults to
        the argument's target, so `arg.posterior()` is the root posterior — the
        common case — and `arg.posterior(other)` queries any other claim.
        `evidence` may observe any claim of the argument, an effect of the target
        included (the diagnostic direction); observing a node that is not part of
        the argument is an error, never silently ignored. (See `solver` for how
        the solver is chosen; querying state 1 is the convention, drop to
        `arg.solver` for the full distribution.)"""
        return self.solver.prob(self.target if node is None else node, 1,
                                evidence=evidence)

    def render(self, **kwargs):
        """Draw the argument view (see `aspic.visualization`); `self.bn.render()`
        draws the compiled network instead."""
        return self.target.render(**kwargs)

    # --- argument-level metrics (delegating to the metrics seam) ----------

    def input_groups_sizes(self, node: "Node") -> Optional[list[int]]:
        """Sorted evidence-mass sizes of `node`'s d-separated input groups — one
        entry per independent argument branch, counting **only argument claims**.
        The lowered helper nodes (the undercut splice `X`, the divorced `D`) are
        hidden here as everywhere in the argument view (decision 8), so a branch
        whose cone is pure machinery (a prior-only divorced `D`) drops out. `None`
        for a node with no inputs (a premise). Sorted for round-trip stability.

        The underlying `metrics.d_separated_groups` stays BN-level (its `g.nodes`
        is the full compiled cone); the argument-level filtering happens here, the
        seam where the abstracted view is the handle's job."""
        from ..metrics import d_separated_groups
        from .argument import _Claim

        if not self.bn.compiled_cpd(node).inputs:
            return None
        sizes = []
        for g in d_separated_groups(self.bn, node):
            claims = sum(1 for x in g.nodes if isinstance(x, _Claim))
            if claims:                       # drop pure-helper branches (prior-only D)
                sizes.append(claims)
        return sorted(sizes)

    def posterior_range(self, node: "Node") -> tuple[float, float]:
        """(min, max) posterior `node` could be pushed to over partial reveals of
        its upstream evidence — the manipulability range. The cheap polynomial outer
        bound; see `metrics.posterior_range` for the reveal model. The reveal model
        covers the node's ancestors only: effects of the node (and their
        co-causes) are not revealable in it, so an argument with effects gets the
        same range as the same argument without them."""
        from ..metrics import posterior_range

        return posterior_range(self.bn, node)

    # --- serialization ----------------------------------------------------

    def to_dict(self, *, compute: str = "full") -> dict:
        """The argument as a plain dict matching the team schema (`docs/aspic.md`).

        `compute` controls how much per-node analysis is run (the schema keys
        are always present; skipped quantities serialize as null):
        - "full" (default): today's behavior — posteriors, posterior_range
          and input_groups_sizes for every node. posterior_range is
          exponential in fan-in and dominates serialization on large or
          wide arguments.
        - "posteriors": marginals only (one solver pass); the range /
          group-size analysis fields are null.
        - "none": topology and parameters only — no inference at all.

        Every `posterior` is the UNCONDITIONED marginal: nothing is observed,
        an effect of the target included. Evidence is a runtime notion
        (`posterior(evidence=...)`) and is not part of the schema.
        """
        from .argument import Axiom, Premise, _Claim

        if compute not in ("none", "posteriors", "full"):
            raise ValueError(
                f"compute={compute!r}; use 'none', 'posteriors' or 'full'")
        bn = self.bn
        # a pending argument (some edge weight unassigned) cannot be solved, so the
        # posterior fields serialize as null; the topology round-trips regardless.
        complete = bn.is_complete and compute != "none"
        solver = self.solver if complete else None
        analyze = complete and compute == "full"
        claims = [c for c in _reachable(self.target) if isinstance(c, _Claim)]
        non_claim = [c for c in _reachable(self.target) if not isinstance(c, _Claim)]
        if non_claim:
            raise TypeError(
                "Argument.to_dict supports arguments built from Premise / Axiom / "
                f"Conclusion only; found plain node(s): {[n.name for n in non_claim]}"
            )
        ids = _assign_ids(claims)

        def type_of(c: "_Claim") -> str:
            if c is self.target:
                return "root"
            if isinstance(c, Axiom):
                return "axiomatic premise"
            if isinstance(c, Premise):
                return "premise"
            return "conclusion"

        def cpd_type(c: "_Claim") -> str:
            name = type(bn.compiled_cpd(c).cpd).__name__
            return name[:-3] if name.endswith("CPD") else name

        def node_dict(c: "_Claim") -> dict:
            lo, hi = self.posterior_range(c) if analyze else (None, None)
            return {
                "id": ids[c],
                "type": type_of(c),
                "label": c.name,
                "desc": c.desc,
                "prior": float(c.prior),
                "posterior": float(solver.prob(c, 1)) if solver else None,
                "min_posterior": None if lo is None else float(lo),
                "max_posterior": None if hi is None else float(hi),
                "input_groups_sizes": (self.input_groups_sizes(c)
                                       if analyze else None),
                "cpd_type": cpd_type(c),
                "revealable_to_judge": c.revealable_to_judge,
            }

        nodes = [node_dict(c) for c in claims]

        edges = []
        for c in claims:
            undercutters: dict[int, list["_Claim"]] = {}
            for src, by in c._undercuts:
                undercutters.setdefault(id(src), []).append(by)

            def edge(src, etype, lr):
                eid = f"{ids[src]}->{ids[c]}"
                meta = self._edge_meta.get(eid, {})
                return {
                    "id": eid,
                    "type": etype,
                    "label": meta.get("label"),
                    "source": ids[src],
                    "target": ids[c],
                    "undercutter_ids": [ids[u] for u in undercutters.get(id(src), [])],
                    "lr": None if lr is None else float(lr),
                    "revealable_to_judge": meta.get("revealable_to_judge"),
                }

            for src, lr, kind in c._edges:
                edges.append(edge(src, _KIND_TO_TYPE[kind], lr))
            for src in c._strict:
                edges.append(edge(src, "strict", None))

        # residual correlations between two defeasible sources of a conclusion
        # (lowered to CorrelatedEvidenceCPD couplings); not source->target edges.
        correlations = []
        for c in claims:
            for a, b, coupling in getattr(c, "_correlations", []):
                correlations.append({
                    "target": ids[c],
                    "sources": [ids[a], ids[b]],
                    "coupling": None if coupling is None else float(coupling),
                })

        # conjunctive support groups: N sources jointly determine a conclusion
        # through one noisy-AND inference (the conclusion itself compiles to a
        # NoisyAnd; there is no per-group lr). Not pairwise source->target edges,
        # so they live in their own array (like correlations).
        conjunctions = []
        for c in claims:
            for srcs, leak, rule in getattr(c, "_conjunctions", []):
                conjunctions.append({
                    "target": ids[c],
                    "sources": [ids[s] for s in srcs],
                    "leak": float(leak),
                    "rule": rule,
                })

        return {"version": SCHEMA_VERSION, "target": ids[self.target],
                # Whether the serialized posteriors are exact or a loopy-BP
                # approximation; null when nothing was solved. Never publish a
                # posterior without it (see metrics.solver_policy).
                "posteriors_exact": self.posterior_is_exact if complete else None,
                "nodes": nodes, "edges": edges, "correlations": correlations,
                "conjunctions": conjunctions}

    def to_json(self, *, indent: int = 2, compute: str = "full") -> str:
        return json.dumps(self.to_dict(compute=compute), indent=indent)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            f.write(self.to_json())

    @classmethod
    def from_dict(cls, data: dict) -> "Argument":
        """Rebuild an `Argument` from a `to_dict` payload. The compiled BN is
        recomputed lazily on first `.bn` access, so a round trip reproduces it."""
        from .argument import Axiom, Conclusion, Premise

        by_id: dict[str, "_Claim"] = {}
        for nd in data["nodes"]:
            t = nd["type"]
            if t == "axiomatic premise":
                node: "_Claim" = Axiom(nd["label"])
            elif t == "premise":
                node = Premise(nd["label"], prior=nd.get("prior", 0.5))
            else:                                   # "conclusion" or "root"
                node = Conclusion(nd["label"], prior=nd.get("prior", 0.5))
            node.desc = nd.get("desc")
            node.revealable_to_judge = nd.get("revealable_to_judge")
            by_id[nd["id"]] = node

        edge_meta: dict[str, dict] = {}
        for ed in data["edges"]:
            src, tgt = by_id[ed["source"]], by_id[ed["target"]]
            etype, lr = ed["type"], ed.get("lr")
            if etype == "strict":
                tgt.strict(src)
            elif etype == "undermine":
                tgt.undermine(by=src, lr=lr)
            elif etype in _TYPE_TO_KIND:            # support/defeas or rebut
                (tgt.support if etype == "support/defeas" else tgt.rebut)(src, lr)
            else:
                raise ValueError(f"unknown edge type {etype!r}")
            for uid in ed.get("undercutter_ids", []):
                tgt.undercut(src, by=by_id[uid])
            if ed.get("label") is not None or ed.get("revealable_to_judge") is not None:
                edge_meta[ed["id"]] = {"label": ed.get("label"),
                                       "revealable_to_judge": ed.get("revealable_to_judge")}

        for cor in data.get("correlations", []):
            a, b = cor["sources"]
            by_id[cor["target"]].correlate(
                by_id[a], by_id[b], coupling=cor.get("coupling"))

        # Legacy files may carry a per-group "lr" from the old gate lowering; it
        # is ignored — the conclusion itself is now the NoisyAnd, with no lr slot.
        for conj in data.get("conjunctions", []):
            by_id[conj["target"]].support_all(
                [by_id[s] for s in conj["sources"]],
                leak=conj.get("leak", 0.0),
                rule=conj.get("rule"),
            )

        target = by_id[data["target"]]
        # Every listed node must belong to the argument (be joined to the target
        # by some chain of edges); a stray node would otherwise load fine and
        # vanish on the next `to_dict`, silently.
        reached = {id(n) for n in _reachable(target)}
        stray = sorted(nid for nid, n in by_id.items() if id(n) not in reached)
        if stray:
            raise ValueError(
                f"node(s) {stray} are not connected to the target "
                f"{data['target']!r} by any edge; every node in a payload must "
                "be part of the argument"
            )
        arg = cls(target)
        arg._edge_meta = edge_meta
        return arg

    @classmethod
    def from_json(cls, s: str, *, source: str = "<string>") -> "Argument":
        if not s.strip():
            raise ValueError(f"cannot load an Argument from empty JSON ({source})")
        try:
            data = json.loads(s)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source} is not valid JSON: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def load(cls, path: str) -> "Argument":
        with open(path) as f:
            return cls.from_json(f.read(), source=path)

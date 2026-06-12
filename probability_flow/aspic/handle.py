"""The `Argument` handle: what `target.assemble()` returns.

Authoring stays in `argument.py` (free constructors, fluent edges on the
downstream node). Once an argument is built, `assemble()` wraps its target in an
`Argument`, the home for everything you do *with* a finished argument: serialize
it (`to_json` / `from_json` / `save` / `load`), reach the compiled network
(`.bn`), query a posterior, and — once the metrics layer lands — measure it.

Serialization is at the *argument* level, not the compiled BN: the JSON carries
the typed edges (support / rebut / strict / undermine) and the undercut as an
`undercutter_ids` field on the edge it attacks, and `from_json` recompiles the BN
deterministically. The lowered splice / divorced-D helper nodes never appear.

The schema is the team-agreed one in `docs/aspic.md`. Metric fields
(`min_posterior` / `max_posterior` / `input_groups_sizes`) are emitted as `null`
until the metrics layer fills them; `revealable_to_judge` and `desc` are carried
verbatim but the library does not interpret them.
"""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Optional

from ..core import ExactSolver
from .compile import _reachable

if TYPE_CHECKING:
    from ..core import BayesianNetwork, Node
    from .argument import _Claim

SCHEMA_VERSION = "0.1"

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
        self._edge_meta: dict[str, dict] = {}   # edge id -> {label, revealable_to_judge}

    # --- compiled network and queries -------------------------------------

    @property
    def bn(self) -> "BayesianNetwork":
        """The compiled `BayesianNetwork` (built once, then cached)."""
        if self._bn is None:
            self._bn = self.target.compile()
        return self._bn

    def posterior(self, node: "Node", evidence=None) -> float:
        """`P(node = 1 | evidence)` under the compiled network."""
        return ExactSolver(self.bn).prob(node, 1, evidence=evidence)

    def render(self, **kwargs):
        """Draw the argument view (see `aspic.visualization`); `self.bn.render()`
        draws the compiled network instead."""
        return self.target.render(**kwargs)

    # --- argument-level metrics (stubbed until the metrics layer lands) ----

    def input_groups_sizes(self, node: "Node") -> Optional[list[int]]:
        """Sizes of the d-separated input groups upstream of `node`. Not yet
        implemented; returns None."""
        return None

    def posterior_range(self, node: "Node") -> tuple[Optional[float], Optional[float]]:
        """(min, max) posterior of `node` over all prunings of its upstream tree
        (the manipulability range). Not yet implemented; returns (None, None)."""
        return (None, None)

    # --- serialization ----------------------------------------------------

    def to_dict(self) -> dict:
        """The argument as a plain dict matching the team schema (`docs/aspic.md`)."""
        from .argument import Axiom, Premise, _Claim

        bn = self.bn
        solver = ExactSolver(bn)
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

        nodes = [{
            "id": ids[c],
            "type": type_of(c),
            "label": c.name,
            "desc": c.desc,
            "prior": float(c.prior),
            "posterior": float(solver.prob(c, 1)),
            "min_posterior": None,
            "max_posterior": None,
            "input_groups_sizes": None,
            "cpd_type": cpd_type(c),
            "revealable_to_judge": c.revealable_to_judge,
        } for c in claims]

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

        return {"version": SCHEMA_VERSION, "target": ids[self.target],
                "nodes": nodes, "edges": edges}

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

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

        arg = cls(by_id[data["target"]])
        arg._edge_meta = edge_meta
        return arg

    @classmethod
    def from_json(cls, s: str) -> "Argument":
        return cls.from_dict(json.loads(s))

    @classmethod
    def load(cls, path: str) -> "Argument":
        with open(path) as f:
            return cls.from_json(f.read())

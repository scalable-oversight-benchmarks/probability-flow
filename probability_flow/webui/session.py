"""The in-memory graph behind the web UI: one argument being built and explored.

A `GraphSession` wraps a single ASPIC `Conclusion` (the root) and the partial
argument growing around it — its causes above (`add_premise`) and, since a
target may have effects, the claims it feeds below (`add_effect`). It assigns
each claim a stable integer id (so the browser can refer to nodes across
requests), tracks evidence and the current
node positions, and turns the graph into the JSON the front end renders. Topology
changes return a warm-started `radial_frames` trajectory — the same Obsidian-style
settling the renderer animates — so the browser can play the layout into its new
shape. Inference and layout are entirely server-side; the browser only draws.
"""
from __future__ import annotations

import warnings
from typing import Optional

from ..aspic.argument import Axiom, Conclusion, Premise, _Claim
from ..aspic.compile import _ancestors, _reachable
from ..visualization.image import _NEUTRAL_EDGE, _lr_colormap, marginals
from ..visualization.layout import radial_frames, radial_positions

_KINDS = {"support", "rebut", "undermine", "strict"}


def _silent_compile(target):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # a bare root conclusion warns
        return target.compile()


class GraphSession:
    def __init__(self):
        self.reset()

    # --- identity ---------------------------------------------------------
    def _id(self, c: "_Claim") -> int:
        if c not in self._ids:
            self._ids[c] = self._next
            self._by_id[self._next] = c
            self._next += 1
        return self._ids[c]

    def _claims(self) -> list:
        return [c for c in _reachable(self.target) if isinstance(c, _Claim)]

    def _sync_ids(self) -> None:
        for c in self._claims():
            self._id(c)

    # --- lifecycle --------------------------------------------------------
    def reset(self, root_name: str = "Claim", prior: float = 0.5) -> None:
        self.target = Conclusion(root_name, prior=prior)
        self._ids: dict = {}
        self._by_id: dict = {}
        self._next = 0
        self.evidence: dict = {}
        self.positions: dict = {}
        self._sync_ids()
        self.positions = self._fresh_layout()

    def load(self, json_text: str) -> list:
        from ..aspic.handle import Argument
        arg = Argument.from_json(json_text)
        self.target = arg.target
        self._ids, self._by_id, self._next = {}, {}, 0
        self.evidence = {}
        self._sync_ids()
        self.positions = self._fresh_layout()
        return self.frames_to(self.positions)        # a settle-in animation

    # --- mutations --------------------------------------------------------
    def add_premise(self, target_id: int, name: str, kind: str,
                    lr: Optional[float], prior: float) -> list:
        if kind not in _KINDS:
            raise ValueError(f"unknown edge kind {kind!r}")
        parent = self._by_id[target_id]
        leaf = Premise(name or "premise", prior=prior)
        if kind == "support":
            parent.support(leaf, lr)
        elif kind == "rebut":
            parent.rebut(leaf, lr)
        elif kind == "undermine":
            parent.undermine(leaf, lr)
        else:
            parent.strict(leaf)
        return self._relayout()

    def add_effect(self, source_id: int, name: str, kind: str,
                   lr: Optional[float], prior: float) -> list:
        """Add a claim that the node `source_id` FEEDS — an effect of it: the
        new conclusion takes the node as a support / rebut / strict input, so
        the node's odds ratio acts on it, and observing it updates the node
        diagnostically. (`undermine` is an attack on a premise and does not
        apply: an effect is a conclusion.)"""
        if kind not in {"support", "rebut", "strict"}:
            raise ValueError(f"an effect takes a support, rebut or strict edge, not {kind!r}")
        source = self._by_id[source_id]
        effect = Conclusion(name or "effect", prior=prior)
        if kind == "support":
            effect.support(source, lr)
        elif kind == "rebut":
            effect.rebut(source, lr)
        else:
            effect.strict(source)
        return self._relayout()

    def set_lr(self, target_id: int, src_id: int, lr: Optional[float]) -> None:
        c = self._by_id[target_id]
        src = self._by_id[src_id]
        if lr is not None:
            lr = max(1e-6, float(lr))
        c._edges = [(s, (lr if s is src else old), k) for (s, old, k) in c._edges]

    def set_evidence(self, node_id: int, value: Optional[int]) -> None:
        c = self._by_id[node_id]
        if value is None:
            self.evidence.pop(c, None)
        else:
            self.evidence[c] = int(value)

    def set_prior(self, node_id: int, prior: float) -> None:
        self._by_id[node_id].prior = max(0.0, min(1.0, float(prior)))

    def set_desc(self, node_id: int, desc: str) -> None:
        self._by_id[node_id].desc = desc or None

    def move(self, node_id: int, x: float, y: float) -> None:
        self.positions[self._by_id[node_id]] = (float(x), float(y))

    # --- layout -----------------------------------------------------------
    def _fresh_layout(self) -> dict:
        return radial_positions(_silent_compile(self.target), self.target)

    def _relayout(self) -> list:
        """Recompute the layout warm-started from where it is now, returning the
        animation frames and adopting the settled positions."""
        prev = dict(self.positions)
        self._sync_ids()
        frames = radial_frames(_silent_compile(self.target), self.target,
                               init=prev or None)
        self.positions = dict(frames[-1])
        return self.frames_to(frames)

    def frames_to(self, frames) -> list:
        if isinstance(frames, dict):
            frames = [frames]
        return [{str(self._id(c)): [round(x, 4), round(y, 4)]
                 for c, (x, y) in fr.items()} for fr in frames]

    # --- serialization ----------------------------------------------------
    def _marginals(self, bn) -> dict:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return marginals(bn, self.evidence or None)

    def state(self) -> dict:
        bn = _silent_compile(self.target)
        claims = self._claims()
        self._sync_ids()
        belief = self._marginals(bn)
        lrs = [lr for c in claims for (_s, lr, _k) in c._edges if lr is not None]
        color_for_lr, _ = _lr_colormap(lrs or [1.0])

        def kind_of(c):
            if isinstance(c, Axiom):
                return "axiom"
            if isinstance(c, Premise):
                return "premise"
            return "conclusion"

        # the cause side is the target's ancestry; everything else joined to it
        # (its effects, their descendants and co-causes) is the effect side
        cause = {id(c) for c in _ancestors(self.target)}

        nodes = []
        for c in claims:
            x, y = self.positions.get(c, (0.0, 0.0))
            nodes.append({
                "id": self._id(c),
                "name": c.name,
                "kind": kind_of(c),
                "prior": round(float(c.prior), 4),
                "belief": (round(float(belief[c]), 4) if c in belief else None),
                "desc": c.desc,
                "x": round(float(x), 4),
                "y": round(float(y), 4),
                "observed": (self.evidence.get(c) if c in self.evidence else None),
                "is_root": c is self.target,
                "side": "cause" if id(c) in cause else "effect",
            })

        edges = []
        for c in claims:
            for (src, lr, kind) in c._edges:
                edges.append({
                    "src": self._id(src), "dst": self._id(c), "kind": kind,
                    "lr": (None if lr is None else round(float(lr), 4)),
                    "color": (_NEUTRAL_EDGE if lr is None else color_for_lr(lr)),
                    "pending": lr is None,
                })
            for src in c._strict:
                edges.append({"src": self._id(src), "dst": self._id(c),
                              "kind": "strict", "lr": None, "color": "#222222",
                              "pending": False})
            for (source, by) in c._undercuts:
                edges.append({"src": self._id(by), "dst": self._id(c),
                              "kind": "undercut", "lr": None, "color": "#7d3c98",
                              "pending": False})

        return {"nodes": nodes, "edges": edges, "complete": bn.is_complete,
                "target_id": self._id(self.target)}

    def node_detail(self, node_id: int) -> dict:
        c = self._by_id[node_id]
        bn = _silent_compile(self.target)
        belief = self._marginals(bn)
        incoming = [{"src": self._id(s), "src_name": s.name, "lr": lr, "kind": k}
                    for (s, lr, k) in c._edges]
        return {
            "id": node_id, "name": c.name, "kind": type(c).__name__.lower(),
            "prior": float(c.prior), "desc": c.desc,
            "belief": (float(belief[c]) if c in belief else None),
            "observed": self.evidence.get(c),
            "incoming": incoming,
        }

"""Lowering an ASPIC argument to a core `BayesianNetwork`. See `docs/aspic.md`.

`compile_argument(target)` collects the whole argument around the target — its
ancestors, its EFFECTS (claims that take the target as an input) and everything
those connect to, i.e. the weakly connected component over declared edges —
runs validation (raising on sign / axiom errors, warning on soft slips), lowers
each claim to core CPDs, then defers to the core compiler. The lowerings:

- premise / conclusion with only defeasible edges -> `IndependentEvidenceCPD`
  (a premise is just the zero-support case; an undermined premise gains an
  `lr < 1` input).
- a conclusion with strict edges -> parent-divorcing: a hidden `D` carries the
  defeasible part (or just the prior), and the conclusion becomes a leak-0
  `NoisyOr` over its strict inputs and `D`, each at activation 1.
- a conjunctive conclusion (`support_all`) -> the conclusion ITSELF becomes a
  `NoisyAnd` over its conjuncts, each at activation 1, with `leak` the rule's
  fallibility; its prior is ignored and it carries no other inputs (validated).
- an undercut on the `source -> C` edge -> a spliced `X = source AND NOT U`
  (`tau = 1`) replacing `source` on that edge, with multiple undercutters first
  combined by an upstream leak-0 `NoisyOr` into one `U`.
"""
from __future__ import annotations

import warnings

from ..core import BayesianNetwork, IndependentEvidenceCPD, Node, TabularCPD
from .argument import ArgumentWarning, _Claim


def compile_argument(target: "_Claim") -> "BayesianNetwork":
    claims = _reachable(target)
    _validate(claims)
    for c in claims:
        if isinstance(c, _Claim):
            _lower(c)
    # Every claim of the component is a compile root: the core closure only walks
    # inputs, so handing it the target alone would drop the target's effects.
    return BayesianNetwork.from_nodes([c for c in claims if isinstance(c, _Claim)])


# --- traversal -------------------------------------------------------------

def _upstream(c: "Node") -> list["Node"]:
    """The declared upstream sources of a claim: edge and strict sources plus any
    undercutters. Plain (non-claim) nodes are treated as leaves."""
    out: list["Node"] = []
    out.extend(src for src, _lr, _kind in getattr(c, "_edges", []))
    out.extend(getattr(c, "_strict", []))
    out.extend(by for _source, by in getattr(c, "_undercuts", []))
    for srcs, _leak, _rule in getattr(c, "_conjunctions", []):
        out.extend(srcs)
    return out


def _downstream(c: "Node") -> list["Node"]:
    """The claims `c` is a declared input of (its `_consumers`, kept by the edge
    methods on `_Claim`). Plain nodes keep no index and so have no consumers."""
    return list(getattr(c, "_consumers", []))


def _walk(start: "Node", step) -> list["Node"]:
    seen: dict[int, "Node"] = {}
    order: list["Node"] = []
    stack = [start]
    while stack:
        c = stack.pop()
        if id(c) in seen:
            continue
        seen[id(c)] = c
        order.append(c)
        stack.extend(step(c))
    return order


def _ancestors(node: "Node") -> list["Node"]:
    """`node` plus every node upstream of it through declared argument edges (the
    walk over inputs only), in a deterministic order. This is the branch that
    argues INTO `node`; use it for questions about a node's own evidence — the
    undercut disjointness check, the generator's within-branch sharing and cycle
    test — never to enumerate the argument, which since effects exist is wider
    than any one node's ancestry (see `_reachable`)."""
    return _walk(node, _upstream)


def _reachable(target: "Node") -> list["Node"]:
    """Every node of the argument `target` belongs to: the weakly connected
    component over declared argument edges, walked both ways — upstream through
    each claim's inputs and downstream through each claim's consumers. That is
    the target's ancestors, its effects (claims the target is an input of), the
    effects' own co-causes and their subtrees, and whatever else is joined to
    any of them. Deterministic order; dependency order is not promised here (the
    core compiler re-orders). Starting from any node of the component gives the
    same set."""
    return _walk(target, lambda c: _upstream(c) + _downstream(c))


def _is_undercutter(n: "Node") -> bool:
    """Whether `n` attacks some inference — appears as the `by` of an undercut
    on one of its consumers."""
    return any(u is n for k in _downstream(n)
               for _src, u in getattr(k, "_undercuts", []))


def _upstream_edges(c: "Node") -> list["Node"]:
    """`_upstream` without the undercutters: the sources of `c`'s own edges
    (defeasible, strict, conjunct). An undercutter attached to one of those
    edges is a separate side-debate, not part of `c`'s evidence."""
    out: list["Node"] = []
    out.extend(src for src, _lr, _kind in getattr(c, "_edges", []))
    out.extend(getattr(c, "_strict", []))
    for srcs, _leak, _rule in getattr(c, "_conjunctions", []):
        out.extend(srcs)
    return out


def _subgraph(by: "Node") -> list["Node"]:
    """The undercutter `by`'s own subgraph — its side-debate proper: its
    ancestry over edges, its effects (claims it feeds, and what those feed)
    and their ancestry over edges (co-causes). Undercut attachments are never
    crossed in either direction: the downstream walk does not step from a node
    into a conclusion it undercuts, so the subgraph stops at the attacked
    conclusion; and the ancestry walk does not step into an undercutter of an
    edge inside the subgraph — a NESTED undercutter's subgraph is its own,
    disjoint from this one, attached to it by that single undercut exactly as
    this one attaches to the main argument. Only `by` and its descendants are
    walked downward; a premise reached upstream is not, so a hand-built
    undercutter that shares a premise with the main argument (the case the
    disjointness check flags) does not pull the whole argument in. For an
    undercutter with no effects and no nested undercutters this is
    `_ancestors(by)`."""
    def below(c):
        return [k for k in _downstream(c)
                if not any(u is c for _src, u in getattr(k, "_undercuts", []))]

    seen: dict[int, "Node"] = {}
    order: list["Node"] = []
    for d in _walk(by, below):
        for n in _walk(d, _upstream_edges):
            if id(n) not in seen:
                seen[id(n)] = n
                order.append(n)
    return order


def _subgraph_leaves(by: "Node") -> set["Node"]:
    """The leaf premises anywhere in the undercutter's subgraph (its own
    ancestry AND the co-causes of its effects) — what the disjointness check
    compares against the attacked inference's premises."""
    return {n for n in _subgraph(by) if not _upstream(n)}


def _leaf_premises(c: "Node") -> set["Node"]:
    """The leaf premises (no incoming argument) upstream of `c`, for the undercut
    disjointness check."""
    out: set["Node"] = set()
    seen: set[int] = set()
    stack = [c]
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        ups = _upstream(n)
        if not ups:
            out.add(n)
        else:
            stack.extend(ups)
    return out


# --- validation ------------------------------------------------------------

def _validate(claims: list["Node"]) -> None:
    for c in claims:
        if not isinstance(c, _Claim):
            continue

        conjs = getattr(c, "_conjunctions", [])
        if conjs and (c._edges or c._strict or getattr(c, "_correlations", [])
                      or len(conjs) > 1):
            raise ValueError(
                f"{c.name!r} is conjunctive but carries other inputs (or more "
                "than one & group); a conjunctive conclusion takes only its & "
                "edges"
            )

        if (
            c.role == "conclusion"
            and not c._edges
            and not c._strict
            and not conjs
        ):
            warnings.warn(
                f"{c.name!r} is a conclusion with no incoming argument; a leaf "
                "should be a Premise.",
                ArgumentWarning,
                stacklevel=2,
            )

        edge_sources = {id(src) for src, _lr, _kind in c._edges}
        strict_sources = {id(s) for s in c._strict}
        # Every parent of `c`, not just the attacked source: an undercutter that
        # shares premises with a fellow parent (a co-cause of an effect, say) or
        # with another undercutter on the same node also closes a loop through
        # `c`, and the splice is exact only when the undercutter's branch is
        # disjoint from all of them.
        parents = [src for src, _lr, _kind in c._edges] + list(c._strict)
        for srcs, _leak, _rule in conjs:
            parents.extend(srcs)
        seen_pairs: set[tuple[int, int]] = set()
        for source, by in c._undercuts:
            if id(source) not in edge_sources and id(source) not in strict_sources:
                raise ValueError(
                    f"undercut on {c.name!r}: {source.name!r} is not a source of any "
                    "edge into it; undercut attacks an existing inference"
                )
            by_leaves = _subgraph_leaves(by)
            for other in parents:
                shared = _leaf_premises(other) & by_leaves
                if not shared:
                    continue
                names = ", ".join(sorted(p.name for p in shared))
                where = ("its attacked source" if other is source
                         else f"the fellow parent {other.name!r}")
                warnings.warn(
                    f"undercut on the {source.name!r} -> {c.name!r} edge: the "
                    f"undercutter {by.name!r} shares premise(s) {{{names}}} with "
                    f"{where}; the splice is exact only for disjoint branches.",
                    ArgumentWarning,
                    stacklevel=2,
                )
            for _source2, by2 in c._undercuts:
                pair = (min(id(by), id(by2)), max(id(by), id(by2)))
                if by2 is by or pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                shared = _subgraph_leaves(by2) & by_leaves
                if shared:
                    names = ", ".join(sorted(p.name for p in shared))
                    warnings.warn(
                        f"undercutters {by.name!r} and {by2.name!r} on {c.name!r} "
                        f"share premise(s) {{{names}}}; the splices are exact only "
                        "for disjoint branches.",
                        ArgumentWarning,
                        stacklevel=2,
                    )


# --- lowering --------------------------------------------------------------

def _and_not_cpd(x: "Node", e: "Node", u: "Node") -> "TabularCPD":
    """`X = 1` iff `E = 1` and `U = 0`; the `tau = 1` undercut splice."""
    # table[e][u] = P(X | e, u); only (E=1, U=0) yields X=1.
    table = [
        [[1.0, 0.0], [1.0, 0.0]],   # E=0: X=0 regardless of U
        [[0.0, 1.0], [1.0, 0.0]],   # E=1: U=0 -> X=1, U=1 -> X=0
    ]
    return TabularCPD(x, [e, u], table=table)


def _splice_for(c: "_Claim") -> dict[int, "Node"]:
    """Build the undercut splice node for each attacked source on `c`, keyed by the
    source's id. Multiple undercutters on one edge are OR-combined into one `U`."""
    grouped: dict[int, tuple["Node", list["Node"]]] = {}
    for source, u in c._undercuts:
        grouped.setdefault(id(source), (source, []))[1].append(u)

    splice: dict[int, "Node"] = {}
    for sid, (source, undercutters) in grouped.items():
        if len(undercutters) == 1:
            u_node = undercutters[0]
        else:
            u_node = Node(f"{c.name}/U[{source.name}]")
            u_node.noisy_or(leak=0.0)
            for u in undercutters:
                u_node.add_input(u, activation=1.0)
        x = Node(f"{source.name} (spliced)")
        x.set_cpd(_and_not_cpd(x, source, u_node))
        splice[sid] = x
    return splice


def _lower(c: "_Claim") -> None:
    """Set `c`'s core CPD (and any hidden helper nodes) from its declared edges.
    Idempotent: the CPD is rebuilt from scratch, so re-compiling is safe."""
    c._cpd = IndependentEvidenceCPD(c)  # reset for a clean, repeatable lowering

    # Conjunctive conclusion: the node ITSELF is the noisy-AND over its conjuncts
    # (no intermediate gate, no per-group lr; the prior is ignored). Validation
    # guarantees it carries nothing else, so the lowering ends here.
    conjunctions = getattr(c, "_conjunctions", [])
    if conjunctions:
        (srcs, leak, _rule), = conjunctions
        c.noisy_and(leak=leak)
        for src in srcs:
            c.add_input(src, activation=1.0)
        return

    splice = _splice_for(c)

    def resolve(src: "Node") -> "Node":
        return splice.get(id(src), src)

    defeasible = [(resolve(src), lr) for src, lr, _kind in c._edges]
    strict = [resolve(src) for src in c._strict]

    # `host` carries the defeasible inputs: the conclusion itself, or a hidden `D`
    # when strict edges divorce it (parent-divorcing).
    host = Node(f"{c.name}/defeasible", prior=c.prior) if strict else c

    for src, lr in defeasible:
        host.add_input(src, lr=lr)

    _apply_correlations(c, host, resolve)

    if strict:
        c.noisy_or(leak=0.0)
        for src in strict:
            c.add_input(src, activation=1.0)
        c.add_input(host, activation=1.0)


def _apply_correlations(c: "_Claim", host: "Node", resolve) -> None:
    """Lower `c`'s declared source correlations onto `host` — the core node that
    actually carries the defeasible inputs (the conclusion itself, or its hidden
    `/defeasible` node when strict edges divorced it). Uses `Node.correlate`
    explicitly: `c` overrides `correlate` with the argument-level declaration, so
    the core coupling must be reached through the base class."""
    for a, b, coupling in getattr(c, "_correlations", []):
        Node.correlate(host, resolve(a), resolve(b), coupling=coupling)

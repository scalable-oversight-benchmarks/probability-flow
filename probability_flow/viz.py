"""Looking at a graph.

Two views, because they answer different questions:

- `to_text(graph)` needs no dependencies and always works.  It is the one you
  reach for when something is wrong, because it shows the *parameters*.
- `render(graph)` draws the DAG with matplotlib, causes above effects.  It is the
  one you reach for to see the shape.

Both will show posteriors when the graph is complete, and both mark observed
variables, so you can see what the evidence did.
"""

from __future__ import annotations


def depths(graph) -> "dict[int, int]":
    """Longest path from a root to each variable: the drawing layer."""
    depth: "dict[int, int]" = {}
    for v in graph.topological_order():
        parents = graph._parents(v)
        depth[id(v)] = 1 + max((depth[id(p)] for p in parents), default=-1)
    return depth


def _observed_states(graph, observations) -> dict:
    """What is actually being conditioned on, as `{id(variable): state}`.

    Derived from `inference._observations`, deliberately, so the display cannot
    drift from the semantics. It used to be computed here three separate ways --
    the keys of the dict regardless of value, the recorded state of Evidence
    nodes only, and again inside the per-node note: and all three disagreed
    with inference in different cases: a `{v: None}` entry printed as observed
    while inference correctly treated it as unobserved, a plainly observed
    variable got no marker at all despite the beliefs being conditioned on it,
    and the note reported the recorded state rather than the one in force for
    this query.
    """
    from .inference import _observations

    by_id = {id(v): v for v in graph.variables}
    return {
        i: by_id[i].states[idx]
        for i, idx in _observations(graph, observations).items()
    }


def _beliefs(graph, observations):
    if not graph.is_complete:
        return None
    from .inference import _marginals
    return _marginals(graph, observations)


def _evidence_note(v, effective: dict) -> str:
    """A one-line note for an instrument.

    Deliberately total. `to_text` is the view you reach for when something is
    wrong, so it must not raise on a graph that is wrong. It used to call
    `likelihood_ratio` unconditionally, which crashed on every categorical
    instrument and on exactly the half-built graph a failed `add_evidence` used
    to leave behind.
    """
    from .evidence import Evidence

    if not isinstance(v, Evidence):
        return ""
    if id(v) in effective:
        state = f"observed {effective[id(v)]!r}"
    else:
        state = "unobserved"
    try:
        lr = f", LR {v.likelihood_ratio:.4g}"
    except Exception:
        lr = ""
    return f"  [observation of {v.about.name}{lr}, {state}]"


def to_text(graph, observations=None) -> str:
    """A plain-text view of the structure *and* the numbers."""
    lines = []
    title = graph.name or "causal graph"
    lines.append(f"{title}: {len(graph)} variables, {len(graph.edges())} edges")

    belief = _beliefs(graph, observations)
    effective = _observed_states(graph, observations)
    if not graph.is_complete:
        missing = ", ".join(repr(v.name) for v in graph.missing_cpds())
        lines.append(f"  incomplete: no CPD for: {missing}")

    for v in graph.topological_order():
        parents = graph._parents(v)
        origin = (
            "root (uncaused)" if not parents
            else "caused by " + ", ".join(repr(p.name) for p in parents)
        )
        mark = _evidence_note(v, effective)
        if not mark and id(v) in effective:
            mark = f"  [observed {effective[id(v)]!r}]"
        lines.append(f"\n  {v.name}  ({origin}){mark}")
        if belief is not None:
            d = belief[v]
            # One number for a binary node, as in the rows below. And %.4g
            # rather than %.4f, which rounded a rare thing to 0.0000 and its
            # complement to 1.0000 on the line above its own CPD.
            shown = (f"{d.probabilities[1]:.4g}" if v.is_binary else
                     ", ".join(f"{s}={p:.4g}"
                               for s, p in zip(v.states, d.probabilities)))
            lines.append(f"      P = {shown}")
        try:
            cpd = graph._cpd(v)
        except KeyError:
            lines.append("      (no CPD)")
            continue
        rows = list(cpd.as_table().rows())
        conditions = [_condition(cpd, a) for a, _ in rows]
        width = max((len(c) for c in conditions), default=0)
        for (assignment, dist), cond in zip(rows, conditions):
            # A binary node needs one number. P(true) is what P(X | ...) means
            # to everyone, and the complement is not worth a column.
            body = (f"{dist[1]:.4g}" if v.is_binary else
                    ", ".join(f"{s}:{p:.4g}" for s, p in zip(v.states, dist)))
            lines.append(f"      P({v.name!r} | {cond:<{width}}) = {body}")
    return "\n".join(lines)


def _condition(cpd, assignment) -> str:
    """`A=False, B=True ` -- each state padded to the widest of its own variable.

    Without the padding the `=` in a CPD listing lands in a different column on
    every row, because `True` is a character shorter than `False` and state
    names are rarely the same length.
    """
    if not cpd.parents:
        return "nothing"
    return ", ".join(
        f"{p.name!r}={str(p.states[i]):<{max(len(str(s)) for s in p.states)}}"
        for p, i in zip(cpd.parents, assignment)
    )


def render(graph, observations=None, ax=None, title=None):
    """Draw the DAG, causes above effects.  Returns the matplotlib axes.

    Observed variables get a heavy border; when the graph is complete each node
    shows P of its last state (P(true) for a binary variable).
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyArrowPatch
    except ImportError as e:   # pragma: no cover - depends on the environment
        raise ImportError(
            "render() needs matplotlib (pip install 'probability-flow[viz]'). "
            "to_text() works without it."
        ) from e

    layer = depths(graph)
    rows: "dict[int, list]" = {}
    for v in graph.topological_order():
        rows.setdefault(layer[id(v)], []).append(v)

    pos = {}
    for d, row in rows.items():
        for i, v in enumerate(row):
            pos[id(v)] = ((i + 1) / (len(row) + 1), -d)

    from .evidence import Evidence

    belief = _beliefs(graph, observations)
    effective = _observed_states(graph, observations)
    observed = set(effective)

    if ax is None:
        height = 1.6 * (max(rows) + 1) + 1
        _, ax = plt.subplots(figsize=(max(6, 2.4 * max(len(r) for r in rows.values())),
                                      height))

    for edge in graph.edges():
        x0, y0 = pos[id(edge.source)]
        x1, y1 = pos[id(edge.target)]
        ax.add_patch(FancyArrowPatch(
            (x0, y0 - 0.12), (x1, y1 + 0.12),
            arrowstyle="-|>", mutation_scale=14,
            color="#555555", linewidth=1.2, shrinkA=0, shrinkB=0,
        ))

    for v in graph.variables:
        x, y = pos[id(v)]
        is_obs = id(v) in observed
        is_ev = isinstance(v, Evidence)
        label = f"{v.label}?" if is_ev else v.name
        if is_ev and is_obs:
            label = f"{v.label} = {effective[id(v)]}"
        if belief is not None:
            probs = belief[v].probabilities
            if v.is_binary:
                # one number is unambiguous only because the states are the
                # Python literals: this is P(True).
                label += f"\n{probs[1]:.3f}"
            else:
                # never show a bare number for a multi-state variable: it
                # would read as "the" probability of a node that has several.
                width = max(len(str(st)) for st in v.states)
                label += "\n" + "\n".join(
                    f"{str(st):<{width}} {pr:.2f}" for st, pr in zip(v.states, probs)
                )
        ax.text(
            x, y, label, ha="center", va="center", fontsize=9, zorder=3,
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor="#ffe9b3" if is_obs else ("#f2f2f2" if is_ev else "#eef3fb"),
                edgecolor="#b8860b" if is_obs else ("#aaaaaa" if is_ev else "#7f9dc4"),
                linewidth=2.2 if is_obs else 1.0,
                linestyle="dashed" if (is_ev and not is_obs) else "solid",
            ),
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(-max(rows) - 0.6, 0.6)
    ax.axis("off")
    ax.set_title(title or graph.name or "")
    return ax

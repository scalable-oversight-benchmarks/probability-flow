"""A wide hunt for disagreement between the four inference implementations.

    uv run python tests/sweep.py 4000

Not collected by pytest, deliberately. The committed tests are the regression
net and run in under a second; this varies the generator's shape parameters as
well as its seed and is the actual search. Run it when the engine changes.

Its own seed is fixed, so the sweep is reproducible and any failure it reports
comes with the graph seed and shape needed to rebuild the counterexample.
"""
import os
import random
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from random_graphs import random_graph, random_observations  # noqa: E402
from test_engine_agreement import brute_force, reference_size  # noqa: E402

TOLERANCE = 1e-12
MAX_STATES = 1 << 14


def one(seed, shape):
    g = random_graph(seed, **shape)
    if reference_size(g) > MAX_STATES:
        return "skip", None
    obs = random_observations(seed, g)

    expected = brute_force(g, obs)
    if expected is None:
        try:
            g.marginals(obs)
        except ValueError as e:
            if "probability zero" in str(e):
                return "both refused", None
            return "wrong error", f"{e}"
        return "engine ANSWERED where reference found zero", None

    try:
        got = g.marginals(obs)
    except ValueError as e:
        return "engine REFUSED where reference answered", f"{e}"

    # The elimination core, on the same graph, against the same reference. Three
    # implementations; the sweep is where the pair that disagrees gets found.
    from probability_flow import eliminate
    try:
        elim = {v: eliminate.posterior(g, v, obs) for v in g.variables}
    except ValueError as e:
        return "ELIMINATION refused where reference answered", f"{e}"
    for v, want in expected.items():
        for state, (a, b) in zip(v.states, zip(elim[v].probabilities, want)):
            if abs(a - b) > TOLERANCE:
                return "ELIMINATION DISAGREES", (abs(a - b), (v.name, state, a, b))

    from probability_flow import junction
    try:
        tree = junction.marginals(g, obs)
    except ValueError as e:
        return "JUNCTION TREE refused where reference answered", f"{e}"
    if set(tree) != set(g.variables):
        return "JUNCTION TREE dropped a variable", sorted(
            v.name for v in set(g.variables) - set(tree))
    for v, want in expected.items():
        for state, (a, b) in zip(v.states, zip(tree[v].probabilities, want)):
            if abs(a - b) > TOLERANCE:
                return "JUNCTION TREE DISAGREES", (abs(a - b), (v.name, state, a, b))

    worst, where = 0.0, None
    for v, want in expected.items():
        have = got[v].probabilities
        if len(have) != len(want):
            return "state count", v.name
        for state, (a, b) in zip(v.states, zip(have, want)):
            if abs(a - b) > worst:
                worst, where = abs(a - b), (v.name, state, a, b)
    if worst > TOLERANCE:
        return "DISAGREE", (worst, where)
    return "ok", worst


def main(trials=4000):
    rng = random.Random(20260926)
    outcomes = {}
    worst_overall, worst_case = 0.0, None
    failures = []
    for t in range(trials):
        shape = dict(
            n_variables=rng.randint(3, 9),
            p_edge=rng.uniform(0.2, 0.85),
            max_parents=rng.randint(1, 4),
            p_evidence=rng.choice((0.0, 0.15, 0.35, 0.6)),
            zeros=rng.random() < 0.4,
        )
        seed = rng.randrange(1 << 30)
        try:
            kind, detail = one(seed, shape)
        except Exception:
            kind, detail = "EXCEPTION", traceback.format_exc()
        outcomes[kind] = outcomes.get(kind, 0) + 1
        if kind == "ok":
            if detail > worst_overall:
                worst_overall, worst_case = detail, (seed, shape)
        elif kind not in ("skip", "both refused"):
            failures.append((seed, shape, kind, detail))

    print(f"{trials} trials")
    for k, n in sorted(outcomes.items(), key=lambda kv: -kv[1]):
        print(f"  {k:45s} {n}")
    print(f"\nworst agreeing difference: {worst_overall:.3g}")
    if worst_case:
        print(f"  at seed {worst_case[0]} shape {worst_case[1]}")
    if failures:
        print(f"\n{len(failures)} FAILURES, first 5:")
        for seed, shape, kind, detail in failures[:5]:
            print(f"  seed={seed} shape={shape}\n    {kind}: {detail}")
    else:
        print("\nno disagreements")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4000)

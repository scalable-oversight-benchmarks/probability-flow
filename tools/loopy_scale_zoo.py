"""Loopy-BP error at scale, against an exact oracle that scales with it.

The original topology zoo (`tools/topology_zoo.py`) could only check loopy BP up
to ~15 nodes, because its oracle was the `2**n` `ExactSolver`. That left the
regime a loopy benchmark would actually live in — tens to hundreds of nodes —
uncharacterised, and grids / long cycles uncharacterised at any size.

`JunctionTreeSolver` is exact and costs `2**treewidth`, not `2**n`, so it is an
oracle at every size these graphs reach. This harness re-runs the zoo question
against it:

  * how does BP error grow with **size**, **circuit rank**, and **topology
    class**?
  * where does BP stay trustworthy, and where does it break?

    python tools/loopy_scale_zoo.py
"""
import random
import sys
import time
import warnings

sys.path.insert(0, ".")

from probability_flow import Node  # noqa: E402
from probability_flow.aspic import ArgumentGenerator, StructuralParams  # noqa: E402
from probability_flow.core import JunctionTreeSolver, LoopySolver  # noqa: E402
from probability_flow.metrics import circuit_rank, is_polytree  # noqa: E402


def gen_graph(seed, **kw):
    p = StructuralParams(**kw)
    g = ArgumentGenerator(random.Random(seed), p)
    for _ in range(p.n_support):
        g.add_support_branch()
    for _ in range(p.n_attack):
        g.add_attack_branch()
    return g.build()


def grid(k, lr=3.0):
    cells = {(0, 0): Node("g00")}
    for i in range(k):
        for j in range(k):
            if (i, j) == (0, 0):
                continue
            n = Node(f"g{i}{j}")
            for pi, pj in ((i - 1, j), (i, j - 1)):
                if pi >= 0 and pj >= 0:
                    n.add_input(cells[(pi, pj)], lr=lr)
            cells[(i, j)] = n
    sink = cells[(k - 1, k - 1)]
    return sink.compile(), sink


def long_cycle(length, lr=2.5):
    head = Node("c0")
    prev = head
    for i in range(1, length):
        n = Node(f"c{i}")
        n.add_input(prev, lr=lr)
        prev = n
    sink = Node("sink")
    sink.add_input(prev, lr=lr)
    sink.add_input(head, lr=lr)
    return sink.compile(), sink


def ladder(rungs, lr=3.0):
    """Two parallel chains cross-linked at every rung: many stacked 4-cycles."""
    a_prev = Node("a0")
    b_prev = Node("b0")
    sink = None
    for i in range(1, rungs):
        a, b = Node(f"a{i}"), Node(f"b{i}")
        a.add_input(a_prev, lr=lr)
        b.add_input(b_prev, lr=lr)
        a.add_input(b_prev, lr=1 / lr)          # the cross-link closes a cycle
        a_prev, b_prev = a, b
        sink = a
    tip = Node("tip")
    tip.add_input(a_prev, lr=lr)
    tip.add_input(b_prev, lr=lr)
    del sink
    return tip.compile(), tip


def measure(bn, target):
    jt = JunctionTreeSolver(bn)
    t0 = time.perf_counter()
    exact = jt.marginals()
    t_jt = time.perf_counter() - t0
    bp = LoopySolver(bn)
    t0 = time.perf_counter()
    approx = bp.marginals()
    t_bp = time.perf_counter() - t0
    worst = max(abs(exact[n][1] - approx[n][1]) for n in bn.nodes)
    root = abs(exact[target][1] - approx[target][1])
    return dict(width=jt.width, worst=worst, root=root, t_jt=t_jt, t_bp=t_bp,
                converged=bp.last_converged)


def main():
    warnings.simplefilter("ignore")

    print("=== generator graphs (within-branch sharing), by size ===")
    print(f"{'nodes':>6} {'rank':>5} {'width':>6} {'worst BP err':>13} "
          f"{'root err':>10} {'JT ms':>7} {'conv':>5}")
    rows = []
    for md, ns, na in ((3, 2, 1), (4, 3, 2), (5, 4, 2), (6, 5, 3), (7, 6, 4)):
        for seed in range(6):
            try:
                arg = gen_graph(seed, n_support=ns, n_attack=na, max_depth=md,
                                min_depth=max(1, md - 1), max_fanin=3,
                                fanin_prob=0.8, share_prob=0.9,
                                undercut_prob=0.15, undermine_prob=0.15)
            except Exception:
                continue
            bn = arg.bn
            if is_polytree(bn) or len(bn.nodes) > 400:
                continue
            st = measure(bn, arg.target)
            rows.append((len(bn.nodes), circuit_rank(bn), st))
            print(f"{len(bn.nodes):>6} {circuit_rank(bn):>5} {st['width']:>6} "
                  f"{st['worst']:>13.2e} {st['root']:>10.2e} "
                  f"{1000 * st['t_jt']:>7.1f} {str(st['converged']):>5}")
            break
    if rows:
        print(f"\n  -> worst BP error over {len(rows)} graphs "
              f"(up to {max(r[0] for r in rows)} nodes, rank "
              f"{max(r[1] for r in rows)}): "
              f"{max(r[2]['worst'] for r in rows):.2e}")

    print("\n=== hand-built families the generator cannot make ===")
    print(f"{'family':>12} {'nodes':>6} {'rank':>5} {'width':>6} "
          f"{'worst BP err':>13} {'JT ms':>7} {'conv':>5}")
    fams = ([(f"grid{k}", lambda k=k: grid(k)) for k in (3, 4, 5, 6)]
            + [(f"cycle{n}", lambda n=n: long_cycle(n)) for n in (8, 20, 40)]
            + [(f"ladder{r}", lambda r=r: ladder(r)) for r in (6, 12, 20)])
    worst_by_class = {}
    for name, make in fams:
        bn, target = make()
        st = measure(bn, target)
        cls = "".join(ch for ch in name if not ch.isdigit())
        worst_by_class[cls] = max(worst_by_class.get(cls, 0.0), st["worst"])
        print(f"{name:>12} {len(bn.nodes):>6} {circuit_rank(bn):>5} "
              f"{st['width']:>6} {st['worst']:>13.2e} "
              f"{1000 * st['t_jt']:>7.1f} {str(st['converged']):>5}")
    print("\n  worst BP error by class: "
          + ", ".join(f"{k} {v:.2e}" for k, v in sorted(worst_by_class.items())))


if __name__ == "__main__":
    main()

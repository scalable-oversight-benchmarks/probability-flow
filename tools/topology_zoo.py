"""Topology-zoo validation harness (reproduces docs/topology_zoo.md).

Sweep the generator's topology knobs (sharing, fan-in, branch counts, depth) over
many seeds, keep every graph small enough for the brute-force exact oracle, and
compare `LoopySolver` against it on every node marginal — no evidence and under a
few random leaf-evidence settings. Bucket the error by `circuit_rank` (0 == a
polytree, where loopy BP is provably exact). Pass a damping value to confirm it does
not change the fixed point.

    python tools/topology_zoo.py            # damping 0.0
    python tools/topology_zoo.py 0.5        # damping 0.5 (same errors, by design)

The exact oracle is `2**n` in the node count, so this caps graphs at MAX_BN_NODES;
larger loopy graphs are exactly the ones the exact solver cannot reach, which is the
point of trusting loopy BP at scale (see the doc).
"""
import itertools
import random
import sys
import warnings

import numpy as np

from probability_flow.aspic import ArgumentGenerator, StructuralParams
from probability_flow.core import LoopySolver
from probability_flow.metrics.loopiness import circuit_rank

MAX_BN_NODES = 15
SEEDS = 12


def build(seed, **kw):
    p = StructuralParams(**kw)
    g = ArgumentGenerator(random.Random(seed), p)
    for _ in range(p.n_support):
        g.add_support_branch()
    for _ in range(p.n_attack):
        g.add_attack_branch()
    return g.build()


def exact_all_marginals(bn, evidence):
    """P(node=1 | evidence) for every node via one joint enumeration; None if the
    evidence is impossible."""
    nodes = bn.nodes
    idx = {n: i for i, n in enumerate(nodes)}
    comp = [bn.compiled_cpd(n) for n in nodes]
    in_pos = [[idx[i] for i in c.inputs] for c in comp]
    tables = [c.log_table for c in comp]
    ev = {idx[n]: v for n, v in evidence.items()}
    p1 = np.zeros(len(nodes))
    Z = 0.0
    for asg in itertools.product((0, 1), repeat=len(nodes)):
        if any(asg[i] != v for i, v in ev.items()):
            continue
        lp = 0.0
        for ni in range(len(nodes)):
            lp += tables[ni][tuple(asg[p] for p in in_pos[ni]) + (asg[ni],)]
        w = np.exp(lp)
        Z += w
        for ni in range(len(nodes)):
            if asg[ni] == 1:
                p1[ni] += w
    if Z == 0.0:
        return None
    return {n: p1[idx[n]] / Z for n in nodes}


def compare(bn, target, *, damping, rng):
    loopy = LoopySolver(bn, damping=damping)
    leaves = [n for n in bn.nodes if not bn.compiled_cpd(n).inputs]
    ev_list = [{}]
    for _ in range(3):
        if leaves:
            k = rng.randint(1, min(2, len(leaves)))
            ev_list.append({n: rng.randint(0, 1) for n in rng.sample(leaves, k)})
    worst_node, root_errs, converged, iters_max = 0.0, [], True, 0
    for ev in ev_list:
        ex = exact_all_marginals(bn, ev)
        if ex is None:
            continue
        lm = loopy.marginals(ev)
        worst_node = max(worst_node, max(abs(ex[n] - lm[n][1]) for n in bn.nodes))
        root_errs.append(abs(ex[target] - lm[target][1]))
        converged = converged and loopy.last_converged
        iters_max = max(iters_max, loopy.last_iters)
    return dict(worst_node=worst_node, root_err=max(root_errs or [0.0]),
                converged=converged, iters=iters_max)


def cells():
    out = []
    for share in (0.0, 0.3, 0.6, 0.9):
        for fanin, fp in ((1, 0.0), (2, 0.6), (3, 0.8)):
            for ns, na in ((2, 1), (3, 2), (2, 2)):
                for md in (2, 3):
                    out.append(dict(n_support=ns, n_attack=na, max_depth=md,
                                    max_fanin=fanin, fanin_prob=fp, share_prob=share,
                                    undercut_prob=0.15, undermine_prob=0.15))
    return out


def main(damping=0.0):
    by_rank, total, skipped = {}, 0, 0
    worst = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kw in cells():
            for seed in range(SEEDS):
                try:
                    arg = build(seed, **kw)
                except Exception:
                    continue
                bn = arg.bn
                if len(bn.nodes) > MAX_BN_NODES:
                    skipped += 1
                    continue
                cr = circuit_rank(bn)
                st = compare(bn, arg.target, damping=damping, rng=random.Random(seed))
                by_rank.setdefault(cr, []).append(st)
                worst.append((st["worst_node"], cr, len(bn.nodes), st["converged"]))
                total += 1
    print(f"damping={damping}: {total} graphs evaluated, {skipped} too big for the oracle\n")
    print(f"{'rank':>5} | {'graphs':>6} | {'max node':>9} | {'mean node':>9} | "
          f"{'max root':>9} | {'conv':>5}")
    print("-" * 60)
    for cr in sorted(by_rank):
        rows = by_rank[cr]
        print(f"{cr:>5} | {len(rows):>6} | "
              f"{max(r['worst_node'] for r in rows):>9.2e} | "
              f"{np.mean([r['worst_node'] for r in rows]):>9.2e} | "
              f"{max(r['root_err'] for r in rows):>9.2e} | "
              f"{100 * np.mean([r['converged'] for r in rows]):>4.0f}%")
    worst.sort(reverse=True)
    print("\nworst 5 by node error:")
    for err, cr, nn, conv in worst[:5]:
        print(f"  err={err:.3e} rank={cr} nodes={nn} converged={conv}")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.0)

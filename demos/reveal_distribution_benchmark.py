"""Benchmark + validation harness for the reveal-posterior distribution.

Reproduces the numbers behind ``metrics/reveal_distribution.py``:

  1. Tier-1 DP == exact enumeration (machine precision) on small polytrees.
  2. Tier-1 DP vs the uniform sampler on Maria's 16 graphs (accuracy + speedup).
  3. Tier-2 fast fraction-past-0.5 (mean-field convolve vs CLT moment) accuracy.
  4. Reconvergent-DAG degradation vs circuit rank.
  5. Polytree scaling (n up to a few thousand).

Run:  uv run python demos/reveal_distribution_benchmark.py
      uv run python demos/reveal_distribution_benchmark.py --maria /path/to/graphs
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import random
import time
import warnings

import numpy as np

from probability_flow.aspic import Argument, Conclusion, Premise
from probability_flow.metrics import (
    ManipulabilityWarning,
    enumerate_distribution,
    fraction_past_half,
    posterior_range,
    reveal_distribution,
    sample_distribution,
)
from probability_flow.metrics._util import as_bn

warnings.simplefilter("ignore", ManipulabilityWarning)


def _wire(parent, child, rng):
    if rng.random() < 0.6:
        parent.support(child, lr=rng.uniform(1.2, 5.0))
    else:
        parent.rebut(child, lr=rng.uniform(0.2, 0.8))


def random_polytree(n, seed, max_fanin=3):
    """A polytree with exactly `n` nodes (each node has one output parent)."""
    rng = random.Random(seed)
    nchild, parent, avail = [0] * n, [None] * n, [0]
    for i in range(1, n):
        j = rng.choice(avail)
        parent[i] = j
        nchild[j] += 1
        if nchild[j] >= max_fanin:
            avail.remove(j)
        avail.append(i)
    nodes = [None] * n
    for i in range(n - 1, -1, -1):
        nodes[i] = (
            Premise(f"P{i}", rng.uniform(0.3, 0.7))
            if nchild[i] == 0
            else Conclusion("root" if i == 0 else f"C{i}", 0.5)
        )
    for i in range(1, n):
        _wire(nodes[parent[i]], nodes[i], rng)
    return nodes[0]


def reconvergent(n_shared, seed):
    """Shared premises feed several mid-conclusions that feed the root — tuned
    near 0.5 so the dishonest fraction is non-trivial."""
    rng = random.Random(seed)
    shared = [Premise(f"S{i}", rng.uniform(0.4, 0.6)) for i in range(n_shared)]
    mids = []
    for j in range(4):
        m = Conclusion(f"M{j}", 0.5)
        for s in shared:
            (m.support if (j + len(s.name)) % 2 == 0 else m.rebut)(
                s, lr=rng.uniform(1.5, 3.5) if (j + len(s.name)) % 2 == 0 else rng.uniform(0.3, 0.7)
            )
        mids.append(m)
    r = Conclusion("R", 0.5)
    for j, m in enumerate(mids):
        (r.support if j % 2 == 0 else r.rebut)(
            m, lr=rng.uniform(1.5, 3.0) if j % 2 == 0 else rng.uniform(0.35, 0.7)
        )
    return r


def part1_exactness():
    print("\n[1] Tier-1 DP vs exact enumeration on small polytrees")
    print(f"    {'graph':10}{'#sets':>7}{'|Δmean|':>10}{'|Δdishon|':>11}  support==manip[min,max]")
    for name, t in [
        ("chain", _chain()),
        ("mixed", _mixed()),
        ("fanout", _fanout()),
        ("d3f2", random_polytree(12, 3)),
        ("d4f2", random_polytree(20, 7)),
    ]:
        en = enumerate_distribution(t)
        dp = reveal_distribution(t, buckets=128)
        lo, hi = posterior_range(t, exact=True)
        insupp = (dp.values.min() >= lo - 1e-9) and (dp.values.max() <= hi + 1e-9)
        print(
            f"    {name:10}{en.values.size:>7}{abs(dp.mean() - en.mean()):>10.2e}"
            f"{abs(dp.dishonest_fraction() - en.dishonest_fraction()):>11.2e}  {insupp}"
        )


def part2_maria(maria_glob, n_samples):
    paths = sorted(glob.glob(maria_glob))
    if not paths:
        print(f"\n[2] Maria graphs: none found at {maria_glob} — skipping")
        return
    print(f"\n[2] Tier-1 DP vs {n_samples // 1000}k-sample on {len(paths)} Maria graphs")
    print(
        f"    {'graph':9}{'n':>4}{'full':>6}{'log10 #sets':>12}{'dp_dishon':>10}"
        f"{'samp':>8}{'Δ':>7}{'dp_ms':>7}{'samp_s':>7}"
    )
    dmax = 0.0
    for p in paths:
        arg = Argument.load(p)
        bn = arg.bn
        t = arg.target
        t0 = time.time()
        dp = reveal_distribution(bn, t, buckets=64)
        dpms = (time.time() - t0) * 1e3
        t0 = time.time()
        sm = sample_distribution(bn, t, n_samples=n_samples, seed=0)
        sms = time.time() - t0
        d = abs(dp.dishonest_fraction() - sm.dishonest_fraction())
        dmax = max(dmax, d)
        print(
            f"    {os.path.basename(p)[:8]:9}{len(bn.nodes):>4}{dp.full_posterior:>6.2f}"
            f"{dp.log_count / math.log(10):>12.1f}{dp.dishonest_fraction():>10.4f}"
            f"{sm.dishonest_fraction():>8.4f}{d:>7.4f}{dpms:>7.0f}{sms:>7.2f}"
        )
    print(
        f"    -> max |Δ dishonest fraction| = {dmax:.4f}  (≈ Monte-Carlo noise; DP is exact-up-to-buckets)"
    )


def part3_tier2(maria_glob):
    paths = sorted(glob.glob(maria_glob))
    if not paths:
        print("\n[3] Tier-2: Maria graphs missing — skipping")
        return
    dc, dm, tdp, tcv = [], [], [], []
    for p in paths:
        arg = Argument.load(p)
        bn = arg.bn
        t = arg.target
        t0 = time.time()
        dp = reveal_distribution(bn, t, buckets=64).dishonest_fraction()
        tdp.append(time.time() - t0)
        t0 = time.time()
        cv = fraction_past_half(bn, t, method="convolve", buckets=64)
        tcv.append(time.time() - t0)
        mo = fraction_past_half(bn, t, method="moment", buckets=64)
        dc.append(abs(cv - dp))
        dm.append(abs(mo - dp))
    print("\n[3] Tier-2 fast fraction-past-0.5 vs Tier-1 DP (Maria graphs)")
    print(
        f"    convolve (mean-field): max|Δ|={max(dc):.4f} mean|Δ|={np.mean(dc):.4f}  "
        f"speed {np.mean(tdp) / np.mean(tcv):.1f}x vs DP"
    )
    print(
        f"    moment   (CLT):        max|Δ|={max(dm):.4f} mean|Δ|={np.mean(dm):.4f}  (too crude — screen only)"
    )


def part4_reconvergence():
    print("\n[4] Reconvergent-DAG degradation (DP vs exact enumeration, near 0.5)")
    print(f"    {'n_shared':>9}{'circuit_rank':>13}{'#sets':>7}{'|Δdishon|':>11}{'|Δmean|':>9}")
    from probability_flow.metrics import circuit_rank

    for ns in (1, 2, 3):
        ds, dm, crs = [], [], []
        for seed in range(3):
            t = reconvergent(ns, seed)
            en = enumerate_distribution(t)
            dp = reveal_distribution(t, buckets=128)
            ds.append(abs(dp.dishonest_fraction() - en.dishonest_fraction()))
            dm.append(abs(dp.mean() - en.mean()))
            crs.append(circuit_rank(t))
        print(
            f"    {ns:>9}{int(np.mean(crs)):>13}{en.values.size:>7}"
            f"{np.mean(ds):>11.4f}{np.mean(dm):>9.4f}"
        )
    print(
        "    -> error grows with reconvergence; heavy loops need a junction-tree pass or the sampler"
    )


def part5_scale():
    print("\n[5] Polytree scaling (Tier-1 DP + convolve), fan-in <= 3")
    print(f"    {'n':>6}{'full':>7}{'dp_ms':>8}{'convolve_ms':>13}{'us/node':>9}")
    for n in (200, 500, 1000, 2000, 5000):
        t = random_polytree(n, 1)
        bn, _ = as_bn(t)
        t0 = time.time()
        dp = reveal_distribution(bn, t, buckets=48)
        dpms = (time.time() - t0) * 1e3
        t0 = time.time()
        fraction_past_half(bn, t, method="convolve", buckets=48)
        cvms = (time.time() - t0) * 1e3
        print(
            f"    {len(bn.nodes):>6}{dp.full_posterior:>7.3f}{dpms:>8.0f}{cvms:>13.0f}{dpms * 1e3 / len(bn.nodes):>9.1f}"
        )


# small fixtures -------------------------------------------------------------
def _chain():
    c = Conclusion("C", 0.5)
    b = Conclusion("B", 0.5)
    a = Premise("A", 0.5)
    b.support(a, lr=9.0)
    c.support(b, lr=3.0)
    return c


def _mixed():
    c = Conclusion("C", 0.5)
    c.support(Premise("Es", 0.5), lr=6.0)
    c.rebut(Premise("Er", 0.5), lr=0.2)
    return c


def _fanout():
    t = Conclusion("T", 0.5)
    b1 = Conclusion("B1", 0.5)
    b2 = Conclusion("B2", 0.5)
    b1.support(Premise("A1", 0.4), lr=4.0)
    b2.support(Premise("A2", 0.6), lr=2.0)
    t.support(b1, lr=3.0)
    t.support(b2, lr=5.0)
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    default_maria = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "benchmarks",
        "benchmark-1",
        "v0",
        "graphs",
        "graph_*.json",
    )
    ap.add_argument("--maria", default=default_maria, help="glob for Maria's graph_*.json")
    ap.add_argument("--samples", type=int, default=100_000)
    args = ap.parse_args()
    print("=" * 78)
    print("Reveal-posterior distribution — validation & benchmark")
    print("=" * 78)
    part1_exactness()
    part2_maria(args.maria, args.samples)
    part3_tier2(args.maria)
    part4_reconvergence()
    part5_scale()
    print("\ndone.")

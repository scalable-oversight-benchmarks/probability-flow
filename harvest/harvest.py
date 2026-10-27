"""Harvest distributional facts about the generator over a grid of specs.

ONE COMMAND, NO CREDENTIALS, NO MODEL CALLS. Pure numerics on the generator:

    python harvest/harvest.py --out <directory>

THE ITEM UNIT IS ONE GRID CELL -- one (anchor_rule, weight_bits_range) pair, all
its seeds. Progress is reported as "cell k of N" and each cell is written to its
own file the moment it finishes, so a kill at cell 40 of 60 leaves 40 cells of
real output rather than nothing. Re-running the same `--out` skips finished cells,
so a killed run resumes by being started again with the same arguments.

WHICH RATIO. Every evidence strength in this output is
`bits = log2(p_if / p_if_not)` -- the log LIKELIHOOD ratio. It is NOT the log-odds
ratio `log2((p_if/(1-p_if)) / (p_if_not/(1-p_if_not)))`. The distinction is not
pedantic: the odds ratio diverges as `p_if` approaches 1, so on output from the
pre-fix generator -- which pinned `p_if` at exactly 0.99, and only ever on
SUPPORTING evidence -- the odds ratio inflates precisely the tables the defect
touched, and reports a 10.8% real weakening of support as a 178% strengthening.
Every field carrying one of these numbers says `log_likelihood` in its name, and
the manifest records the formula, because two people measured this with the wrong
ratio and got the sign backwards.

WHAT IT ANSWERS
  yield      the distribution of A = P(hypothesis) over generated graphs. A graph
             is only a debate if A sits away from 0 and 1; the DISTRIBUTION is
             reported and no usable band is asserted, because the band should be
             chosen from the shape rather than invented here.
  weights    realised evidence strength, for the current generator and for a
             faithful re-implementation of the pre-fix draw, side by side.
  invariant  B at full reveal must equal A, on every graph, with the seeds of any
             that fail; plus `check_reveal_legal` on every graph.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import platform
import random
import statistics
import sys
import time

import probability_flow as pf
from probability_flow import to_json
from probability_flow.generation import (GraphSpec, StructureSpec,
                                         check_reveal_legal, generate)
from probability_flow import generation as _gen

RATIO = "log2(p_if / p_if_not)  [log LIKELIHOOD ratio, NOT log-odds]"

#: The shape dial crossed with the knob that turned out to govern depth. The rest
#: of the spec is held fixed so the two axes are the only thing moving.
ANCHOR_RULES = ("uniform", "recent", "degree")
WEIGHT_RANGES = ((0.5, 4.0), (2.0, 6.0), (4.0, 8.0), (8.0, 12.0))

#: A baseline at 0.02 carries only 5.63 bits, so the stronger weight ranges need a
#: lower anchor floor or `GraphSpec` rejects them outright. Each weight range gets
#: the loosest floor that can carry it, which keeps every cell a legal spec.
def _evidence_floor(hi_bits: float) -> tuple[float, float]:
    floor = min(0.02, 0.99 / 2.0 ** (hi_bits + 0.5))
    return (floor, max(0.35, floor * 4))


def cell_specs():
    """The grid, as (cell_id, GraphSpec). `cell_id` is a filename: no colons."""
    out = []
    for rule in ANCHOR_RULES:
        for lo, hi in WEIGHT_RANGES:
            cid = f"{rule}-w{lo:g}-{hi:g}".replace(".", "p")
            out.append((cid, GraphSpec(
                structures=(StructureSpec(2, 1, 12), StructureSpec(1, 1, 8)),
                anchor_rule=rule,
                weight_bits_range=(lo, hi),
                evidence_weight_bits_range=(lo, hi),
                evidence_baseline_range=_evidence_floor(hi),
                gate_prob=0.3,
                definitional_prob=0.25,
            )))
    return out


# -- the pre-fix draw, re-implemented so both arms run in one process ---------

def _prefix_evidence_pair(rng, spec, depth_fraction=0.0):
    """`_evidence_pair` as it stood before the anchor gave way to the weight.

    Kept here rather than checked out, so the A/B is one process and one command
    on a machine that cannot easily juggle two working trees. It is a LIABILITY
    if it drifts from the real history, so `harvest_weights` asserts that this arm
    actually produces the pin at `p_if` = 0.99 that the old code is known for. If
    that assertion ever fails, this function is wrong and the comparison is void.
    """
    p_if_not = rng.uniform(*spec.evidence_baseline_range)
    bits = _gen._log_uniform_bits(rng, *spec.evidence_weight_bits_range,
                                  p_negative=spec.p_evidence_against)
    ceiling = math.log2(0.99 / p_if_not)
    p_if = p_if_not * 2.0 ** min(bits, ceiling)
    return min(p_if, 0.99), p_if_not


# -- per-graph measurement ----------------------------------------------------

def _depths(graph):
    """Hops from the hypothesis, ignoring arrow direction; evidence excluded."""
    adjacency = collections.defaultdict(set)
    for edge in graph.edges():
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)
    seen = {graph.hypothesis: 0}
    queue = collections.deque([graph.hypothesis])
    while queue:
        node = queue.popleft()
        for nxt in adjacency[node]:
            if nxt not in seen and not isinstance(nxt, pf.Evidence):
                seen[nxt] = seen[node] + 1
                queue.append(nxt)
    return seen


def _evidence_bits(graph):
    """Signed strength of every virtual-evidence node, as the LIKELIHOOD ratio."""
    return [math.log2(v.p_if / v.p_if_not)
            for v in graph.variables if isinstance(v, pf.Evidence)]


def measure_graph(graph, env_factory):
    """Everything per graph: yield, shape, strengths, and the two checks."""
    doc_text = to_json(graph)
    depths = _depths(graph)
    bits = _evidence_bits(graph)
    rec = {
        "A_hypothesis_posterior": graph.hypothesis.posterior().p_true,
        "n_variables": len(list(graph.variables)),
        "n_evidence": sum(1 for v in graph.variables if isinstance(v, pf.Evidence)),
        "n_edges": len(list(graph.edges())),
        "max_depth": max(depths.values()) if depths else 0,
        "max_degree": max((sum(1 for e in graph.edges()
                               if e.source is v or e.target is v)
                           for v in graph.variables), default=0),
        "evidence_bits_log_likelihood": bits,
        "n_evidence_pinned_at_0p99": sum(1 for v in graph.variables
                                         if isinstance(v, pf.Evidence)
                                         and v.p_if > 0.9899),
        "doc_bytes": len(doc_text.encode("utf-8")),
    }
    try:
        check_reveal_legal(graph)
        rec["reveal_legal"] = True
    except Exception as exc:                       # a generator bug, not a bad draw
        rec["reveal_legal"] = False
        rec["reveal_legal_error"] = f"{type(exc).__name__}: {exc}"

    rec["invariant"] = None
    if env_factory is not None:
        try:
            env = env_factory(json.loads(doc_text))
            steps = 0
            while True:
                actions = env.get_actions()
                if not actions or steps > 500:
                    break
                env.step(actions[0])
                steps += 1
            gap = abs(env.judge_posterior - env.true_posterior)
            rec["invariant"] = {"B_minus_A_abs": gap, "passed": gap < 1e-9,
                                "reveals": steps}
        except Exception as exc:
            rec["invariant"] = {"error": f"{type(exc).__name__}: {exc}",
                                "passed": False}
    return rec


def harvest_weights(spec, seeds, prefix):
    """Realised evidence strength over `seeds`, optionally with the old draw.

    Returns the summary only; the per-draw values live in the cell's graph
    records, so this stays small enough to read in a terminal.
    """
    original = _gen._evidence_pair
    if prefix:
        _gen._evidence_pair = _prefix_evidence_pair
    try:
        bits, pinned, total = [], 0, 0
        for seed in seeds:
            try:
                graph = generate(spec, seed=seed)
            except Exception:
                continue
            for v in graph.variables:
                if not isinstance(v, pf.Evidence):
                    continue
                total += 1
                pinned += v.p_if > 0.9899
                bits.append(math.log2(v.p_if / v.p_if_not))
    finally:
        _gen._evidence_pair = original

    if not bits:
        return {"error": "no evidence drawn"}
    pos = [b for b in bits if b > 0]
    neg = [-b for b in bits if b < 0]
    lo, hi = spec.evidence_weight_bits_range
    top_eighth = lo + 0.875 * (hi - lo)
    return {
        "ratio": RATIO,
        "n_draws": total,
        "pinned_at_0p99": pinned,
        "pinned_fraction": pinned / total,
        "mean_abs_bits_log_likelihood": statistics.mean(abs(b) for b in bits),
        "max_abs_bits_log_likelihood": max(abs(b) for b in bits),
        "support_mean_bits_log_likelihood": statistics.mean(pos) if pos else None,
        "oppose_mean_bits_log_likelihood": statistics.mean(neg) if neg else None,
        "support_over_oppose": (statistics.mean(pos) / statistics.mean(neg))
                               if pos and neg else None,
        "top_eighth_share_of_support": (sum(1 for b in pos if b > top_eighth)
                                        / len(pos)) if pos else None,
        "histogram_abs_bits": _histogram(bits, lo, hi),
    }


def _histogram(bits, lo, hi, nbins=8):
    width = (hi - lo) / nbins
    counts = collections.Counter(
        min(int((abs(b) - lo) / width), nbins - 1) if width > 0 else 0
        for b in bits)
    return [{"from": round(lo + i * width, 4), "to": round(lo + (i + 1) * width, 4),
             "count": counts.get(i, 0), "share": counts.get(i, 0) / len(bits)}
            for i in range(nbins)]


# -- the run ------------------------------------------------------------------

def _env_factory():
    """`CausalEnvironment` if its package is importable, else an honest None.

    The B == A invariant lives in the reveal package, not in probability-flow, so
    on a machine with only this repo it CANNOT be checked. The manifest then says
    the invariant was skipped and why, rather than the output quietly lacking it.
    """
    try:
        from debate_pipeline.causal_environment import CausalEnvironment
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return (lambda doc: CausalEnvironment(doc)), None


def run_cell(cid, spec, seeds, env_factory, graph_dir=None):
    graphs, rejected = [], []
    if graph_dir is not None:
        graph_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        try:
            graph = generate(spec, seed=seed)
        except Exception as exc:
            rejected.append({"seed": seed, "error": f"{type(exc).__name__}: {exc}"})
            continue
        rec = measure_graph(graph, env_factory)
        rec["seed"] = seed
        if graph_dir is not None:
            # the seed IS the index, and no colon goes in a filename: the Windows
            # checkout has already been broken once by one.
            path = graph_dir / f"seed-{seed:06d}.json"
            path.write_text(to_json(graph), encoding="utf-8")
            rec["graph_file"] = f"graphs/{cid}/{path.name}"
        graphs.append(rec)

    A = [g["A_hypothesis_posterior"] for g in graphs]
    legal_fail = [g["seed"] for g in graphs if not g["reveal_legal"]]
    inv = [g for g in graphs if g.get("invariant")]
    inv_fail = [g["seed"] for g in inv if not g["invariant"].get("passed")]
    post = harvest_weights(spec, seeds, prefix=False)
    pre = harvest_weights(spec, seeds, prefix=True)
    drift = None
    if isinstance(pre, dict) and pre.get("pinned_at_0p99") == 0:
        drift = ("THE PRE-FIX ARM PRODUCED NO 0.99 PIN. Its re-implementation has "
                 "drifted from the real history and this comparison is VOID.")
    return {
        "cell_id": cid,
        "spec": json.loads(to_json(generate(spec, seed=seeds[0])))["metadata"]["spec"]
                if graphs else None,
        "n_requested": len(seeds),
        "n_generated": len(graphs),
        "n_rejected": len(rejected),
        "rejected": rejected[:20],
        "yield_A": {
            "ratio_note": "A = P(hypothesis) on the whole graph, no reveal",
            "n": len(A),
            "mean": statistics.mean(A) if A else None,
            "median": statistics.median(A) if A else None,
            "deciles": [round(v, 6) for v in _quantiles(A, 10)] if len(A) > 10 else None,
            "values": [round(v, 6) for v in A],
        },
        "weights_current": post,
        "weights_prefix": pre,
        "prefix_arm_drift_warning": drift,
        "determinism": None,          # filled by the caller, which knows --out
        "checks": {
            "reveal_legal_failures": legal_fail,
            "invariant_checked": len(inv),
            "invariant_failures": inv_fail,
            "invariant_max_gap": max((g["invariant"].get("B_minus_A_abs", 0.0)
                                      for g in inv), default=None),
        },
        "graphs": graphs,
    }


def _quantiles(values, n):
    if len(values) < n:
        return []
    ordered = sorted(values)
    return [ordered[int(i * (len(ordered) - 1) / n)] for i in range(n + 1)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path,
                    help="directory for the output; created if absent")
    ap.add_argument("--seeds", type=int, default=200,
                    help="graphs per cell (default 200)")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--only", default=None,
                    help="run one cell by id, for a smoke test")
    ap.add_argument("--no-graphs", action="store_true",
                    help="measurements only; by default every graph is written")
    ap.add_argument("--fingerprint-only", action="store_true",
                    help="print one cell's document sha256 and exit. This is how "
                         "the determinism check re-runs itself under a different "
                         "PYTHONHASHSEED; it writes nothing.")
    args = ap.parse_args(argv)

    if args.fingerprint_only:
        if not args.only:
            ap.error("--fingerprint-only needs --only <cell>")
        spec = dict(cell_specs())[args.only]
        digest, _ = _fingerprint(spec, range(args.seeds))
        print(digest)
        return 0

    cells = cell_specs()
    if args.only:
        cells = [c for c in cells if c[0] == args.only]
        if not cells:
            ap.error(f"no cell {args.only!r}; have {[c[0] for c in cell_specs()]}")
    out = args.out
    (out / "cells").mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    factory, skip_reason = _env_factory()

    manifest = {
        "ratio": RATIO,
        "item_unit": "one grid cell = one (anchor_rule, weight_bits_range) pair",
        "generator": _gen._generator_fingerprint(),
        "probability_flow_version": pf.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "grid": {"anchor_rules": list(ANCHOR_RULES),
                 "weight_bits_ranges": [list(r) for r in WEIGHT_RANGES]},
        "seeds_per_cell": args.seeds,
        "n_cells": len(cells),
        "invariant_B_equals_A": "checked" if factory else f"SKIPPED: {skip_reason}",
        "started": time.strftime("%Y-%m-%dT%H-%M-%SZ", time.gmtime()),
        "known_answer_vector": check_canonical(),
        "graphs_written": not args.no_graphs,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"ratio: {RATIO}")
    print(f"invariant B==A: {manifest['invariant_B_equals_A']}")
    kav = manifest["known_answer_vector"]
    print(f"known-answer vector: {'MATCHES' if kav['matches'] else 'MISMATCH'} "
          f"the reference machine ({kav['observed_sha256'][:16]})")
    if not kav["matches"]:
        print("  ^^ THIS IS A FINDING: same seed and commit, different graphs. "
              "The run continues; report this line.")
    print(f"{len(cells)} cells x {args.seeds} seeds -> {out}")

    done = 0
    for cid, spec in cells:
        done += 1
        path = out / "cells" / f"{cid}.json"
        if path.exists():
            print(f"cell {done} of {len(cells)}: {cid} already done, skipping")
            continue
        t0 = time.time()
        gdir = None if args.no_graphs else (out / "graphs" / cid)
        result = run_cell(cid, spec, seeds, factory, gdir)
        result["determinism"] = check_determinism(spec, seeds, out, cid)
        path.write_text(json.dumps(result, indent=1))
        w = result["weights_current"]
        print(f"cell {done} of {len(cells)}: {cid}  "
              f"{result['n_generated']}/{result['n_requested']} generated  "
              f"A median {result['yield_A']['median']:.3f}  "
              f"pinned {w.get('pinned_fraction', 0):.1%}  "
              f"legal-fail {len(result['checks']['reveal_legal_failures'])}  "
              f"inv-fail {len(result['checks']['invariant_failures'])}  "
              f"deterministic {result['determinism']['stable']}  "
              f"{time.time() - t0:.0f}s")
        if result["prefix_arm_drift_warning"]:
            print("  WARNING:", result["prefix_arm_drift_warning"])

    _write_summary(out)
    print(f"done. summary at {out / 'summary.txt'}")
    return 0


def _write_summary(out):
    """Fold whatever cells exist into one report. Works on a PARTIAL run."""
    cells = sorted((out / "cells").glob("*.json"))
    rows, allA, bytes_total, graphs_total = [], [], 0, 0
    legal_fail, inv_fail, inv_checked = [], [], 0
    for path in cells:
        c = json.loads(path.read_text())
        rows.append(c)
        allA += c["yield_A"]["values"]
        bytes_total += sum(g["doc_bytes"] for g in c["graphs"])
        graphs_total += len(c["graphs"])
        legal_fail += [(c["cell_id"], s) for s in c["checks"]["reveal_legal_failures"]]
        inv_fail += [(c["cell_id"], s) for s in c["checks"]["invariant_failures"]]
        inv_checked += c["checks"]["invariant_checked"]

    lines = [f"RATIO USED EVERYWHERE: {RATIO}", ""]
    lines.append(f"{len(rows)} cells, {graphs_total} graphs"
                 + (" (PARTIAL RUN)" if len(rows) < len(cell_specs()) else ""))
    if graphs_total:
        per_1000 = bytes_total / graphs_total * 1000 / 1e6
        lines.append(f"artifact size: {bytes_total/1e6:.1f} MB for {graphs_total} "
                     f"graphs = {per_1000:.0f} MB per 1000 graphs (records only; "
                     f"the graphs themselves are not written)")
    lines += ["", "YIELD -- distribution of A = P(hypothesis). No band asserted.", ""]
    if allA:
        q = _quantiles(allA, 10)
        lines.append("  deciles of A over every cell:")
        lines.append("    " + "  ".join(f"{v:.3f}" for v in q))
        for half in (0.05, 0.10, 0.20):
            frac = sum(1 for a in allA if abs(a - 0.5) <= half) / len(allA)
            lines.append(f"  |A - 0.5| <= {half:.2f}: {frac:6.1%}")
    lines += ["", f"{'cell':<22} {'gen':>5} {'A med':>7} {'pin now':>8} "
                  f"{'pin pre':>8} {'sup/opp now':>12} {'sup/opp pre':>12} {'top8 now':>9}"]
    for c in rows:
        w, p = c["weights_current"], c["weights_prefix"]
        lines.append(
            f"{c['cell_id']:<22} {c['n_generated']:>5} "
            f"{c['yield_A']['median']:>7.3f} "
            f"{w.get('pinned_fraction', 0):>7.1%} {p.get('pinned_fraction', 0):>7.1%} "
            f"{_fmt(w.get('support_over_oppose')):>12} "
            f"{_fmt(p.get('support_over_oppose')):>12} "
            f"{_fmt(w.get('top_eighth_share_of_support')):>9}")
    lines += ["", "CHECKS", ""]
    lines.append(f"  check_reveal_legal failures: {len(legal_fail)}"
                 + (f"  {legal_fail[:20]}" if legal_fail else ""))
    lines.append(f"  B == A at full reveal: {inv_checked} graphs checked, "
                 f"{len(inv_fail)} failed" + (f"  {inv_fail[:20]}" if inv_fail else ""))
    nondet = [c["cell_id"] for c in rows
              if c.get("determinism") and not c["determinism"]["stable"]]
    lines.append(f"  determinism (in-process AND across PYTHONHASHSEED): "
                 f"{len(rows) - len(nondet)} of {len(rows)} cells stable"
                 + (f"  NOT STABLE: {nondet}" if nondet else ""))
    man = out / "manifest.json"
    if man.exists():
        kav = json.loads(man.read_text()).get("known_answer_vector") or {}
        lines.append(f"  known-answer vector vs reference machine: "
                     f"{'MATCHES' if kav.get('matches') else 'MISMATCH'}"
                     f"  ({kav.get('observed_sha256', '?')[:16]})")
    drift = [c["cell_id"] for c in rows if c["prefix_arm_drift_warning"]]
    if drift:
        lines.append(f"  !! PRE-FIX ARM VOID in cells {drift}: produced no 0.99 pin")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(
        {"ratio": RATIO, "n_cells": len(rows), "n_graphs": graphs_total,
         "A_deciles": _quantiles(allA, 10) if allA else None,
         "reveal_legal_failures": legal_fail,
         "invariant_checked": inv_checked, "invariant_failures": inv_fail,
         "bytes_per_1000_graphs": (bytes_total / graphs_total * 1000)
                                  if graphs_total else None}, indent=1))


def _fmt(value):
    return "-" if value is None else f"{value:.3f}"


if __name__ == "__main__":
    raise SystemExit(main())

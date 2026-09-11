"""Masked batch queries: `bn.masked_query(target)` must answer subset
posteriors exactly as if the sub-network had been rebuilt over the subset.

Parity battery per the masking contract (core/bp/masked.py):
- all-present rows match `LoopySolver.prob` to numerical precision;
- random target-rooted subsets of generated arguments (undercuts, strict
  edges, axioms, conjunctions, loops) match a genuine `from_dict` rebuild of
  the sub-argument solved by the scalar solver;
- the wide-fan-in bucketed path stays consistent with the scalar messages;
- `batch` rows agree with one-at-a-time `posterior` calls;
- invalid masks fail loudly.
"""
import random
import warnings

import numpy as np
import pytest

from probability_flow import LoopySolver, Node
from probability_flow.aspic import Argument, StructuralParams, generate
from probability_flow.aspic.argument import ArgumentWarning

warnings.filterwarnings("ignore", category=ArgumentWarning)


# --- sub-argument surgery on the serialized dict ---------------------------

def subdict(data, keep):
    """The induced sub-argument dict on claim ids `keep`: absent nodes vanish,
    edges to/from them vanish, undercutter lists and conjunction sources are
    filtered. A conjunctive target (which IS the noisy-AND) keeps its group only
    while >= 2 conjuncts survive; with fewer it cannot be expressed, so the
    target itself is dropped — equivalent to the masked semantics for zero
    survivors, where the node is pinned off and contributes nothing through its
    lr edge (the one-survivor case is NOT equivalent; callers skip it via
    `has_lone_conjunct`)."""
    keep = set(keep)
    for c in data.get("conjunctions", []):
        if (c["target"] in keep
                and len([s for s in c["sources"] if s in keep]) < 2):
            keep.discard(c["target"])
    out = dict(data)
    out["nodes"] = [n for n in data["nodes"] if n["id"] in keep]
    edges = []
    for e in data["edges"]:
        if e["source"] in keep and e["target"] in keep:
            e2 = dict(e)
            if e2.get("undercutter_ids"):
                e2["undercutter_ids"] = [u for u in e2["undercutter_ids"]
                                         if u in keep]
            edges.append(e2)
    out["edges"] = edges
    conjs = [
        {**c, "sources": [s for s in c["sources"] if s in keep]}
        for c in data.get("conjunctions", [])
        if c["target"] in keep
        and len([s for s in c["sources"] if s in keep]) >= 2
    ]
    # A kept node that the removals cut off from the target (e.g. the underminer
    # of a dropped conjunct) is not part of the induced sub-argument — the loader
    # rejects stray nodes rather than dropping them silently — so prune every
    # node no longer joined to the target by the surviving edges, undercuts and
    # conjunction links.
    joined = {data["target"]}
    links = [(e["source"], e["target"]) for e in edges]
    links += [(u, e["target"]) for e in edges for u in e.get("undercutter_ids", [])]
    links += [(src, c["target"]) for c in conjs for src in c["sources"]]
    while True:
        grown = {b for a, b in links if a in joined} | {a for a, b in links if b in joined}
        if grown <= joined:
            break
        joined |= grown
    keep &= joined
    out["nodes"] = [n for n in out["nodes"] if n["id"] in keep]
    out["edges"] = [e for e in edges if e["source"] in keep and e["target"] in keep]
    if "conjunctions" in out:
        out["conjunctions"] = [c for c in conjs if c["target"] in keep]
    return out


def has_lone_conjunct(data, R):
    """True when a conjunctive target survives in `R` with exactly one surviving
    conjunct — masked semantics gives it (1 - leak) * P(survivor), which the
    authoring layer cannot express in a rebuilt sub-argument, so comparison
    tests skip these subsets."""
    return any(c["target"] in R
               and len([s for s in c["sources"] if s in R]) == 1
               for c in data.get("conjunctions", []))


def connected_subsets(data, rng, n_sub):
    """Random target-rooted subsets grown by revealed-adjacent parents and
    gated undercutters (the shape of subset the masking contract targets)."""
    tgt = data["target"]
    par: dict = {}
    gates = []
    for e in data["edges"]:
        par.setdefault(e["target"], []).append(e["source"])
        for u in e.get("undercutter_ids") or []:
            gates.append((u, e["source"], e["target"]))
    for c in data.get("conjunctions", []):     # conjuncts are parents too
        par.setdefault(c["target"], []).extend(c["sources"])
    subs = []
    for _ in range(n_sub):
        R = {tgt}
        for _ in range(rng.randrange(0, 14)):
            fr = set()
            for n in R:
                fr.update(p for p in par.get(n, []) if p not in R)
            for u, s, t in gates:
                if u not in R and s in R and t in R:
                    fr.add(u)
            if not fr:
                break
            R.add(rng.choice(sorted(fr)))
        subs.append(R)
    return subs


def claim_map(arg):
    """(claims, id->Node) for an argument's compiled network; to_dict ids are
    slugified node names."""
    ids = {n["id"] for n in arg.to_dict()["nodes"]}

    def slug(s):
        return s.lower().replace(" ", "-")

    by_id = {slug(n.name): n for n in arg.bn.nodes}
    claims = [n for n in arg.bn.nodes if slug(n.name) in ids]
    assert len(claims) == len(ids)
    return claims, by_id


STRUCTURALS = [
    StructuralParams(n_support=2, n_attack=2, max_depth=4, undercut_prob=0.3),
    StructuralParams(n_support=3, n_attack=1, max_depth=3,
                     conjunction_prob=0.5),
    StructuralParams(n_support=2, n_attack=2, max_depth=4, share_prob=0.3),
    StructuralParams(n_support=2, n_attack=2, max_depth=3, undercut_prob=0.4,
                     conjunction_prob=0.3, share_prob=0.2),
]


@pytest.mark.parametrize("seed,structural",
                         list(enumerate(STRUCTURALS)))
def test_full_graph_matches_loopy_solver(seed, structural):
    arg = generate(seed=seed, structural=structural)
    q = arg.bn.masked_query(arg.target)
    claims, _ = claim_map(arg)
    p = q.posterior(claims, maskable=claims)
    assert p == pytest.approx(LoopySolver(arg.bn).prob(arg.target, 1),
                              abs=1e-12)


@pytest.mark.parametrize("seed,structural",
                         list(enumerate(STRUCTURALS)))
def test_subsets_match_from_dict_rebuild(seed, structural):
    arg = generate(seed=seed, structural=structural)
    data = arg.to_dict()
    q = arg.bn.masked_query(arg.target)
    claims, by_id = claim_map(arg)
    rng = random.Random(seed)
    for R in connected_subsets(data, rng, 12):
        if has_lone_conjunct(data, R):
            continue
        sub = Argument.from_dict(subdict(data, R))
        want = LoopySolver(sub.bn).prob(sub.target, 1)
        got = q.posterior([by_id[i] for i in R], maskable=claims)
        assert got == pytest.approx(want, abs=1e-9), sorted(R)


def test_batch_rows_match_scalar_posteriors():
    arg = generate(seed=7, structural=STRUCTURALS[3])
    q = arg.bn.masked_query(arg.target)
    claims, by_id = claim_map(arg)
    data = arg.to_dict()
    rng = random.Random(7)
    subsets = connected_subsets(data, rng, 20)
    masks = np.stack([q.mask_from([by_id[i] for i in R], maskable=claims)
                      for R in subsets])
    batched = q.batch(masks)
    for b, R in enumerate(subsets):
        assert batched[b] == pytest.approx(
            q.posterior([by_id[i] for i in R], maskable=claims), abs=1e-12)


def test_wide_fanin_bucketed_path():
    """Fan-in above MSG_EXACT_MAX takes the per-row bucketed fallback; it must
    agree with the scalar solver on the same (approximate) footing, both
    all-present and with inputs masked (masked == rebuilt-without-them)."""
    rng = random.Random(3)
    k = 15
    def build(subset):
        prem = {i: Node(f"P{i}", prior=0.2 + 0.04 * i) for i in subset}
        T = Node("T", prior=0.4)
        for i in subset:
            T.add_input(prem[i], lr=0.5 + 0.31 * i)
        return T, prem
    full = list(range(k))
    T, prem = build(full)
    bn = T.compile()
    q = bn.masked_query(T)
    assert q.posterior(bn.nodes) == pytest.approx(
        LoopySolver(bn).prob(T, 1), abs=1e-12)
    # masking premises == rebuilding the node without them (still > MSG_EXACT_MAX)
    drop = sorted(rng.sample(full, 2))
    keep = [i for i in full if i not in drop]
    T2, _ = build(keep)
    want = LoopySolver(T2.compile()).prob(T2, 1)
    got = q.posterior([T] + [prem[i] for i in keep])
    assert got == pytest.approx(want, abs=1e-9)


def test_conjunction_fully_masked_vanishes():
    """All conjuncts absent -> the conjunctive conclusion (itself the noisy-AND)
    is pinned off, contributing nothing through its lr edge — equivalent to the
    rebuilt sub-argument without it (the AND must not fire as an empty
    product)."""
    arg = generate(seed=0, structural=STRUCTURALS[1])
    data = arg.to_dict()
    assert data["conjunctions"], "seed no longer yields a conjunction; pick another"
    conj = data["conjunctions"][0]
    q = arg.bn.masked_query(arg.target)
    claims, by_id = claim_map(arg)
    R = {n["id"] for n in data["nodes"]} - set(conj["sources"])
    sub = Argument.from_dict(subdict(data, R))
    want = LoopySolver(sub.bn).prob(sub.target, 1)
    got = q.posterior([by_id[i] for i in R], maskable=claims)
    assert got == pytest.approx(want, abs=1e-9)


def test_invalid_masks_raise():
    arg = generate(seed=0, structural=STRUCTURALS[0])
    q = arg.bn.masked_query(arg.target)
    n = len(arg.bn.nodes)
    with pytest.raises(ValueError, match="target absent"):
        q.batch(np.zeros((1, n), dtype=bool))
    with pytest.raises(ValueError, match="masks must be"):
        q.batch(np.ones((2, n + 1), dtype=bool))
    with pytest.raises(ValueError, match="not a node"):
        arg.bn.masked_query(Node("stranger"))


def test_loopy_splice_matches_scalar_solver():
    """Regression: the generic Tabular kernel's factor->input message must
    EXCLUDE the target input's own message. The double-counting bug this
    pins was invisible on polytrees (upward messages never cycle back to
    the target) but shifted loopy fixed points by ~1e-1 wherever undercut
    splices sat on cycles."""
    for seed in range(30):
        arg = generate(seed=seed, structural=StructuralParams(
            n_support=2, n_attack=2, max_depth=4, share_prob=0.5,
            undercut_prob=0.4, strict_prob=0.2))
        from probability_flow.metrics import is_polytree
        has_splice = any("spliced" in n.name for n in arg.bn.nodes)
        if is_polytree(arg.bn) or not has_splice:
            continue
        q = arg.bn.masked_query(arg.target)
        got = q.posterior(arg.bn.nodes)
        want = LoopySolver(arg.bn).prob(arg.target, 1)
        assert got == pytest.approx(want, abs=1e-9), seed
        return
    pytest.skip("no loopy spliced graph found in 30 seeds")

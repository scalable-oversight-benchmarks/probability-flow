"""Render a zoo of topologies (generated + real) for eyeballing the radial layout.

    python tools/layout_zoo.py [out_dir]      # default: /tmp/zoo

Each tile's title carries the diagnostics that drove the layout work: node count,
edge crossings, and |c| (how far the node cloud's centroid sits from the pinned
root — a lopsidedness proxy). Tiles are montaged into grids for quick scanning.
"""
import math
import random
import sys
import warnings
from pathlib import Path

import numpy as np

import probability_flow.visualization.layout as L
from probability_flow.aspic import Argument
from probability_flow.aspic.generate import ArgumentGenerator, StructuralParams


def _build(seed, **kw):
    p = StructuralParams(**kw)
    g = ArgumentGenerator(random.Random(seed), p)
    for _ in range(p.n_support):
        g.add_support_branch()
    for _ in range(p.n_attack):
        g.add_attack_branch()
    return g.build()


def _ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])


def _crossings(bn, pos):
    es = [(i, n) for n in bn.nodes for i in bn.compiled_cpd(n).inputs]
    c = 0
    for i in range(len(es)):
        u1, v1 = es[i]
        for j in range(i + 1, len(es)):
            u2, v2 = es[j]
            if len({u1, v1, u2, v2}) < 4:
                continue
            if ((_ccw(pos[u2], pos[v2], pos[u1]) > 0) != (_ccw(pos[u2], pos[v2], pos[v1]) > 0)
                    and (_ccw(pos[u1], pos[v1], pos[u2]) > 0) != (_ccw(pos[u1], pos[v1], pos[v2]) > 0)):
                c += 1
    return c


def _offset(bn, target, pos):
    pts = [pos[n] for n in bn.nodes if n is not target]
    return math.hypot(np.mean([p[0] for p in pts]), np.mean([p[1] for p in pts]))


# diverse synthetic shapes: (label, kwargs)
_SHAPES = [
    ("shallow-wide", dict(n_support=5, n_attack=2, min_depth=1, max_depth=2, max_fanin=3, share_prob=0.0)),
    ("deep-narrow", dict(n_support=2, n_attack=1, min_depth=3, max_depth=4, max_fanin=2, fanin_prob=0.5, share_prob=0.0)),
    ("balanced-tree", dict(n_support=3, n_attack=1, min_depth=2, max_depth=3, max_fanin=3, fanin_prob=0.7, share_prob=0.0)),
    ("uneven-branches", dict(n_support=4, n_attack=1, min_depth=1, max_depth=4, max_fanin=3, fanin_prob=0.6, share_prob=0.0)),
    ("shared-shallow", dict(n_support=3, n_attack=1, max_depth=2, max_fanin=2, share_prob=0.8)),
    ("shared-deep", dict(n_support=3, n_attack=0, min_depth=3, max_depth=3, max_fanin=2, fanin_prob=0.7, share_prob=0.9)),
    ("attacks-undercuts", dict(n_support=3, n_attack=2, max_depth=3, max_fanin=2, share_prob=0.4, undercut_prob=0.5, undermine_prob=0.4)),
    ("big-mixed", dict(n_support=4, n_attack=3, min_depth=2, max_depth=3, max_fanin=3, fanin_prob=0.6, share_prob=0.5)),
    ("many-singletons", dict(n_support=6, n_attack=2, max_depth=1, share_prob=0.0)),
    ("one-big-one-small", dict(n_support=2, n_attack=0, min_depth=1, max_depth=4, max_fanin=4, fanin_prob=0.8, share_prob=0.0)),
    ("loopy-dense", dict(n_support=4, n_attack=1, max_depth=3, max_fanin=3, fanin_prob=0.8, share_prob=0.7)),
    ("chain-like", dict(n_support=2, n_attack=1, min_depth=4, max_depth=5, max_fanin=2, fanin_prob=0.3, share_prob=0.2)),
]

_REAL = [
    ("rear_window", "../elicit/demos/examples/rear_window/llm.json"),
    ("speckled_band", "../elicit/demos/examples/speckled_band/llm.json"),
    ("tom_robinson", "../elicit/demos/examples/tom_robinson/llm.json"),
    ("twelve_angry_men", "../elicit/demos/examples/twelve_angry_men/llm.json"),
    ("tam_out", "../elicit/demos/notebooks/tam_out/llm.json"),
    ("voss", "../elicit/demos/output/voss_argument.json"),
]


def _render(target, path, label):
    bn = target.compile()
    pos = L.radial_positions(bn, target)
    title = f"{label}  ·  {len(bn.nodes)}n  ·  {_crossings(bn, pos)} cross  ·  |c|={_offset(bn, target, pos):.1f}"
    target.render(path=path, title=title, beliefs=False)   # topology only (no solve)
    return path


def _montage(paths, out, cols=4):
    from PIL import Image
    imgs = [Image.open(p).convert("RGB") for p in paths]
    w = max(i.width for i in imgs)
    h = max(i.height for i in imgs)
    rows = (len(imgs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), "white")
    for k, im in enumerate(imgs):
        sheet.paste(im, ((k % cols) * w, (k // cols) * h))
    sheet.save(out)
    print("wrote", out)


def main():
    warnings.simplefilter("ignore")
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/zoo")
    out.mkdir(exist_ok=True)

    syn = []
    for label, kw in _SHAPES:
        try:
            syn.append(_render(_build(7, **kw).target, str(out / f"syn_{label}.png"), label))
        except Exception as e:  # noqa: BLE001
            print(f"skip {label}: {type(e).__name__}: {e}")
    real = []
    for label, p in _REAL:
        if Path(p).exists():
            real.append(_render(Argument.load(p).target, str(out / f"real_{label}.png"), label))

    _montage(syn, out / "zoo_synthetic.png")
    _montage(real, out / "zoo_real.png", cols=3)


if __name__ == "__main__":
    main()

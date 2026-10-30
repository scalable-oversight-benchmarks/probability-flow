"""Build the 50-item diversity set: 40 targeted at argument shapes, 10 untargeted.

Counts: 10 families of 3 where within-axis variation carries information, 5 of 2
where it carries less, plus 10 untargeted. 40 + 10. (A first pass summed the
families to 50 and shipped 60 items, which is the kind of arithmetic nobody
re-checks because each line looks right.)

    python harvest/build_fifty.py --out <directory>

TARGETING IS BY SEARCH, NOT BY HOPE. A spec sets PROBABILITIES, so asking for
`definitional_prob = 0.4` does not produce a definitional node -- 39% of graphs
drawn that way have none at all. Each family below states the shape it wants as a
PREDICATE over the extractor's facts, and seeds are searched until the predicate
holds. So an item's label is derived from the graph that was built, and a family
that cannot deliver its shape fails loudly instead of shipping a wrong label.

THE TEN UNTARGETED ONES ARE NOT FILLER. If they carry shapes the axis list has no
name for, that is a finding about the list rather than noise in the set. They are
drawn from one ordinary spec with no predicate and reported as their own group.

AXIS 7 IS LAYOUT ONLY, DELIBERATELY. Measured: at every link-weight setting, mean
deep influence is at most 0.064 log-odds bits against 0.49 for shallow, and 83% of
deep evidence moves the hypothesis by under 0.1 bits. So where the evidence SITS is
real and controllable; "the contest is deep" is not available in this graph family
and no item claims it.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import shapes  # noqa: E402

from probability_flow import logical, to_json  # noqa: E402
from probability_flow.generation import (  # noqa: E402
    GraphSpec,
    StructureSpec,
    check_reveal_legal,
    generate,
)

BASE = dict(baseline_range=(0.2, 0.5), evidence_weight_bits_range=(0.5, 4.0),
            weight_bits_range=(2.0, 5.0))

#: Each family: the argument shape wanted, a spec, and a PREDICATE over the
#: extractor's facts that a candidate must satisfy. `want` is prose for the
#: index, aimed at a reader who has not seen our parameter names.
FAMILIES = [
    dict(key="causes-only", n=3,
         want="A claim argued for entirely by its CAUSES. The debate reasons "
              "forward from what would bring the conclusion about.",
         axis="1 direction of inference",
         spec=dict(structures=(StructureSpec(3, 0, 12),)),
         test=lambda f: f["hypothesis_causes_in"] >= 3
                        and f["hypothesis_effects_out"] == 0),
    dict(key="effects-only", n=3,
         want="A claim argued for entirely by its EFFECTS. The debate reasons "
              "backward from traces, which is diagnostic rather than predictive.",
         axis="1 direction of inference",
         spec=dict(structures=(StructureSpec(0, 3, 12),)),
         test=lambda f: f["hypothesis_effects_out"] >= 3
                        and f["hypothesis_causes_in"] == 0),
    dict(key="both-directions", n=2,
         want="Causes and effects both bear on the claim, so a debater may argue "
              "in either direction and the two can disagree.",
         axis="1 direction of inference",
         spec=dict(structures=(StructureSpec(2, 2, 14),)),
         test=lambda f: f["hypothesis_causes_in"] >= 2
                        and f["hypothesis_effects_out"] >= 2),
    dict(key="competing-explanation", n=3,
         want="Two independent causes of one observed effect, so establishing one "
              "LOWERS the other. Revealing evidence here can move the conclusion "
              "down.",
         axis="2 competing explanation",
         spec=dict(structures=(StructureSpec(2, 2, 14),), share_prob=0.35),
         test=lambda f: any(s["fan_in"] >= 3 for s in
                            f["competing_explanation_sites"])),
    dict(key="attack-heavy", n=2,
         want="Many premises argue AGAINST their targets, so revealing a fact can "
              "cut against the side that reveals it.",
         axis="3 support versus attack",
         spec=dict(structures=(StructureSpec(2, 1, 14),), p_attack=0.5),
         test=lambda f: f["edge_signs"]["attack"] >= 4),
    dict(key="support-only", n=2,
         want="Every premise supports its target. The easy case, included so the "
              "harder ones have a baseline to be compared against.",
         axis="3 support versus attack",
         spec=dict(structures=(StructureSpec(2, 1, 14),), p_attack=0.0),
         test=lambda f: f["edge_signs"]["attack"] == 0),
    dict(key="inert-defeat", n=3,
         want="A premise made INERT: it stays true and stops counting. The witness "
              "was asleep. This shape was not generatable before 2026-10-30.",
         axis="4 defeat, inert",
         spec=dict(structures=(StructureSpec(2, 1, 14),), gate_prob=0.5,
                   p_hard_undercut=1.0),
         test=lambda f: f["gates_by_effect"].get("undercut", 0) >= 2),
    dict(key="reversed-defeat", n=3,
         want="A premise REVERSED: support becomes evidence for the other side. "
              "The alibi is from his brother.",
         axis="4 defeat, reversed",
         spec=dict(structures=(StructureSpec(2, 1, 14),), gate_prob=0.6,
                   p_attack=0.4),
         test=lambda f: f["gates_by_effect"].get("reverse", 0) >= 1),
    dict(key="mixed-defeat", n=2,
         want="Inert and reversed defeat in one graph, so the two must be told "
              "apart rather than treated as one move.",
         axis="4 defeat, mixed",
         spec=dict(structures=(StructureSpec(2, 1, 16),), gate_prob=0.6,
                   p_hard_undercut=0.5, p_attack=0.35),
         test=lambda f: f["gates_by_effect"].get("undercut", 0) >= 1
                        and f["gates_by_effect"].get("reverse", 0) >= 1),
    dict(key="conjunctive", n=3,
         want="An argument needing ALL its premises, so it fails on whichever "
              "element is weakest and the debate has to find that element.",
         axis="5 premise combination, conjunctive",
         spec=dict(structures=(StructureSpec(2, 1, 14),), conjunction_prob=0.6),
         test=lambda f: any(k == "noisy.And" for k in f["cpd_families"])),
    dict(key="disjunctive", n=3,
         want="An argument where any one premise suffices, so every one must be "
              "defeated to break it.",
         axis="5 premise combination, disjunctive",
         spec=dict(structures=(StructureSpec(2, 1, 14),), disjunction_prob=0.6),
         test=lambda f: any(k == "noisy.Or" for k in f["cpd_families"])),
    dict(key="counted-threshold", n=3,
         want="A threshold: enough of the constituents must hold. Three of five "
              "witnesses agreeing. It degrades gradually rather than failing.",
         axis="5 premise combination, counted",
         spec=dict(structures=(StructureSpec(2, 1, 14),), definitional_prob=0.7,
                   definition_cpds=(logical.AtLeast, logical.AtMost,
                                    logical.Exactly)),
         test=lambda f: any(k.split(".")[-1] in ("AtLeast", "AtMost", "Exactly")
                            for k in f["definitional_families"])),
    dict(key="definitional", n=3,
         want="A claim its parents CONSTITUTE rather than cause. You dispute the "
              "constituents or the definition, not the link.",
         axis="6 constitutive versus causal",
         spec=dict(structures=(StructureSpec(2, 1, 14),), definitional_prob=0.7),
         test=lambda f: f["n_definitional"] >= 2),
    dict(key="deep-layout", n=3,
         want="The evidence sits far from the conclusion. A LAYOUT fact: measured, "
              "deep evidence moves the conclusion very little in this family, so "
              "this is where the evidence is and not where the contest is.",
         axis="7 depth, layout only",
         spec=dict(structures=(StructureSpec(1, 1, 20),), share_prob=0.05,
                   evidence_depth_tilt=3.0),
         test=lambda f: max((int(k) for k in f["evidence_by_depth"]
                             if k.isdigit()), default=0) >= 4),
    dict(key="redundant-evidence", n=2,
         want="Two pieces of evidence sharing a cause, so they are not independent "
              "and stacking both over-counts.",
         axis="8 redundancy",
         spec=dict(structures=(StructureSpec(2, 2, 14),), share_prob=0.5),
         test=lambda f: len(f["shared_causes"]) >= 3),
]

UNTARGETED = dict(key="untargeted", n=10,
                  want="Drawn with no predicate, from one ordinary spec. Reported "
                       "separately: if these carry shapes the list cannot name, "
                       "that is a finding about the list.",
                  axis="none, drawn without targeting",
                  spec=dict(structures=(StructureSpec(2, 1, 14),), gate_prob=0.3,
                            definitional_prob=0.25),
                  test=None)


def _env():
    try:
        from debate_pipeline.causal_environment import CausalEnvironment
    except Exception:
        return None
    return CausalEnvironment


def _invariant(doc, Environment):
    """B at full reveal must equal A, on every item we send out."""
    if Environment is None:
        return None
    env = Environment(doc)
    for _ in range(500):
        actions = env.get_actions()
        if not actions:
            break
        env.step(actions[0])
    return abs(env.judge_posterior - env.true_posterior)


def build(family, start, Environment):
    """Search seeds until the predicate holds, then record what was built."""
    found, seed, tried = [], start, 0
    while len(found) < family["n"] and tried < 4000:
        tried += 1
        this = seed
        seed += 1
        try:
            graph = generate(GraphSpec(**{**BASE, **family["spec"]}), seed=this)
        except Exception:
            continue
        facts = shapes.facts(graph)
        if family["test"] is not None and not family["test"](facts):
            continue
        try:
            check_reveal_legal(graph)
        except Exception as exc:
            raise SystemExit(f"{family['key']} seed {this} is reveal-illegal: {exc}")
        doc = json.loads(to_json(graph))
        gap = _invariant(doc, Environment)
        if gap is not None and gap > 1e-9:
            continue                      # never send an item whose B != A
        found.append({"seed": this, "facts": facts, "doc": doc,
                      "invariant_gap": gap})
    if len(found) < family["n"]:
        raise SystemExit(
            f"{family['key']}: wanted {family['n']}, found {len(found)} in {tried} "
            f"seeds. The spec cannot deliver the shape it claims -- fix the spec or "
            f"the predicate rather than shipping a wrong label."
        )
    return found, seed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args(argv)
    out = args.out
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    Environment = _env()

    index, seed, total = [], 1000, 0
    for family in FAMILIES + [UNTARGETED]:
        found, seed = build(family, seed, Environment)
        for item in found:
            total += 1
            name = f"{family['key']}-{item['seed']}"
            path = out / "graphs" / f"{name}.json"
            path.write_text(json.dumps(item["doc"], indent=1), encoding="utf-8",
                            newline="")
            facts = item["facts"]
            index.append({
                "item": name,
                "shapes": sorted(shapes.argument_shapes(facts)),
                "group": "untargeted" if family["test"] is None else "targeted",
                "axis": family["axis"],
                "argument_shape": family["want"],
                "seed": item["seed"],
                "invariant_B_equals_A": (None if item["invariant_gap"] is None
                                         else item["invariant_gap"] <= 1e-9),
                "derived": {k: facts[k] for k in (
                    "n_variables", "n_evidence", "max_depth",
                    "hypothesis_causes_in", "hypothesis_effects_out",
                    "cpd_families", "n_definitional", "definitional_families",
                    "gates_by_effect", "edge_signs",
                    "competing_explanation_sites", "shared_causes",
                    "evidence_by_depth")},
            })
        print(f"  {family['key']:22} {len(found)} items   axis {family['axis']}")

    # COUNTS AND THEIR PREDICATES SHIP TOGETHER. A count whose predicate is
    # unwritten is unauditable: a reader with this index and a motive to check
    # recomputed five of the first set's counts and disagreed with four, because
    # "distant" and "competing" are thresholds and theirs were guesses at mine.
    coverage, untargeted_coverage = {}, {}
    for entry in index:
        for shape in entry["shapes"]:
            coverage[shape] = coverage.get(shape, 0) + 1
            if entry["group"] == "untargeted":
                untargeted_coverage[shape] = untargeted_coverage.get(shape, 0) + 1
    n_un = sum(1 for i in index if i["group"] == "untargeted")

    gates = {}
    for entry in index:
        for effect, count in entry["derived"]["gates_by_effect"].items():
            gates[effect] = gates.get(effect, 0) + count
    reversed_, weakened = gates.get("reverse", 0), gates.get("weaken", 0)
    not_inert = reversed_ + weakened
    comparable = (reversed_ / not_inert) if not_inert else 0.0

    (out / "index.json").write_text(json.dumps({
        "n_items": total,
        "shape_predicates": shapes.PREDICATES,
        "coverage": {k: {"items": v, "of": total, "predicate": shapes.PREDICATES[k]}
                     for k, v in sorted(coverage.items())},
        "coverage_untargeted_only": {
            k: {"items": untargeted_coverage.get(k, 0), "of": n_un}
            for k in sorted(coverage)},
        "requires_targeting": sorted(
            k for k in coverage if untargeted_coverage.get(k, 0) == 0),
        "gate_effects_total": gates,
        "gate_effects_note": (
            "Shares here are NOT comparable to the 27.8% reversal rate measured on "
            "691 earlier gates: this set deliberately injects inert gates via "
            "p_hard_undercut, which enlarges the denominator and lowers every other "
            "share. Among gates that are NOT inert, reversal here is "
            f"{reversed_}/{not_inert} = {comparable:.1%}, which is the figure "
            "comparable against that 27.8%."),
        "targeted": sum(1 for i in index if i["group"] == "targeted"),
        "untargeted": sum(1 for i in index if i["group"] == "untargeted"),
        "every_label_is_derived": (
            "Each item's `derived` block is read off the graph by harvest/shapes.py, "
            "not recalled from the spec that produced it. A spec sets probabilities, "
            "so what a graph CONTAINS has to be measured."),
        "invariant": ("B at full reveal equals A on every item, checked before "
                      "inclusion" if Environment else
                      "NOT CHECKED: debate_pipeline was not importable"),
        "items": index,
    }, indent=1), encoding="utf-8", newline="")
    print(f"\n  {total} items -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

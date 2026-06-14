"""Render animated GIFs of arguments being built up node by node.

Each demo authors an argument incrementally — adding a premise or a sub-argument
one step at a time — and compiles after every addition, giving a sequence of
network states that share node identity. `animate_build` stitches the warm-started
force-relaxation trajectories together (see visualization/animate.py), so the graph
breathes into its new shape Obsidian-style rather than jumping.

    python tools/animate_build_demo.py [out_dir]     # default: _previews/

Partial edges (no lr yet) are allowed mid-build and draw dashed; here every step
assigns its lr so the running graph stays solvable, but the animation does not need
it to be.
"""
import sys
from pathlib import Path

from probability_flow.aspic import Conclusion, Premise
from probability_flow.visualization.animate import animate_build


def _snapshots(build_steps):
    """Run each `build_steps` callable in order, compiling after each to capture the
    network state. Returns the list of `(bn, target)` for `animate_build`."""
    target = build_steps[0]()                 # the first step returns the root claim
    states = [(target.compile(), target)]
    for step in build_steps[1:]:
        step()
        states.append((target.compile(), target))
    return states


def courtroom(out: Path) -> Path:
    """A guilt argument that grows: conclusion, then each line of evidence, then a
    sub-argument and an attack — branches fanning out as they appear."""
    guilty = Conclusion("Defendant is guilty")
    motive = Premise("Has motive", prior=0.3)
    witness = Premise("Eyewitness ID", prior=0.7)
    prints = Premise("Fingerprints on weapon", prior=0.6)
    alibi = Premise("Has an alibi", prior=0.6)
    # the sub-argument undermining the eyewitness
    dark = Premise("Scene was dark", prior=0.8)
    far = Premise("Witness stood far away", prior=0.7)
    unreliable = Conclusion("Eyewitness is unreliable", prior=0.3)

    steps = [
        lambda: guilty,
        lambda: guilty.support(motive, lr=3.0),
        lambda: guilty.support(witness, lr=6.0),
        lambda: guilty.support(prints, lr=8.0),
        lambda: guilty.rebut(alibi, lr=0.2),
        lambda: unreliable.support(dark, lr=4.0),
        lambda: unreliable.support(far, lr=3.0),
        lambda: guilty.rebut(unreliable, lr=0.3),   # the sub-argument attaches
    ]
    return animate_build(_snapshots(steps), str(out / "build_courtroom.gif"),
                         title="Building an argument")


def diagnosis(out: Path) -> Path:
    """A medical conclusion gathering independent findings — a wide fan of premises
    appearing one by one, so the ring fills in around the centre."""
    disease = Conclusion("Has the disease")
    findings = [
        ("Biomarker A elevated", 0.2, 7.0),
        ("Biomarker B elevated", 0.25, 5.0),
        ("Family history", 0.4, 2.5),
        ("Symptom onset", 0.5, 3.0),
        ("Imaging anomaly", 0.15, 9.0),
        ("Negative control test", 0.6, 0.4),
    ]
    steps = [lambda: disease]
    for name, prior, lr in findings:
        p = Premise(name, prior=prior)
        if lr > 1:
            steps.append(lambda p=p, lr=lr: disease.support(p, lr=lr))
        else:
            steps.append(lambda p=p, lr=lr: disease.rebut(p, lr=lr))
    return animate_build(_snapshots(steps), str(out / "build_diagnosis.gif"),
                         title="Gathering evidence")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "_previews"
    out.mkdir(exist_ok=True)
    for fn in (courtroom, diagnosis):
        path = fn(out)
        print("wrote", path)


if __name__ == "__main__":
    main()

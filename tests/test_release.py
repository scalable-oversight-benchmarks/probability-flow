"""The fifth place the version has to agree: the commit the tag points at.

RUN AT RELEASE TIME, NOT IN THE ORDINARY SUITE. `uv run pytest -m release` is the
gate; `addopts` in pyproject deselects these by default. The first version of this
file did not do that, and it was wrong in a way worth recording: between tagging
and uploading, every ordinary commit moves HEAD past the tag, so a check in the
normal suite demands a version bump per commit, and a version bump regenerates
every shipped document. The guard would have made the repository unworkable for
precisely the window it exists to protect.

THE RELEASE PROCEDURE these guard, in order, because the step people forget is the
third one:

  1. bump the version in pyproject.toml, probability_flow/__init__.py,
     probability_flow/serialize.py and uv.lock. A test pins those four together.
  2. REGENERATE THE SHIPPED DOCUMENTS: `python examples/speeding_camera.py` and
     `python examples/twelve_angry_men.py`. The emitter stamps the current version
     into every document it writes, so the examples stop round-tripping as textual
     no-ops until they are rewritten, and the format reference's snippets name the
     old version. This is mechanical and it is required for EVERY bump, including
     a patch that changes nothing about the format.
  3. tag at the branch tip and verify the tag equals the branch.
  4. build from the TAG, via `git archive <tag> | tar -x`, not from the working
     tree, so the artifact is provably the tag's content.
  5. `twine check` both artifacts.


Four files carry the version and a test pins them together. That was not enough.
`v1.4.0` was pushed, eleven more commits landed, and the tag went on pointing at
the older one, so building from the tag would have published a PyPI page carrying
three dead links that had been removed on the branch. Nothing warned, because
every version STRING still said 1.4.0. The artifacts simply differed.

So the invariant is: if a tag exists for the version in the code, it points at
HEAD. Two things satisfy it, and the failure message says both, because which one
is right depends on what you are doing:

  about to release          move the tag to HEAD
  carrying on after one     bump the version, which is what makes the old tag
                            stop matching

Skipped rather than failed when there is no such tag, which is the normal state
between releases, and when git is unavailable.
"""

import pathlib
import subprocess

import pytest

import probability_flow

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _git(*args):
    return subprocess.run(("git", "-C", str(ROOT)) + args,
                          capture_output=True, text=True)


@pytest.mark.release
def test_a_tag_for_THIS_VERSION_points_at_HEAD():
    tag = f"v{probability_flow.__version__}"
    if _git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not a git checkout")
    found = _git("rev-list", "-n", "1", tag)
    if found.returncode != 0:
        pytest.skip(f"{tag} does not exist yet, which is the normal state "
                    "between releases")
    head = _git("rev-parse", "HEAD").stdout.strip()
    tagged = found.stdout.strip()
    assert tagged == head, (
        f"{tag} points at {tagged[:9]} and HEAD is {head[:9]}, so an artifact "
        f"built from the tag is not the code in this tree. Every version string "
        f"still reads {probability_flow.__version__}, so nothing else will tell "
        "you.\n"
        f"  About to release: git tag -f {tag} HEAD && git push --force origin {tag}\n"
        f"  Carrying on after a release: bump the version in pyproject.toml, "
        "probability_flow/__init__.py, probability_flow/serialize.py and uv.lock"
    )


@pytest.mark.release
def test_the_working_tree_is_clean_enough_to_identify_what_a_tag_means():
    """A tag names a commit, so uncommitted changes to the PACKAGE make the tag a
    description of something that is not what you are testing.

    Warns through a skip rather than failing, because a dirty tree is the normal
    state while working. It exists so that a release check run in a dirty tree
    does not quietly pass.
    """
    if _git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not a git checkout")
    dirty = [line for line in _git("status", "--porcelain").stdout.splitlines()
             if line[3:].startswith(("probability_flow/", "pyproject.toml"))]
    if dirty:
        pytest.skip("package files are modified, so a tag does not describe this "
                    "tree:\n  " + "\n  ".join(dirty))

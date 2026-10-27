"""Provenance must be absent rather than wrong.

GIT SEARCHES UPWARD. Installed non-editable, `probability_flow` lives in
`site-packages`, which has no `.git`, so a `git -C` from the package directory
walks up until it finds a repository -- and if the venv sits anywhere inside one,
THAT repository answers. Measured 2026-10-26: a wheel installed into a venv inside
an unrelated repo produced documents claiming that repo's sha and remote. The
graphs were correct and only the provenance lied, which is the worst available
combination, because every number checks out and nothing looks wrong.

These tests build the failing arrangement for real -- a git repo with its own
commit and remote, the package copied to an untracked path inside it, imported
from there in a subprocess -- rather than mocking the git calls, because the bug
lives in what git does with a path, which a mock would simply reproduce the
assumption of.
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

import probability_flow
from probability_flow.generation import _generator_fingerprint

PACKAGE = pathlib.Path(probability_flow.__file__).resolve().parent

PROBE = (
    "import json;"
    "from probability_flow.generation import _generator_fingerprint as f;"
    "print(json.dumps(f()))"
)


def _git(repo, *args, **kw):
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, text=True, check=True, **kw)


@pytest.fixture
def decoy(tmp_path):
    """A repository the package does not come from, with the package inside it."""
    repo = tmp_path / "unrelated-project"
    repo.mkdir()
    _git(repo, "init", "-q", ".")
    _git(repo, "remote", "add", "origin", "https://github.com/example/DECOY.git")
    (repo / "README.md").write_text("not probability-flow\n")
    _git(repo, "add", "README.md")
    _git(repo, "-c", "user.email=d@example.com", "-c", "user.name=d",
         "-c", "commit.gpgsign=false", "commit", "-q", "-m", "decoy")
    site = repo / "venv" / "lib" / "site-packages"
    site.mkdir(parents=True)
    shutil.copytree(PACKAGE, site / "probability_flow",
                    ignore=shutil.ignore_patterns("__pycache__"))
    return repo, site


def _fingerprint_from(site):
    env = {**os.environ, "PYTHONPATH": str(site)}
    env.pop("PYTHONHOME", None)
    out = subprocess.run([sys.executable, "-c", PROBE], capture_output=True,
                         text=True, env=env, cwd=str(site), check=True)
    return json.loads(out.stdout)


def test_the_upward_search_really_does_reach_the_wrong_repo(decoy):
    """The premise. If this ever stops holding, the tests below prove nothing."""
    repo, site = decoy
    package = site / "probability_flow"
    found = _git(package, "rev-parse", "HEAD").stdout.strip()
    assert found == _git(repo, "rev-parse", "HEAD").stdout.strip(), (
        "git no longer answers from an untracked path inside a repo, so the "
        "failure this guards against cannot happen and these tests are moot"
    )
    assert "DECOY" in _git(package, "remote", "get-url", "origin").stdout


def test_a_repo_that_does_not_track_this_file_is_not_recorded(decoy):
    """The fix: verify the repository tracks THIS FILE, or record nothing."""
    _, site = decoy
    fingerprint = _fingerprint_from(site)
    assert "generator_commit" not in fingerprint, (
        f"recorded a sha from a repo that does not contain this code: "
        f"{fingerprint.get('generator_commit')}"
    )
    assert "generator_remote" not in fingerprint
    # and it still says what it legitimately knows
    assert fingerprint["generator"] == "probability_flow.generation"
    assert fingerprint["generator_version"] == probability_flow.__version__


def test_the_graph_was_never_wrong_only_its_provenance(decoy):
    """Why this was silent: the numbers check out. Worth stating in a test."""
    _, site = decoy
    probe = (
        "from probability_flow.generation import generate, GraphSpec, StructureSpec;"
        "g = generate(GraphSpec(structures=(StructureSpec(2, 2, 10),),"
        "                       baseline_range=(0.2, 0.5)), seed=2);"
        "print(repr(g.hypothesis.posterior().p_true))"
    )
    env = {**os.environ, "PYTHONPATH": str(site)}
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                         text=True, env=env, cwd=str(site), check=True)
    here = probability_flow.generation.generate(
        probability_flow.generation.GraphSpec(
            structures=(probability_flow.generation.StructureSpec(2, 2, 10),),
            baseline_range=(0.2, 0.5)), seed=2).hypothesis.posterior().p_true
    assert float(out.stdout.strip()) == here


def test_a_real_checkout_still_records_its_commit():
    """The fix must not buy safety by recording nothing ever. Skipped when this
    test run is not itself inside a checkout that tracks the package."""
    tracked = subprocess.run(
        ["git", "-C", str(PACKAGE), "ls-files", "--error-unmatch", "--",
         str(PACKAGE / "generation.py")], capture_output=True, text=True)
    if tracked.returncode != 0:
        pytest.skip("not running from a checkout that tracks the package")
    fingerprint = _generator_fingerprint()
    assert len(fingerprint.get("generator_commit", "")) == 40, "full sha, not --short"
    assert "generator_remote" in fingerprint

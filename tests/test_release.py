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
     `test_the_SHIPPED_EXAMPLES_carry_THIS_VERSION_in_their_provenance` checks
     this, and DO IT BEFORE STEP 3. At 1.5.0 I tagged first, so the tag's copy of
     the examples names 1.4.5 in its provenance and the regeneration landed in the
     commit after it. The tag was left where it was on purpose: the published wheel
     and sdist were built from it and their hashes are public, and neither artifact
     contains examples/ anyway, so moving a published tag would have been the
     larger sin for no gain.
  3. tag at the branch tip and verify the tag equals the branch.
  4. build from the TAG, via `git archive <tag> | tar -x`, not from the working
     tree, so the artifact is provably the tag's content.
  5. `twine check` both artifacts.
  6. VERIFY FROM THE WHEEL, IN A CLEAN VENV, NOT FROM THIS TREE:

       uv venv /tmp/v && uv pip install --python /tmp/v --no-cache \\
           probability-flow==<version>
       /tmp/v/bin/python -c "import probability_flow; ..."

     THE SHARED CHECKOUT CANNOT ANSWER THIS QUESTION. Every seat here has an
     EDITABLE install, which reports a version number that is true of the
     source and false of everything a consumer can install. It does not merely
     fail to warn you, it actively reassures you: run the check in this tree
     and the feature is present, the test passes, and PyPI has none of it.

     That has now cost twice in three days. The evidence-name relaxation sat
     unreleased for eight days while every seat saw it working, and 1.4.3
     shipped an id-reuse bug that another seat could only find by installing
     the wheel. Ask the question of the wheel.

  7. DEPLOY THE DOCUMENTATION, which lives in a different repository and so does
     not move when this one does. DO NOT RUN THIS FROM THE SHARED CHECKOUT. Clone
     into a throwaway directory first, taking only the working branch:

       git clone --branch causal-graphs --single-branch . /tmp/site-deploy
       cd /tmp/site-deploy
       git remote add site https://github.com/alexr314/probability-flow-site.git
       git fetch site main && git branch main site/main
       uv sync --group docs
       uv run --group docs mike deploy --remote site --branch main \\
           --deploy-prefix docs --alias-type copy --update-aliases \\
           <major.minor> latest
       # inspect, THEN push:
       git diff --stat site/main main -- . ':(exclude)docs'   # must be empty
       git push site main:main

     WHY THE CLONE. `--branch main` is a branch name in BOTH repositories, and this
     repository has its own `main`: the historical 0.x ASPIC library, checked out in
     the `probability-flow` worktree. mike resolves the name locally, so run from
     here it writes the site onto that branch. At 1.5.0 it did: a `fast-import`
     moved `refs/heads/main` from the 0.x tip to a site-docs commit whose tree was
     the 0.x REPOSITORY plus `docs/`, which left the other worktree's HEAD pointing
     at content its index had never seen. The push was rejected for being behind,
     which is the only reason the 0.x library's full contents were not published to
     probabilityflow.com. Restored with
     `git update-ref refs/heads/main <0.x tip>`, recoverable only because the
     branch reflog still had it. A clone has no `main` of its own, so the collision
     cannot happen.

     AND INSPECT BEFORE PUSHING. The site repository holds Alex's own pages at its
     root, `index.html`, `assets/`, `styles.css`, `_redirects`,
     `debate-benchmark-calculator/`, plus unlisted `demos/` and `notes/`. mike
     preserves whatever is already on the branch it builds from, so the diff
     outside `docs/` must be empty, and `docs/<previous minor>/` must be untouched.

     Directories are named MAJOR.MINOR, matching the compatibility rule, so a
     patch updates the existing one in place rather than stranding readers on a
     version directory nobody links to. `--alias-type copy` because a static host
     serves a symlink as a text file containing a path.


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

import json
import pathlib
import ssl
import subprocess
import urllib.error
import urllib.request

import pytest

import probability_flow

ROOT = pathlib.Path(__file__).resolve().parent.parent

VERSIONS_JSON = "https://probabilityflow.com/docs/versions.json"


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
def test_the_SHIPPED_EXAMPLES_carry_THIS_VERSION_in_their_provenance():
    """Step 2 of the procedure above, which is the step people forget, and until
    now nothing checked it.

    The emitter stamps the PACKAGE version into `produced_by.library`, so the two
    committed example documents name the version that wrote them. Nothing in the
    ordinary suite notices when they fall behind: `test_serialize.py` asserts the
    stamp on a document it has just emitted, which is true by construction, so the
    committed FILES can drift a whole release without a single test turning red.
    They did drift at 1.5.0, and the regeneration happened only because the
    procedure said to.

    This is deliberately a release-marked check. The stamp names the version being
    released, so between releases it is expected to lag by exactly one bump, and a
    test in the ordinary suite would demand a regeneration per commit.
    """
    want = f"probability-flow {probability_flow.__version__}"
    stale = []
    for name in ("speeding-camera.json", "twelve-angry-men.json"):
        path = ROOT / "examples" / name
        if not path.exists():
            stale.append(f"{name}: MISSING")
            continue
        got = json.loads(path.read_text()).get("produced_by", {}).get("library")
        if got != want:
            stale.append(f"{name}: {got!r}")
    assert not stale, (
        f"these shipped documents do not name {want!r}:\n  "
        + "\n  ".join(stale)
        + "\n\nRegenerate them, which is step 2 of the release procedure at the "
          "top of this file:\n"
          "  uv run python examples/speeding_camera.py\n"
          "  uv run python examples/twelve_angry_men.py"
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


@pytest.mark.release
def test_the_documentation_for_THIS_VERSION_is_PUBLISHED():
    """The sixth place the version has to agree, and the only one outside this
    repository.

    The documentation site is a different repository on a different host, so
    nothing here moves when a release lands. Every other version check in this
    project compares two things in the same tree and therefore cannot see the
    one failure that a reader sees: the site describing the release before this
    one, with no sign that it is doing so.

    `mike` writes a banner on any version that is not the newest, which is what
    tells a reader they are on an old page. It cannot tell them a newer page
    exists if nobody deployed it.

    Asserts over HTTPS DELIBERATELY. The site's TLS certificate is the thing
    `[project.urls]` will hand to every reader of the PyPI page, so a handshake
    failure here is a release defect and not an environment problem, and this
    test says so rather than skipping past it.
    """
    series = ".".join(probability_flow.__version__.split(".")[:2])

    # TWO SIGNALS, AND THE CERTIFICATE MUST NOT SWALLOW THE OTHER ONE. The first
    # version failed on the TLS error before reading `versions.json` at all, so
    # for the eight days the certificate was broken THIS CHECK NEVER RAN -- 1.4.4
    # and 1.4.5 both shipped with it dark, and a failed docs deploy would have
    # looked exactly the same. A guard whose own precondition is broken reports
    # on its precondition and stops, which is the quietest way to lose a control.
    #
    # So the publication check falls back to http and the certificate is asserted
    # separately, at the end, where it cannot mask anything.
    certificate = None
    published = None
    for url in (VERSIONS_JSON, VERSIONS_JSON.replace("https://", "http://", 1)):
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                published = json.loads(response.read())
            break
        except urllib.error.URLError as error:
            if isinstance(error.reason, ssl.SSLError):
                certificate = error.reason
                continue
            pytest.skip(f"cannot reach {url}: {error.reason}")
    if published is None:
        pytest.skip(f"cannot reach {VERSIONS_JSON} over either scheme")

    names = [entry["version"] for entry in published]
    assert series in names, (
        f"this tree is version {probability_flow.__version__}, and the site "
        f"publishes {names}. A reader installing {series} gets documentation "
        f"for something else, with no banner, because the banner only appears "
        "on a version the site knows about.\n"
        "  Deploy it: see step 6 of the procedure at the top of this file."
    )

    newest = max(names, key=lambda name: tuple(int(n) for n in name.split(".")))
    if series != newest:
        return
    aliases = next(e for e in published if e["version"] == series).get("aliases", [])
    assert "latest" in aliases, (
        f"{series} is the newest version the site publishes but does not carry "
        f"the `latest` alias, which is what /docs/ redirects to, so the front "
        f"door of the documentation serves an older release. Its aliases are "
        f"{aliases}.\n"
        "  Fix it: add --update-aliases to the deploy, or "
        "`mike alias --remote site --branch main --deploy-prefix docs "
        f"--alias-type copy --update-aliases --push {series} latest`."
    )

    # LAST, so a broken certificate is reported without hiding whether the docs
    # for this version are actually up.
    assert certificate is None, (
        f"the documentation for {series} IS published, but "
        f"{VERSIONS_JSON} does not present a valid certificate: {certificate}.\n"
        "Netlify serves the custom domain without a certificate of its own, so "
        "https:// on it shows a browser warning. Fix it under Domain "
        "management, HTTPS, before `[project.urls]` points the PyPI page here."
    )


#: Public modules whose surface a consumer pins against.
SURFACE = ["probability_flow/__init__.py", "probability_flow/generation.py",
           "probability_flow/graph.py", "probability_flow/variable.py",
           "probability_flow/independent.py", "probability_flow/reveal.py"]


def _public_names(source: str) -> set:
    """Every name a caller can pass or call: `__all__`, class and function names,
    and the FIELDS of any dataclass, which are keyword arguments in practice."""
    import ast
    names = set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            names.add(node.name)
            for item in node.body:
                # dataclass fields and annotated class attributes
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if not item.target.id.startswith("_"):
                        names.add(f"{node.name}.{item.target.id}")
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not item.name.startswith("_"):
                        names.add(f"{node.name}.{item.name}")
                        for arg in item.args.args + item.args.kwonlyargs:
                            if arg.arg not in ("self", "cls"):
                                names.add(f"{node.name}.{item.name}({arg.arg})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                names.add(node.name)
    return names


@pytest.mark.release
def test_a_PATCH_release_removes_nothing_a_caller_could_be_passing():
    """The guard for how 1.4.5 went wrong, which was not a bad change but a bad
    reading of what the release contained.

    A RELEASE IS THE DIFF BETWEEN TAGS, NOT THE DIFF OF YOUR OWN COMMIT. 1.4.5
    carried twelve commits from several seats. I chose `patch` from mine, which
    added a property and touched no document field, and shipped somebody else's
    removal of two `GraphSpec` keywords inside it:

        1.4.4  GraphSpec(max_attempts=5) -> accepted
        1.4.5  GraphSpec(max_attempts=5) -> TypeError

    The removal was right. Patch was not, and the release note described one
    commit of the twelve.

    So this compares the public surface at the previous tag against this tree
    and fails when a PATCH bump drops a name. It is deliberately noisy about
    keyword arguments, because those are what a caller writes down.
    """
    if _git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not a git checkout")
    # THE LAST RELEASE REACHABLE FROM HEAD, not "the newest tag that is not this
    # version". The first version did the latter and was PERMANENTLY RED: after
    # 1.4.5 shipped, it kept comparing against v1.4.4 and kept reporting the
    # `GraphSpec` removal that 1.4.5 had already released. A check that is red
    # for a reason you are supposed to ignore teaches you to ignore it, which is
    # the failure it exists to prevent.
    described = _git("describe", "--tags", "--abbrev=0", "--match", "v*")
    if described.returncode != 0:
        pytest.skip("no earlier tag to compare against")
    previous = described.stdout.strip()

    major, minor, patch = (int(n) for n in probability_flow.__version__.split("."))
    was = previous.lstrip("v").split(".")
    if (int(was[0]), int(was[1]), int(was[2])) == (major, minor, patch):
        pytest.skip(f"{previous} IS this version, so there is nothing new to "
                    "compare; this runs on the bump")
    if (int(was[0]), int(was[1])) != (major, minor):
        pytest.skip(f"v{probability_flow.__version__} is not a patch bump over "
                    f"{previous}")

    lost = {}
    for path in SURFACE:
        old = _git("show", f"{previous}:{path}")
        if old.returncode != 0:
            continue
        gone = _public_names(old.stdout) - _public_names(
            (ROOT / path).read_text())
        if gone:
            lost[path] = sorted(gone)
    assert not lost, (
        f"v{probability_flow.__version__} is a PATCH over {previous} and "
        "drops public names:\n  "
        + "\n  ".join(f"{k}: {v}" for k, v in lost.items())
        + "\n\nA caller pinned inside this series breaks. Either keep them, or "
        "bump the MINOR and say so in the release note. Check the diff between "
        "the TAGS, not the diff of your own commit."
    )

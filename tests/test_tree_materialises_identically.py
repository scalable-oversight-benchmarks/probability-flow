"""Every tracked file must land on disk byte-identical to its blob, on any platform.

PORTED FROM `debate-pipeline` RATHER THAN REWRITTEN, deliberately: this defect has
now come up in three repositories and the version that actually reproduces it already
existed. Rewriting it would have meant re-deriving which two git settings matter.

WHY THIS REPOSITORY NEEDS IT. The generator stamps provenance into every document it
produces -- seed, spec, full commit sha, remote -- and `harvest/harvest.py` gates a
run on a known-answer sha256 over generated content. All of that assumes the checkout
IS the commit. Under `core.autocrlf=true`, every tracked file lands with different
bytes while git reports nothing wrong, so the artifacts would be correct and
unprovable. That is the same failure shape as provenance being absent, which this
repo has already fixed once today: the numbers check out and the claim about where
they came from cannot be substantiated.

The method is what reproduces it: clone into a sandbox with the Windows-hostile
settings FORCED ON, then compare each file's on-disk bytes against the blob.
`core.autocrlf=true` is the Git-for-Windows system default, so this is not a
hypothetical configuration -- it is what the other machine does by default.

"""
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _git(*args: str, cwd: Path, **kw) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                          check=True, **kw).stdout


@pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")
def test_checkout_under_windows_hostile_settings_is_byte_identical():
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "clone"
        # The two settings that bit us, forced on regardless of this machine's config.
        subprocess.run(["git", "-c", "core.autocrlf=true", "-c", "core.protectNTFS=true",
                        "clone", "--quiet", "--local", "--no-hardlinks",
                        str(REPO), str(dest)], check=True, capture_output=True)

        tracked = [p for p in _git("ls-files", "-z", cwd=dest).split("\0") if p]
        assert tracked, "clone produced no tracked files — the checkout itself failed"

        mismatched = []
        for rel in tracked:
            on_disk = (dest / rel).read_bytes()
            in_blob = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=dest,
                                     capture_output=True, check=True).stdout
            if hashlib.sha256(on_disk).hexdigest() != hashlib.sha256(in_blob).hexdigest():
                mismatched.append(rel)

        assert not mismatched, (
            "These files do NOT materialise byte-identically under core.autocrlf=true, so "
            "any digest pin on them fails on Windows while git reports nothing wrong: "
            f"{mismatched[:20]}{'...' if len(mismatched) > 20 else ''}. "
            "Add the extension to .gitattributes with `-text`."
        )


def test_gitattributes_exists_and_protects_the_formats_we_hash():
    # A fast guard that fails loudly if .gitattributes is ever deleted or gutted, without
    # waiting for the clone above.
    attrs = (REPO / ".gitattributes")
    assert attrs.is_file(), "no .gitattributes: core.autocrlf will rewrite every file on Windows"
    # Whitespace-insensitive: the point is the rule, not how it is aligned.
    rules = {tuple(line.split()) for line in attrs.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")}
    for ext in (".json", ".ndjson", ".jsonl"):
        assert (f"*{ext}", "-text") in rules, \
            f"*{ext} must be marked -text; run records and graphs are hashed and pinned"

"""Copy the executed notebooks and the worked documents into `docs/` at build time.

The notebooks are generated artifacts that live in `notebook/`, next to the
builders that produce them. A COMMITTED copy inside `docs/` would be a second
one, and a second copy of a notebook is how a page ends up rendering outputs that
no longer match the code that claims to produce them.

So the copy is made at build time and gitignored. `notebook/` stays the one
source, and the site cannot render a notebook older than the one in the tree.

The notebook is NOT executed here. Its committed outputs are what gets rendered,
which is the point: re-executing updates what a notebook COMPUTED without
touching what its prose CLAIMS, and the suite is what keeps those in step.
"""

import shutil
from pathlib import Path

#: notebook in `notebook/` -> page name inside `docs/`
STAGED = {"tutorial.ipynb": "tutorial.ipynb"}

#: The worked documents the format reference links to. They are SERVED by the
#: site rather than linked into the repository, because the repository is private
#: and a link into it is dead for exactly the reader this site is for.
EXAMPLES = ["speeding-camera.json", "twelve-angry-men.json"]


def on_pre_build(config, **kwargs):
    root = Path(config["config_file_path"]).parent
    docs = Path(config["docs_dir"])
    for source, target in STAGED.items():
        src = root / "notebook" / source
        if not src.exists():
            raise FileNotFoundError(
                f"{src} is missing, so the site cannot render it. Build it with "
                f"`uv run python notebook/build_{Path(source).stem}.py` and "
                "execute it before building the site."
            )
        shutil.copy2(src, docs / target)

    (docs / "examples").mkdir(exist_ok=True)
    for name in EXAMPLES:
        src = root / "examples" / name
        if not src.exists():
            raise FileNotFoundError(
                f"{src} is missing, and the format reference links to it."
            )
        shutil.copy2(src, docs / "examples" / name)

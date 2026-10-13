"""Copy the worked documents into `docs/` at build time.

They are SERVED by the site rather than linked into the repository, because the
repository is private and a link into it is dead for exactly the reader this
site is for. The one copy that is not generated lives in `examples/`, beside the
script that writes it, so the site cannot serve a document older than the tree.

This hook used to stage `notebook/tutorial.ipynb` as a page too. The tutorial is
now hosted on Colab instead, where a reader can run it, which is the thing a
notebook is for and the thing a static page cannot offer.
"""

import shutil
from pathlib import Path

#: The worked documents the format reference links to.
EXAMPLES = ["speeding-camera.json", "twelve-angry-men.json"]


def on_pre_build(config, **kwargs):
    root = Path(config["config_file_path"]).parent
    docs = Path(config["docs_dir"])
    (docs / "examples").mkdir(exist_ok=True)
    for name in EXAMPLES:
        src = root / "examples" / name
        if not src.exists():
            raise FileNotFoundError(
                f"{src} is missing, and the format reference links to it."
            )
        shutil.copy2(src, docs / "examples" / name)

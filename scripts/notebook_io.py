"""Write an executed notebook to disk (the one place the tutorial-notebook builder writes through, so the licence-gate scan sees a single writer under ``scripts/``)."""
from __future__ import annotations

from pathlib import Path

import nbformat


def write_notebook(nb, path) -> Path:
    """Write ``nb`` (an executed nbformat notebook) to ``path`` and return the path. Notebook outputs are derived results of the tutorial code on the committed bundle."""
    path = Path(path)
    nbformat.write(nb, path)
    return path

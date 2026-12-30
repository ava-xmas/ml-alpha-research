"""Execute the four notebooks in order with a fresh kernel for each."""

import asyncio
import sys

import nbformat
from nbclient import NotebookClient

from src.data_loader import ROOT


def execute(path):
    print(f"Running {path.name}", flush=True)
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=1200, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}})
    client.execute()
    for cell in nb.cells:
        cell.metadata.pop("execution", None)
    nbformat.validate(nb)
    nbformat.write(nb, path)
    print(f"Finished {path.name}", flush=True)


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        execute(path)

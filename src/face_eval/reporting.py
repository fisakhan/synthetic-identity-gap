"""Run naming and result files.

Every result of a run lives in ``results/<dataset>/<run name>/`` and every file name starts
with the full run name ``<dataset>__<model id>__<detector tag>``, so files stay identifiable
when copied elsewhere.
"""

import csv
import json
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from .metrics import PairScores

logger = logging.getLogger(__name__)


class RunOutputs:
    """Output directory and file naming of one run."""

    def __init__(self, results_root: Path, dataset_name: str, *name_parts: str):
        self.dataset_name = dataset_name
        self.run_name = "__".join((dataset_name, *name_parts))
        self.directory = results_root / dataset_name / "__".join(name_parts)
        self.directory.mkdir(parents=True, exist_ok=True)

    def file(self, artifact: str, extension: str) -> Path:
        """Path of ``<run name>_<artifact>.<extension>`` inside the run directory."""
        return self.directory / f"{self.run_name}_{artifact}.{extension}"


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2, default=str) + "\n")
    logger.info("Wrote %s", path)


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    logger.info("Wrote %s", path)


def write_error_pairs(
    path: Path, pairs: PairScores, mask: np.ndarray, paths: Sequence[Path], highest_first: bool
) -> int:
    """Write the pairs selected by ``mask`` sorted by score and return how many there are."""
    selected = np.flatnonzero(mask)
    order = np.argsort(pairs.scores[selected])
    selected = selected[order[::-1] if highest_first else order]
    write_csv(path, ("image_1", "image_2", "score"),
              ((paths[pairs.first[i]], paths[pairs.second[i]], f"{pairs.scores[i]:.4f}") for i in selected))
    return int(selected.size)


def save_embeddings(path: Path, embeddings: np.ndarray, paths: Sequence[Path], identities: Sequence[str]) -> None:
    """Store embeddings with their image paths and identities, e.g. for re-plotting without re-extraction."""
    np.savez_compressed(path, embeddings=embeddings, paths=np.array([str(p) for p in paths]),
                        identities=np.array(identities))
    logger.info("Wrote %s", path)


def append_summary_row(path: Path, row: dict) -> None:
    """Append one run to a dataset-wide summary CSV, creating it (with header) if needed."""
    if path.exists():
        with path.open(newline="") as handle:
            header = next(csv.reader(handle), [])
        if header != list(row):
            logger.warning("Not appending to %s: its columns differ from this run's (different --far?)", path)
            return
    else:
        header = []
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not header:
            writer.writeheader()
        writer.writerow(row)
    logger.info("Appended run to %s", path)

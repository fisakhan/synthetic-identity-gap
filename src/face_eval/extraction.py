"""Embedding extraction over a whole dataset, detecting each face once for all recognizers."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .dataset import ImageRecord
from .detection import FaceDetector
from .recognizers import FaceRecognizer

logger = logging.getLogger(__name__)


class FaceNotFoundError(RuntimeError):
    """Raised in strict mode when an image is unreadable or contains no face."""


@dataclass
class ExtractionResult:
    """Embeddings of all images in which a face was found.

    Attributes:
        paths: Image paths, one per embedded image.
        identities: Identity of each embedded image.
        embeddings: Recognizer key -> (num_images, dim) float32 matrix, rows aligned with ``paths``.
        failures: (image path, reason) for every image that could not be embedded.
    """

    paths: list[Path] = field(default_factory=list)
    identities: list[str] = field(default_factory=list)
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    failures: list[tuple[Path, str]] = field(default_factory=list)


def extract_embeddings(
    records: list[ImageRecord],
    detector: FaceDetector,
    recognizers: list[FaceRecognizer],
    strict: bool = False,
) -> ExtractionResult:
    """Detect the primary face of every image and embed it with every recognizer.

    Images that are unreadable or contain no face are recorded in ``failures`` and skipped,
    or abort the run with :class:`FaceNotFoundError` if ``strict`` is set.
    """
    result = ExtractionResult()
    rows: dict[str, list[np.ndarray]] = {recognizer.key: [] for recognizer in recognizers}

    for record in tqdm(records, desc="Extracting embeddings", unit="img"):
        image = cv2.imread(str(record.path))
        face = detector.detect_primary(image) if image is not None else None
        if face is None:
            reason = "unreadable image" if image is None else "no face detected"
            if strict:
                raise FaceNotFoundError(f"{record.path}: {reason}")
            logger.warning("Skipping %s: %s", record.path, reason)
            result.failures.append((record.path, reason))
            continue

        for recognizer in recognizers:
            rows[recognizer.key].append(recognizer.embed(image, face))
        result.paths.append(record.path)
        result.identities.append(record.identity)

    result.embeddings = {key: np.stack(vectors) if vectors else np.empty((0, 0), np.float32) for key, vectors in rows.items()}
    logger.info("Embedded %d of %d images (%d failed)", len(result.paths), len(records), len(result.failures))
    return result

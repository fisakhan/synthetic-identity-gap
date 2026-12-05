"""Verify whether the faces in two images belong to the same person.

The face in each image is detected and aligned once, then compared by each face recognition model:
InsightFace (ArcFace R100, Glint360K), CurricularFace (IR-101), UniFace (R50), Tencent TFace (IR-101, Glint360K)
and Arc2Face's identity encoder (ArcFace IR-100, WebFace42M).
Every model computes the cosine similarity of the two face embeddings and accepts the pair as the same
person when the similarity reaches that model's threshold. The script prints one row per model and whether the models agree.

The current threshold makes sure FAR = 1e-5.

Usage:
    python 1_verify.py ../data/FEI26/id001/1-01.jpg ../data/FEI26/id001/1-02.jpg
    python 1_verify.py a.jpg b.jpg --models insightface uniface
    python 1_verify.py a.jpg b.jpg --threshold uniface=0.35 --threshold insightface=0.40

Exit code: 0 when the comparison ran (whatever the verdict), 1 when an image could not be used.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from insightface.app.common import Face

from face_eval.cli import add_detector_arguments, add_runtime_arguments, detector_config_from_args, setup_logging
from face_eval.detection import FaceDetector
from face_eval.recognizers import create_recognizer
from face_eval.thresholds import FAR_1E5_THRESHOLDS

logger = logging.getLogger(__name__)

MODELS = ("insightface", "curricularface", "uniface", "glint360k", "arc2face")

# Thresholds at FAR = 1e-5 measured on HPID26 (see face_eval/thresholds.py); override them with --threshold.
DEFAULT_THRESHOLDS = FAR_1E5_THRESHOLDS


class VerificationError(Exception):
    """An input image cannot be used for verification."""


@dataclass(frozen=True)
class DetectedFace:
    """An input image together with the face found in it."""

    path: Path
    image: np.ndarray
    face: Face


@dataclass(frozen=True)
class ModelVerdict:
    """The outcome of comparing the two faces with one model."""

    model_id: str
    similarity: float
    threshold: float

    @property
    def is_match(self) -> bool:
        return self.similarity >= self.threshold


def detect_face(detector: FaceDetector, path: Path) -> DetectedFace:
    """Read an image and detect the face to compare in it."""
    image = cv2.imread(str(path))
    if image is None:
        raise VerificationError(f"Could not read image: {path}")
    face = detector.detect_primary(image)
    if face is None:
        raise VerificationError(f"No face detected in: {path}")
    return DetectedFace(path=path, image=image, face=face)


def compare_faces(model_key: str, first: DetectedFace, second: DetectedFace, threshold: float,
                  gpu_id: int) -> ModelVerdict:
    """Compare two faces with one model. Embeddings are L2-normalised, so their dot product is the cosine similarity."""
    recognizer = create_recognizer(model_key, gpu_id=gpu_id)
    first_embedding = recognizer.embed(first.image, first.face)
    second_embedding = recognizer.embed(second.image, second.face)
    similarity = float(np.dot(first_embedding, second_embedding))
    return ModelVerdict(model_id=recognizer.model_id, similarity=similarity, threshold=threshold)


def overall_verdict(verdicts: Sequence[ModelVerdict]) -> str:
    """Summarise whether the models agree."""
    matches = sum(verdict.is_match for verdict in verdicts)
    if matches == len(verdicts):
        return "All models agree: SAME PERSON"
    if matches == 0:
        return "All models agree: DIFFERENT PEOPLE"
    return f"Models disagree: {matches} of {len(verdicts)} say SAME PERSON"


def print_report(first: Path, second: Path, verdicts: Sequence[ModelVerdict]) -> None:
    width = 76
    print()
    print(f"Image 1: {first}")
    print(f"Image 2: {second}")
    print("=" * width)
    print(f"{'MODEL':<38} {'SIMILARITY':>10} {'THRESHOLD':>10}  RESULT")
    print("-" * width)
    for verdict in verdicts:
        result = "SAME PERSON" if verdict.is_match else "DIFFERENT"
        print(f"{verdict.model_id:<38} {verdict.similarity:>10.4f} {verdict.threshold:>10.3f}  {result}")
    print("=" * width)
    print(overall_verdict(verdicts))
    print()


def parse_threshold(text: str) -> tuple[str, float]:
    """Parse a ``MODEL=VALUE`` command-line argument."""
    model, separator, value = text.partition("=")
    if not separator or model not in MODELS:
        raise argparse.ArgumentTypeError(f"expected MODEL=VALUE with MODEL one of {', '.join(MODELS)}, got '{text}'")
    try:
        return model, float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"threshold must be a number, got '{value}'") from None


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify whether the faces in two images belong to the same person.")
    parser.add_argument("image1", type=Path, help="first image")
    parser.add_argument("image2", type=Path, help="second image")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS),
                        help="models to compare with (default: all)")
    parser.add_argument("--threshold", type=parse_threshold, action="append", default=[], metavar="MODEL=VALUE",
                        help="override a model's decision threshold; can be repeated "
                             f"(defaults: {', '.join(f'{m}={t}' for m, t in DEFAULT_THRESHOLDS.items())})")
    add_detector_arguments(parser)
    add_runtime_arguments(parser)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    thresholds = {**DEFAULT_THRESHOLDS, **dict(args.threshold)}

    try:
        detector = FaceDetector(detector_config_from_args(args), gpu_id=args.gpu_id)
        first = detect_face(detector, args.image1)
        second = detect_face(detector, args.image2)
        verdicts = [compare_faces(model, first, second, thresholds[model], args.gpu_id) for model in args.models]
    except (VerificationError, FileNotFoundError) as error:
        logger.error("%s", error)
        return 1

    print_report(args.image1, args.image2, verdicts)
    return 0


if __name__ == "__main__":
    sys.exit(main())

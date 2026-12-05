"""Command-line plumbing shared by the numbered scripts in ``src/``."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from .detection import DetectorConfig, FaceDetector
from .evaluation import run_evaluation
from .extraction import FaceNotFoundError
from .metrics import DEFAULT_FAR_TARGETS
from .paths import RESULTS_DIR, resolve_dataset
from .recognizers import RECOGNIZERS, create_recognizer
from .reporting import RunOutputs

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    """Log to stderr and, if given, additionally to ``log_file``."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="w"))
    logging.basicConfig(level=level, format=LOG_FORMAT, handlers=handlers, force=True)


def add_dataset_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("dataset", help="dataset name under data/ (e.g. HPID26) or path to a dataset directory "
                                        "laid out as <dataset>/<identity>/<image>")


def add_detector_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = DetectorConfig()
    group = parser.add_argument_group("face detection")
    group.add_argument("--det-size", type=int, default=defaults.det_size,
                       help="SCRFD input resolution (default: %(default)s)")
    group.add_argument("--det-thresh", type=float, default=defaults.det_thresh,
                       help="minimum detection confidence (default: %(default)s)")
    group.add_argument("--min-face-score", type=float, default=defaults.min_face_score,
                       help="minimum confidence to be preferred as the primary face (default: %(default)s)")


def add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("runtime")
    group.add_argument("--gpu-id", type=int, default=0, help="GPU to use; -1 runs on CPU (default: %(default)s)")
    group.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))


def add_output_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("output")
    group.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                       help="root directory for results (default: %(default)s)")
    group.add_argument("--dpi", type=int, default=300, help="resolution of saved figures (default: %(default)s)")


def detector_config_from_args(args: argparse.Namespace) -> DetectorConfig:
    return DetectorConfig(det_size=args.det_size, det_thresh=args.det_thresh, min_face_score=args.min_face_score)


def run_evaluation_cli(recognizer_key: str, argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``<n>_<recognizer>_evaluation.py`` scripts. Returns the process exit code."""
    recognizer_cls = RECOGNIZERS[recognizer_key]
    parser = argparse.ArgumentParser(
        description=f"1:1 face verification evaluation of {recognizer_cls.display_name} on all image pairs of a "
                    "dataset. Writes metrics, error pairs, embeddings and figures to "
                    "<results-dir>/<dataset>/<model id>__<detector tag>/.",
    )
    add_dataset_argument(parser)
    parser.add_argument("--weights", type=Path, default=None,
                        help=f"model weights (default: {recognizer_cls.default_weights})")
    parser.add_argument("--far", type=float, nargs="+", default=list(DEFAULT_FAR_TARGETS),
                        help="FAR operating points for TAR@FAR (default: %(default)s)")
    parser.add_argument("--strict", action="store_true",
                        help="abort if an image is unreadable or has no face (default: skip and record it)")
    add_detector_arguments(parser)
    add_output_arguments(parser)
    add_runtime_arguments(parser)
    args = parser.parse_args(argv)

    setup_logging(args.log_level)
    try:
        dataset_dir = resolve_dataset(args.dataset)
        detector_config = detector_config_from_args(args)
        recognizer = create_recognizer(recognizer_key, weights=args.weights, gpu_id=args.gpu_id)
        outputs = RunOutputs(args.results_dir, dataset_dir.name, recognizer.model_id, detector_config.tag)
        setup_logging(args.log_level, log_file=outputs.file("log", "txt"))
        detector = FaceDetector(detector_config, gpu_id=args.gpu_id)
        run_evaluation(dataset_dir, recognizer, detector, outputs, far_targets=tuple(args.far), strict=args.strict,
                       dpi=args.dpi)
    except (FileNotFoundError, ValueError, FaceNotFoundError) as error:
        logger.error("%s", error)
        return 1
    return 0


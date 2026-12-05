"""End-to-end 1:1 verification evaluation of one recognizer on one dataset."""

import logging
import platform
import time
from dataclasses import asdict
from datetime import datetime
from importlib import metadata
from pathlib import Path

from .dataset import scan_dataset
from .detection import DetectorConfig, FaceDetector
from .extraction import extract_embeddings
from .metrics import DEFAULT_FAR_TARGETS, VerificationMetrics, compute_metrics, compute_pair_scores
from .plotting import plot_det, plot_roc_pr, plot_score_distribution
from .recognizers import FaceRecognizer
from .reporting import RunOutputs, append_summary_row, save_embeddings, write_csv, write_error_pairs, write_json

logger = logging.getLogger(__name__)

_REPORTED_PACKAGES = ("insightface", "onnxruntime-gpu", "onnxruntime", "torch", "numpy", "scikit-learn", "opencv-python")


def run_evaluation(
    dataset_dir: Path,
    recognizer: FaceRecognizer,
    detector: FaceDetector,
    outputs: RunOutputs,
    far_targets: tuple[float, ...] = DEFAULT_FAR_TARGETS,
    strict: bool = False,
    dpi: int = 300,
) -> VerificationMetrics:
    """Evaluate ``recognizer`` on all image pairs of a dataset and write every result file.

    Files written to ``outputs.directory`` (all prefixed with the run name):
        metrics.json              configuration, counts and all metrics
        embeddings.npz            embeddings, image paths and identities
        failed_images.csv         images skipped because they were unreadable or had no face
        false_matches.csv         impostor pairs accepted at the EER threshold (highest score first)
        false_non_matches.csv     genuine pairs rejected at the EER threshold (lowest score first)
        score_distribution.png    genuine/impostor histograms
        roc_pr_curves.png         ROC (linear, log-log) and precision-recall curves
        det_curves.png            FNMR vs FMR (linear, log-log)
    It also appends one row to ``results/<dataset>/<dataset>_evaluation_summary.csv``.
    """
    started = time.perf_counter()
    dataset_name = outputs.dataset_name
    logger.info("Evaluating %s (%s) on %s [%s]", recognizer.display_name, recognizer.model_id, dataset_name, dataset_dir)

    records = scan_dataset(dataset_dir)
    logger.info("Found %d images of %d identities", len(records), len({r.identity for r in records}))

    extraction = extract_embeddings(records, detector, [recognizer], strict=strict)
    embeddings = extraction.embeddings[recognizer.key]
    save_embeddings(outputs.file("embeddings", "npz"), embeddings, extraction.paths, extraction.identities)
    write_csv(outputs.file("failed_images", "csv"), ("image", "reason"), extraction.failures)

    pairs = compute_pair_scores(embeddings, extraction.identities)
    metrics, curves = compute_metrics(pairs, far_targets)

    accepted = pairs.scores >= metrics.eer_threshold
    num_false_matches = write_error_pairs(outputs.file("false_matches", "csv"), pairs, accepted & ~pairs.genuine,
                                          extraction.paths, highest_first=True)
    num_false_non_matches = write_error_pairs(outputs.file("false_non_matches", "csv"), pairs,
                                              ~accepted & pairs.genuine, extraction.paths, highest_first=False)

    title = f"{recognizer.display_name} ({recognizer.model_id}) on {dataset_name}  |  {detector.config.tag}"
    plot_score_distribution(pairs.genuine_scores, pairs.impostor_scores, metrics, title,
                            outputs.file("score_distribution", "png"), dpi=dpi)
    plot_roc_pr(curves, metrics, title, outputs.file("roc_pr_curves", "png"), dpi=dpi)
    plot_det(curves, metrics, title, outputs.file("det_curves", "png"), dpi=dpi)
    logger.info("Wrote figures to %s", outputs.directory)

    elapsed = time.perf_counter() - started
    write_json(outputs.file("metrics", "json"), {
        "run_name": outputs.run_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed, 1),
        "dataset": {"name": dataset_name, "path": dataset_dir, "num_images": len(records),
                    "num_identities": len({r.identity for r in records}),
                    "num_embedded": len(extraction.paths), "num_failed": len(extraction.failures)},
        "recognizer": {"key": recognizer.key, "model_id": recognizer.model_id, "weights": recognizer.weights},
        "detector": asdict(detector.config),
        "metrics": asdict(metrics),
        "errors_at_eer_threshold": {"false_matches": num_false_matches, "false_non_matches": num_false_non_matches},
        "environment": {"python": platform.python_version(), **_package_versions()},
    })
    append_summary_row(outputs.directory.parent / f"{dataset_name}_evaluation_summary.csv",
                       _summary_row(outputs.run_name, recognizer, detector.config, len(extraction.paths),
                                    len(extraction.failures), metrics))

    _log_summary(recognizer, dataset_name, metrics, len(extraction.failures), elapsed)
    return metrics


def _summary_row(run_name: str, recognizer: FaceRecognizer, config: DetectorConfig, num_embedded: int,
                 num_failed: int, metrics: VerificationMetrics) -> dict:
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": run_name,
        "model_id": recognizer.model_id,
        "detector": config.tag,
        "num_embedded": num_embedded,
        "num_failed": num_failed,
        "num_genuine_pairs": metrics.num_genuine,
        "num_impostor_pairs": metrics.num_impostor,
        "roc_auc": f"{metrics.roc_auc:.6f}",
        "average_precision": f"{metrics.average_precision:.6f}",
        "eer": f"{metrics.eer:.6f}",
        "eer_threshold": f"{metrics.eer_threshold:.4f}",
    }
    for point in metrics.tar_at_far:
        row[f"tar@far={point.far_target:g}"] = f"{point.tar:.6f}"
    return row


def _package_versions() -> dict[str, str]:
    versions = {}
    for package in _REPORTED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _log_summary(recognizer: FaceRecognizer, dataset_name: str, metrics: VerificationMetrics, num_failed: int,
                 elapsed: float) -> None:
    lines = [
        f"{recognizer.display_name} ({recognizer.model_id}) on {dataset_name}",
        f"  Pairs                : {metrics.num_pairs} ({metrics.num_genuine} genuine, {metrics.num_impostor} impostor)",
        f"  Images skipped       : {num_failed}",
        f"  ROC-AUC              : {metrics.roc_auc:.4f}",
        f"  Average precision    : {metrics.average_precision:.4f}",
        f"  EER                  : {metrics.eer * 100:.2f}% (threshold {metrics.eer_threshold:.4f})",
    ]
    for point in metrics.tar_at_far:
        lines.append(f"  TAR @ FAR={point.far_target:<8g}: {point.tar * 100:.2f}% (threshold {point.threshold:.4f})")
    lines.append(f"  Elapsed              : {elapsed:.1f} s")
    logger.info("Evaluation summary\n%s", "\n".join(lines))

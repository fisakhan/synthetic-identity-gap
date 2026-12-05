"""Control analyses of the generated-images study.

1. CFPW without the failed generation: CFPW identity ``100`` was generated as a different, often
   cartoon-like person. Every protocol of CFPW26 is recomputed with and without that identity.
2. NCKU with greyscale generated images: the real NCKU images are greyscale, the Arc2Face images are in
   colour. The generated images of NCKU26 are converted to greyscale (and back to three channels, as the
   real images are stored), detected and embedded again with every model, and every protocol is
   recomputed, so the colour difference can be separated from the rest of the real-generated gap.

Both use the protocols, metrics and real-pair thresholds of ``7_generated_images_study.py``.
Run the evaluation scripts 3-6 and 8 on CFPW26 and NCKU26 first. Results go to
results/revision_controls/.

Usage:
    python 10_revision_controls.py
    python 10_revision_controls.py --cpu
    python 10_revision_controls.py --only greyscale
"""

import argparse
import importlib
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from face_eval.cli import setup_logging
from face_eval.detection import DetectorConfig, FaceDetector
from face_eval.metrics import compute_pair_scores
from face_eval.paths import RESULTS_DIR
from face_eval.recognizers import RECOGNIZERS
from face_eval.reporting import write_csv

study = importlib.import_module("7_generated_images_study")

logger = logging.getLogger(__name__)

FAILED_GENERATION = ("CFPW", "100")
GREYSCALE_BASE = "NCKU"
TRANSFER_FAR = 1e-5


def protocol_rows(embeddings: "study.Embeddings", key: dict) -> list[dict]:
    """Verification per protocol, plus FAR and TAR at the real-pair threshold for FAR = 1e-5."""
    generated = embeddings.is_generated
    pairs = compute_pair_scores(embeddings.vectors, list(embeddings.identities))
    pair_type = generated[pairs.first].astype(np.int8) + generated[pairs.second]
    protocol_pairs = {name: study.subset(pairs, np.isin(pair_type, types))
                      for name, types in study.PROTOCOLS.items()}
    rows = {name: {**key, "protocol": name, **study.verification_row(selected)}
            for name, selected in protocol_pairs.items()}
    threshold = rows["real"][f"threshold_at_far_{TRANSFER_FAR:.0e}"]
    for name, selected in protocol_pairs.items():
        far = float(np.mean(selected.impostor_scores >= threshold))
        rows[name].update({"real_threshold_1e-05": threshold,
                           "far_at_real_threshold": far,
                           "far_multiple_of_target": far / TRANSFER_FAR,
                           "tar_at_real_threshold": float(np.mean(selected.genuine_scores >= threshold))})
    return list(rows.values())


def without_identity(embeddings: "study.Embeddings", identity: str) -> "study.Embeddings":
    keep = embeddings.identities != identity
    return study.Embeddings(paths=embeddings.paths[keep], identities=embeddings.identities[keep],
                            vectors=embeddings.vectors[keep])


def greyscale(image: np.ndarray) -> np.ndarray:
    """BGR colour image -> greyscale, stored as three equal channels like the real NCKU images."""
    return cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def greyscale_generated(embeddings: "study.Embeddings", model: str, detector: FaceDetector,
                        gpu_id: int) -> tuple["study.Embeddings", list[str]]:
    """Replace the embeddings of the generated images by those of their greyscale versions."""
    recognizer = RECOGNIZERS[model](gpu_id=gpu_id)
    vectors = embeddings.vectors.copy()
    undetected = []
    for index in np.flatnonzero(embeddings.is_generated):
        path = embeddings.paths[index]
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(f"Cannot read {path}")
        image = greyscale(image)
        face = detector.detect_primary(image)
        if face is None:  # keep the colour embedding so the pair counts stay identical, and report it
            undetected.append(path)
            continue
        vectors[index] = recognizer.embed(image, face)
    return study.Embeddings(paths=embeddings.paths, identities=embeddings.identities, vectors=vectors), undetected


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="evaluation results to read")
    parser.add_argument("--cpu", action="store_true", help="run the models on the CPU")
    parser.add_argument("--only", choices=("failed", "greyscale"), help="run only one of the analyses")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.results_dir / "revision_controls"
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.log_level, log_file=output_dir / "revision_controls_log.txt")
    gpu_id = -1 if args.cpu else 0

    def save(name: str, rows: list[dict]) -> None:
        write_csv(output_dir / f"{name}.csv", list(rows[0]),
                  ([f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for v in row.values()] for row in rows))

    def wanted(name: str) -> bool:
        return args.only in (None, name)

    if wanted("failed"):
        failed_generation_analysis(args, save)
    if wanted("greyscale"):
        greyscale_analysis(args, save, gpu_id)
    return 0


def failed_generation_analysis(args, save) -> None:
    base, identity = FAILED_GENERATION
    rows = []
    for model in study.MODELS:
        logger.info("%s26 with and without identity %s: %s", base, identity, model)
        embeddings = study.load_embeddings(args.results_dir, f"{base}26", model)
        key = {"base": base, "model": model}
        rows += protocol_rows(embeddings, {**key, "variant": "all identities"})
        rows += protocol_rows(without_identity(embeddings, identity), {**key, "variant": f"without {identity}"})
    save(f"{base}_without_identity_{identity}", rows)


def greyscale_analysis(args, save, gpu_id: int) -> None:
    detector = FaceDetector(DetectorConfig(), gpu_id=gpu_id)
    rows, undetected_rows = [], []
    for model in study.MODELS:
        logger.info("%s26 with colour and greyscale generated images: %s", GREYSCALE_BASE, model)
        embeddings = study.load_embeddings(args.results_dir, f"{GREYSCALE_BASE}26", model)
        key = {"base": GREYSCALE_BASE, "model": model}
        rows += protocol_rows(embeddings, {**key, "variant": "colour generated"})
        grey, undetected = greyscale_generated(embeddings, model, detector, gpu_id)
        rows += protocol_rows(grey, {**key, "variant": "greyscale generated"})
        undetected_rows += [{"model": model, "path": path} for path in undetected]
        logger.info("%d generated images not detected after greyscale conversion", len(undetected))
    save(f"{GREYSCALE_BASE}_greyscale_generated", rows)
    if undetected_rows:
        save(f"{GREYSCALE_BASE}_greyscale_undetected", undetected_rows)


if __name__ == "__main__":
    sys.exit(main())

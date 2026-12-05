"""Compare the genuine/impostor score distributions of several recognizers on one dataset.

Faces are detected once and embedded with every selected model. Writes a stacked log-scale
histogram (one panel per model) and the genuine pairs that any model scores below
``--low-threshold`` (candidates for false rejections or label errors) to
results/<dataset>/<model ids joined by _vs_>__<detector tag>/.

Usage:
    python 2_frequency_distribution.py kapara
    python 2_frequency_distribution.py HPID26 --models insightface curricularface uniface
"""

import argparse
import logging
import sys

import numpy as np

from face_eval.cli import (add_dataset_argument, add_detector_arguments, add_output_arguments, add_runtime_arguments,
                           detector_config_from_args, setup_logging)
from face_eval.dataset import scan_dataset
from face_eval.detection import FaceDetector
from face_eval.extraction import extract_embeddings
from face_eval.metrics import compute_pair_scores
from face_eval.paths import resolve_dataset
from face_eval.plotting import plot_score_distribution_comparison
from face_eval.recognizers import RECOGNIZERS, create_recognizer
from face_eval.reporting import RunOutputs, write_csv

logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_dataset_argument(parser)
    parser.add_argument("--models", nargs="+", choices=list(RECOGNIZERS), default=["insightface", "glint360k"],
                        help="recognizers to compare (default: %(default)s)")
    parser.add_argument("--low-threshold", type=float, default=0.45,
                        help="report genuine pairs scoring below this for any model (default: %(default)s)")
    parser.add_argument("--bins", type=int, default=100, help="histogram bins over [-1, 1] (default: %(default)s)")
    add_detector_arguments(parser)
    add_output_arguments(parser)
    add_runtime_arguments(parser)
    args = parser.parse_args()
    setup_logging(args.log_level)

    try:
        dataset_dir = resolve_dataset(args.dataset)
        records = scan_dataset(dataset_dir)
    except (FileNotFoundError, ValueError) as error:
        logger.error("%s", error)
        return 1

    config = detector_config_from_args(args)
    recognizers = [create_recognizer(key, gpu_id=args.gpu_id) for key in args.models]
    model_ids = "_vs_".join(recognizer.model_id for recognizer in recognizers)
    outputs = RunOutputs(args.results_dir, dataset_dir.name, model_ids, config.tag)
    setup_logging(args.log_level, log_file=outputs.file("log", "txt"))

    extraction = extract_embeddings(records, FaceDetector(config, gpu_id=args.gpu_id), recognizers)
    write_csv(outputs.file("failed_images", "csv"), ("image", "reason"), extraction.failures)

    pair_scores = {r.key: compute_pair_scores(extraction.embeddings[r.key], extraction.identities) for r in recognizers}
    reference = pair_scores[recognizers[0].key]  # pair order and labels are identical for all models
    genuine = reference.genuine
    logger.info("Pairs: %d (%d genuine, %d impostor)", genuine.size, genuine.sum(), (~genuine).sum())

    plot_score_distribution_comparison(
        [(r.model_id, pair_scores[r.key].genuine_scores, pair_scores[r.key].impostor_scores) for r in recognizers],
        title=f"Score distributions on {dataset_dir.name} ({genuine.size} pairs)  |  {config.tag}",
        path=outputs.file("score_distribution", "png"), num_bins=args.bins, dpi=args.dpi,
    )
    logger.info("Wrote %s", outputs.file("score_distribution", "png"))

    low = genuine & np.any([pair_scores[r.key].scores < args.low_threshold for r in recognizers], axis=0)
    write_csv(
        outputs.file(f"genuine_below_{args.low_threshold:.2f}", "csv"),
        ("image_1", "image_2", *(f"score_{r.model_id}" for r in recognizers)),
        ((extraction.paths[reference.first[i]], extraction.paths[reference.second[i]],
          *(f"{pair_scores[r.key].scores[i]:.4f}" for r in recognizers)) for i in np.flatnonzero(low)),
    )
    logger.info("%d genuine pairs score below %.2f for at least one model", low.sum(), args.low_threshold)
    return 0


if __name__ == "__main__":
    sys.exit(main())

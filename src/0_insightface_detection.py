"""Detect faces in an image and save a copy with boxes, confidences and the 5 landmarks drawn.

The face the evaluations would use (the primary face) is drawn in green, all others in orange.

Usage:
    python 0_insightface_detection.py ../data/kapara/ahmad/5.png
    python 0_insightface_detection.py image.jpg --output annotated.jpg --det-size 640
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from face_eval.cli import add_detector_arguments, add_runtime_arguments, detector_config_from_args, setup_logging
from face_eval.detection import FaceDetector, select_primary_face
from face_eval.paths import RESULTS_DIR

logger = logging.getLogger(__name__)

PRIMARY_COLOR = (0, 255, 0)
OTHER_COLOR = (0, 165, 255)


def annotate_faces(image: np.ndarray, faces: list, primary) -> np.ndarray:
    annotated = image.copy()
    for face in faces:
        color = PRIMARY_COLOR if face is primary else OTHER_COLOR
        x1, y1, x2, y2 = face.bbox.astype(int)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness=2)
        cv2.putText(annotated, f"{face.det_score:.2f}", (x1, max(y1 - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        # Landmark order: left eye, right eye, nose tip, left mouth corner, right mouth corner.
        for x, y in face.kps.astype(int):
            cv2.circle(annotated, (int(x), int(y)), radius=3, color=color, thickness=-1)
    return annotated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path, help="image to run face detection on")
    parser.add_argument("--output", type=Path, default=None,
                        help="annotated image to write (default: results/detections/<image>_<detector tag>.jpg)")
    add_detector_arguments(parser)
    add_runtime_arguments(parser)
    args = parser.parse_args()
    setup_logging(args.log_level)

    image = cv2.imread(str(args.image))
    if image is None:
        logger.error("Could not read image %s", args.image)
        return 1

    config = detector_config_from_args(args)
    faces = FaceDetector(config, gpu_id=args.gpu_id).detect(image)
    logger.info("Detected %d face(s) in %s", len(faces), args.image)
    primary = select_primary_face(faces, image.shape[1], image.shape[0], config.min_face_score) if faces else None
    for index, face in enumerate(faces):
        bbox = ", ".join(f"{value:.1f}" for value in face.bbox)
        logger.info("  face %d: score=%.3f bbox=[%s]%s", index, face.det_score, bbox,
                    " (primary)" if face is primary else "")

    output = args.output or RESULTS_DIR / "detections" / f"{args.image.stem}_{config.tag}.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), annotate_faces(image, faces, primary))
    logger.info("Wrote %s", output)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Detect a face in one image and compute its feature vector with Arc2Face's identity encoder.

Self-contained: needs only numpy, opencv-python and onnxruntime (or onnxruntime-gpu), not insightface.

The encoder is ``arcface.onnx`` from the Arc2Face release: ArcFace IR-100 trained on WebFace42M.
Arc2Face is conditioned on this model's embeddings. The pipeline reproduces InsightFace's:
  1. SCRFD face detection with ``det_10g.onnx`` (from InsightFace's buffalo_l pack), 320 x 320 input.
  2. Alignment of the largest confident face to 112 x 112 with its 5 landmarks (ArcFace template).
  3. Embedding of the aligned face and of its mirror image. The two are summed and L2-normalised,
     giving a 512-dimensional vector.

Model files (pass other locations with --detector / --encoder):
    ../models/buffalo_l/det_10g.onnx
    ../models/arc2face/arcface.onnx

Usage:
    python arc2face_embedding.py path/to/image.jpg
    python arc2face_embedding.py path/to/image.jpg --output embedding.npy --no-flip --cpu
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DETECTOR = PROJECT_ROOT / "models" / "buffalo_l" / "det_10g.onnx"
DEFAULT_ENCODER = PROJECT_ROOT / "models" / "arc2face" / "arcface.onnx"

# Landmark positions (eyes, nose tip, mouth corners) of the ArcFace 112 x 112 alignment template.
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


def onnx_session(path: Path, use_gpu: bool) -> ort.InferenceSession:
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}")
    wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
    providers = [p for p in wanted if p in ort.get_available_providers()]
    if "CUDAExecutionProvider" in providers and hasattr(ort, "preload_dlls"):
        # onnxruntime-gpu >= 1.21: load the CUDA/cuDNN libraries (e.g. from the nvidia-* pip packages)
        # before the first run; otherwise a run can fail with "Cannot load symbol cublasLtGetVersion".
        try:
            ort.preload_dlls()
        except Exception:
            pass
    options = ort.SessionOptions()
    options.log_severity_level = 3  # hide the harmless shape warning: det_10g was exported for 640 x 640 input
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)


@dataclass
class Face:
    bbox: np.ndarray  # x1, y1, x2, y2
    score: float
    landmarks: np.ndarray  # 5 x 2


class ScrfdDetector:
    """SCRFD face detector (det_10g.onnx): 3 feature strides, 2 anchors per location, 5 landmarks."""

    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2
    NMS_THRESHOLD = 0.4

    def __init__(self, path: Path, use_gpu: bool = True, input_size: int = 320, threshold: float = 0.2):
        self.session = onnx_session(path, use_gpu)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.input_size = input_size
        self.threshold = threshold

    def detect(self, image: np.ndarray) -> list[Face]:
        """Return all faces in a BGR image."""
        # Resize with the aspect ratio kept and pad to a square input (top-left aligned).
        size = self.input_size
        height, width = image.shape[:2]
        if height / width > 1:
            new_height, new_width = size, int(size * width / height)
        else:
            new_width, new_height = size, int(size * height / width)
        scale = new_height / height
        padded = np.zeros((size, size, 3), dtype=np.uint8)
        padded[:new_height, :new_width] = cv2.resize(image, (new_width, new_height))

        blob = cv2.dnn.blobFromImage(padded, 1.0 / 128.0, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        outputs = [o[0] if o.ndim == 3 else o for o in outputs]  # drop the batch dimension if present

        scores, boxes, landmarks = [], [], []
        n = len(self.STRIDES)
        for i, stride in enumerate(self.STRIDES):
            score = outputs[i].ravel()
            box_dist = outputs[i + n] * stride
            kps_dist = outputs[i + 2 * n] * stride

            cells = size // stride
            centers = np.stack(np.mgrid[:cells, :cells][::-1], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            centers = np.repeat(centers, self.NUM_ANCHORS, axis=0)

            keep = score >= self.threshold
            c = centers[keep]
            d = box_dist[keep]
            k = kps_dist[keep].reshape(-1, 5, 2)
            scores.append(score[keep])
            boxes.append(np.hstack([c - d[:, :2], c + d[:, 2:]]))
            landmarks.append(c[:, None, :] + k)

        scores = np.concatenate(scores)
        boxes = np.vstack(boxes) / scale
        landmarks = np.vstack(landmarks) / scale
        order = scores.argsort()[::-1]
        keep = self._nms(boxes[order], scores[order])
        return [Face(boxes[j], float(scores[j]), landmarks[j]) for j in order[keep]]

    def _nms(self, boxes: np.ndarray, scores: np.ndarray) -> list[int]:
        """Greedy non-maximum suppression on boxes sorted by descending score (InsightFace's +1 area convention)."""
        x1, y1, x2, y2 = boxes.T
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = np.arange(len(scores))
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            w = np.maximum(0.0, np.minimum(x2[i], x2[order[1:]]) - np.maximum(x1[i], x1[order[1:]]) + 1)
            h = np.maximum(0.0, np.minimum(y2[i], y2[order[1:]]) - np.maximum(y1[i], y1[order[1:]]) + 1)
            overlap = w * h / (areas[i] + areas[order[1:]] - w * h)
            order = order[1:][overlap <= self.NMS_THRESHOLD]
        return keep


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (Umeyama, 1991) mapping src points onto dst; returns a 2 x 3 matrix."""
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    covariance = dst_c.T @ src_c / len(src)
    u, s, vt = np.linalg.svd(covariance)
    d = np.ones(2)
    if np.linalg.det(covariance) < 0:
        d[1] = -1
    rotation = u @ np.diag(d) @ vt
    scale = (s * d).sum() / src_c.var(axis=0).sum()
    translation = dst_mean - scale * rotation @ src_mean
    return np.hstack([scale * rotation, translation[:, None]])


def align_face(image: np.ndarray, landmarks: np.ndarray, size: int = 112) -> np.ndarray:
    """Warp the face onto the ArcFace 5-landmark template (BGR, size x size)."""
    matrix = similarity_transform(landmarks.astype(np.float64), ARCFACE_TEMPLATE * size / 112.0)
    return cv2.warpAffine(image, matrix, (size, size), borderValue=0.0)


class ArcFaceEncoder:
    """ArcFace ONNX model: aligned 112 x 112 RGB face scaled to [-1, 1] -> 512-d feature vector."""

    def __init__(self, path: Path, use_gpu: bool = True):
        self.session = onnx_session(path, use_gpu)
        self.input_name = self.session.get_inputs()[0].name

    def features(self, aligned_bgr: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(aligned_bgr, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        return self.session.run(None, {self.input_name: blob})[0].ravel()


def largest_face(faces: list[Face], min_score: float = 0.5) -> Face:
    """Return the largest face with a confident detection; fall back to the most confident one."""
    confident = [f for f in faces if f.score >= min_score]
    if not confident:
        return max(faces, key=lambda f: f.score)
    return max(confident, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def load_models(detector_path: Path = DEFAULT_DETECTOR, encoder_path: Path = DEFAULT_ENCODER, use_gpu: bool = True):
    return ScrfdDetector(detector_path, use_gpu), ArcFaceEncoder(encoder_path, use_gpu)


def face_embedding(image: np.ndarray, detector: ScrfdDetector, encoder: ArcFaceEncoder, flip: bool = True):
    """Return (embedding, face) for the main face in a BGR image, or (None, None) if no face is found."""
    faces = detector.detect(image)
    if not faces:
        return None, None
    print("Determine largest face...")
    face = largest_face(faces)
    print("Align largest face...")
    aligned = align_face(image, face.landmarks)

    print("Compute feature vector...")
    vector = encoder.features(aligned)
    if flip:
        vector = vector + encoder.features(cv2.flip(aligned, 1))
    vector = vector / np.linalg.norm(vector)
    return vector.astype(np.float32), face


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, help="input image")
    parser.add_argument("--output", type=Path, help="save the embedding as a .npy file")
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR, help="path of det_10g.onnx")
    parser.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER, help="path of arcface.onnx")
    parser.add_argument("--no-flip", action="store_true", help="do not average with the mirrored face")
    parser.add_argument("--cpu", action="store_true", help="run on the CPU only")
    args = parser.parse_args()

    print("Reading image...")
    image = cv2.imread(str(args.image))
    if image is None:
        print(f"Cannot read image: {args.image}", file=sys.stderr)
        return 1

    print("Loading models...")
    detector, encoder = load_models(args.detector, args.encoder, use_gpu=not args.cpu)
    embedding, face = face_embedding(image, detector, encoder, flip=not args.no_flip)
    if embedding is None:
        print(f"No face found in {args.image}", file=sys.stderr)
        return 2

    x1, y1, x2, y2 = face.bbox.astype(int)
    print(f"Face: box ({x1}, {y1}, {x2}, {y2}), detection score {face.score:.3f}")
    print(f"Embedding: {embedding.shape[0]} values, L2 norm {np.linalg.norm(embedding):.3f}")
    print("First 8 values:", np.array2string(embedding[:8], precision=4))

    if args.output:
        np.save(args.output, embedding)
        print(f"Saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

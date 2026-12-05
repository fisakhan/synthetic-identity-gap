"""SCRFD face detection (InsightFace ``buffalo_l``), primary-face selection and alignment."""

from dataclasses import dataclass

import numpy as np
from insightface.app import FaceAnalysis
from insightface.app.common import Face
from insightface.utils import face_align

from .paths import PROJECT_ROOT

ALIGNED_FACE_SIZE = 112


def onnx_providers(gpu_id: int) -> list[str]:
    """ONNX Runtime execution providers for a GPU id (negative id = CPU only)."""
    if gpu_id < 0:
        return ["CPUExecutionProvider"]
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


@dataclass(frozen=True)
class DetectorConfig:
    """Detector settings; part of every result name because they change which faces are used.

    Attributes:
        det_size: Square input resolution of the SCRFD detector.
        det_thresh: Minimum detector confidence for a detection to be returned at all.
        min_face_score: Minimum confidence for a detection to be preferred as the primary face.
    """

    det_size: int = 320
    det_thresh: float = 0.2
    min_face_score: float = 0.5

    @property
    def tag(self) -> str:
        return f"scrfd{self.det_size}-dt{self.det_thresh:.2f}-q{self.min_face_score:.2f}"


class FaceDetector:
    """SCRFD detector loaded from ``models/buffalo_l`` (recognition sub-models are not loaded)."""

    def __init__(self, config: DetectorConfig, gpu_id: int = 0):
        self.config = config
        self._app = FaceAnalysis(
            name="buffalo_l",
            root=str(PROJECT_ROOT),
            allowed_modules=["detection"],
            providers=onnx_providers(gpu_id),
        )
        self._app.prepare(ctx_id=gpu_id, det_size=(config.det_size, config.det_size), det_thresh=config.det_thresh)

    def detect(self, image: np.ndarray) -> list[Face]:
        """Detect all faces (bounding box, 5 landmarks, confidence) in a BGR image."""
        return self._app.get(image)

    def detect_primary(self, image: np.ndarray) -> Face | None:
        """Detect the single face to evaluate in a BGR image, or ``None`` if there is none."""
        faces = self.detect(image)
        if not faces:
            return None
        height, width = image.shape[:2]
        return select_primary_face(faces, width, height, self.config.min_face_score)


def select_primary_face(faces: list[Face], width: int, height: int, min_face_score: float) -> Face:
    """Pick the face to evaluate when an image contains several detections.

    Preferred are confident detections whose box lies fully inside the image; among those the
    largest wins. If there is none (e.g. the face touches the border), the most confident
    detection is used instead.
    """
    in_bounds = [
        face
        for face in faces
        if face.bbox[0] >= 0 and face.bbox[1] >= 0 and face.bbox[2] <= width and face.bbox[3] <= height
        and face.det_score >= min_face_score
    ]
    if in_bounds:
        return max(in_bounds, key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))
    return max(faces, key=lambda face: face.det_score)


def align_face(image: np.ndarray, face: Face, size: int = ALIGNED_FACE_SIZE) -> np.ndarray:
    """Similarity-transform the face onto the ArcFace 5-landmark template (BGR, ``size`` x ``size``)."""
    return face_align.norm_crop(image, landmark=face.kps, image_size=size)

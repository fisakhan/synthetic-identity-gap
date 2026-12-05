"""Face recognition models behind a common interface.

Every recognizer maps (BGR image, detected face) to an L2-normalised embedding, so the same
detection and alignment feed all models and only the recognition backbone differs.

All recognizers use flip test-time augmentation, as in the official evaluation code of ArcFace /
InsightFace, CurricularFace and UniFace: the embeddings of the aligned face and of its horizontal
mirror image are summed before L2 normalisation.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
from insightface.app.common import Face

from .detection import align_face, onnx_providers
from .paths import MODELS_DIR


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


class FaceRecognizer(ABC):
    """Base class of all recognizers.

    Class attributes:
        key: Short name used on the command line.
        display_name: Human-readable name used in plot titles and logs.
        default_model_id: Identifier of the default weights, used in result names.
        default_weights: Path of the default weights file.
    """

    # Appended to every model id so that result names show the test-time augmentation.
    TEST_TIME_AUGMENTATION = "flip"

    key: ClassVar[str]
    display_name: ClassVar[str]
    default_model_id: ClassVar[str]
    default_weights: ClassVar[Path]

    def __init__(self, weights: Path | None = None, gpu_id: int = 0):
        self.weights = Path(weights).resolve() if weights else self.default_weights
        if not self.weights.is_file():
            raise FileNotFoundError(f"{self.display_name} weights not found: {self.weights}")
        self.gpu_id = gpu_id

    @property
    def model_id(self) -> str:
        """Identifier for result names; custom weights are named after their file."""
        if self.weights == self.default_weights.resolve():
            base_id = self.default_model_id
        else:
            base_id = f"{self.key}-{self.weights.stem}"
        return f"{base_id}-{self.TEST_TIME_AUGMENTATION}"

    def embed(self, image: np.ndarray, face: Face) -> np.ndarray:
        """Return the L2-normalised float32 embedding of ``face`` in the BGR ``image``."""
        return l2_normalize(self._raw_embedding(image, face).astype(np.float32).ravel())

    @abstractmethod
    def _raw_embedding(self, image: np.ndarray, face: Face) -> np.ndarray:
        """Return the unnormalised, flip-augmented embedding of ``face``."""


class _InsightFaceOnnxRecognizer(FaceRecognizer):
    """ArcFace-style ONNX model run through InsightFace's model zoo (which handles input normalisation)."""

    def __init__(self, weights: Path | None = None, gpu_id: int = 0):
        super().__init__(weights, gpu_id)
        from insightface.model_zoo import get_model

        self._model = get_model(str(self.weights), providers=onnx_providers(gpu_id))
        self._model.prepare(ctx_id=gpu_id)

    def _raw_embedding(self, image: np.ndarray, face: Face) -> np.ndarray:
        aligned = align_face(image, face, size=self._model.input_size[0])
        # One call per crop: some exported models (e.g. Glint360K) accept only a batch size of 1.
        return self._model.get_feat(aligned).ravel() + self._model.get_feat(cv2.flip(aligned, 1)).ravel()


class InsightFaceRecognizer(_InsightFaceOnnxRecognizer):
    """InsightFace ``antelopev2`` recognition model ``glintr100``: ArcFace ResNet-100 trained on Glint360K.

    The ``buffalo_l`` model (ArcFace ResNet-50 on WebFace600K, ``buffalo_l/w600k_r50.onnx``) can still be
    evaluated with ``--weights``.
    """

    key = "insightface"
    display_name = "InsightFace"
    default_model_id = "insightface-r100-glint360k"
    default_weights = MODELS_DIR / "glintr100" / "glintr100.onnx"


class Glint360kRecognizer(_InsightFaceOnnxRecognizer):
    """Tencent TFace IR-101 (ONNX export); per its file name trained on Glint360K, WebFace and MS1M."""

    key = "glint360k"
    display_name = "TFace Glint360K"
    default_model_id = "tface-ir101-glint360k"
    default_weights = MODELS_DIR / "glint360k" / "IR_101_glint360k_webface_glinms1m_megaface.onnx"


class Arc2FaceArcFaceRecognizer(_InsightFaceOnnxRecognizer):
    """ArcFace IR-100 trained on WebFace42M: the identity encoder that Arc2Face is conditioned on.

    ``arcface.onnx`` from the Arc2Face release, which replaces ``glintr100.onnx`` in Arc2Face's antelopev2 pack.
    """

    key = "arc2face"
    display_name = "Arc2Face ArcFace"
    default_model_id = "arc2face-arcface-r100-webface42m"
    default_weights = MODELS_DIR / "arc2face" / "arcface.onnx"


class CurricularFaceRecognizer(FaceRecognizer):
    """Official pre-trained CurricularFace IR-101 (PyTorch)."""

    key = "curricularface"
    display_name = "CurricularFace"
    default_model_id = "curricularface-ir101"
    default_weights = MODELS_DIR / "curricularface" / "CurricularFace_Backbone.pth"

    def __init__(self, weights: Path | None = None, gpu_id: int = 0):
        super().__init__(weights, gpu_id)
        # Imported here so that the other recognizers do not pay for loading PyTorch.
        import torch
        from CurricularFace.backbone.model_irse import IR_101

        self._torch = torch
        self._device = torch.device(f"cuda:{gpu_id}" if gpu_id >= 0 and torch.cuda.is_available() else "cpu")

        state_dict = torch.load(self.weights, map_location=self._device, weights_only=True)
        state_dict = state_dict.get("state_dict", state_dict)
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}

        self._model = IR_101(input_size=[112, 112])
        self._model.load_state_dict(state_dict)
        self._model.to(self._device).eval()

    def _raw_embedding(self, image: np.ndarray, face: Face) -> np.ndarray:
        face_tensor = _to_normalized_rgb_chw(align_face(image, face))
        batch = np.concatenate([face_tensor, face_tensor[..., ::-1]])  # original and horizontally mirrored
        with self._torch.inference_mode():
            embeddings, _conv_features = self._model(self._torch.from_numpy(batch.copy()).to(self._device))
        original, mirrored = embeddings.cpu().numpy()
        return original + mirrored


class UniFaceRecognizer(FaceRecognizer):
    """Official pre-trained UniFace LResNet50E-IR trained on CASIA-WebFace (ONNX export).

    Flip averaging needs no code here: the exported graph already sums the embeddings of the face
    and its horizontal mirror image.
    """

    key = "uniface"
    display_name = "UniFace"
    default_model_id = "uniface-r50-casiawebface"
    default_weights = MODELS_DIR / "uniface" / "UniFace_LResNet50EIR_casiawebface.onnx"

    def __init__(self, weights: Path | None = None, gpu_id: int = 0):
        super().__init__(weights, gpu_id)
        import onnxruntime as ort

        self._session = ort.InferenceSession(str(self.weights), providers=onnx_providers(gpu_id))
        self._input_name = self._session.get_inputs()[0].name

    def _raw_embedding(self, image: np.ndarray, face: Face) -> np.ndarray:
        return self._session.run(None, {self._input_name: _to_normalized_rgb_chw(align_face(image, face))})[0]


def _to_normalized_rgb_chw(aligned_bgr: np.ndarray) -> np.ndarray:
    """Aligned BGR uint8 crop -> (1, 3, H, W) float32 RGB tensor scaled to [-1, 1] (as in training)."""
    rgb = aligned_bgr[:, :, ::-1].astype(np.float32)
    normalized = (rgb / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[np.newaxis])


RECOGNIZERS: dict[str, type[FaceRecognizer]] = {
    cls.key: cls
    for cls in (InsightFaceRecognizer, CurricularFaceRecognizer, UniFaceRecognizer, Glint360kRecognizer,
                Arc2FaceArcFaceRecognizer)
}


def create_recognizer(key: str, weights: Path | None = None, gpu_id: int = 0) -> FaceRecognizer:
    """Instantiate a recognizer by its key (see ``RECOGNIZERS``)."""
    try:
        recognizer_cls = RECOGNIZERS[key]
    except KeyError:
        raise ValueError(f"Unknown recognizer '{key}'. Choose from: {', '.join(RECOGNIZERS)}") from None
    return recognizer_cls(weights=weights, gpu_id=gpu_id)

"""All-pairs verification scores and metrics."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve

DEFAULT_FAR_TARGETS = (1e-1, 1e-2, 1e-3, 1e-4)
# Points kept of the precision-recall curve for plotting; the full curve has about one point per pair.
MAX_PR_CURVE_POINTS = 100_000


@dataclass(frozen=True)
class PairScores:
    """Cosine similarity of every unordered image pair (upper triangle of the similarity matrix).

    Attributes:
        scores: Similarity of each pair.
        genuine: True where both images share an identity.
        first: Index of the first image of each pair.
        second: Index of the second image of each pair.
    """

    scores: np.ndarray
    genuine: np.ndarray
    first: np.ndarray
    second: np.ndarray

    @property
    def genuine_scores(self) -> np.ndarray:
        return self.scores[self.genuine]

    @property
    def impostor_scores(self) -> np.ndarray:
        return self.scores[~self.genuine]


@dataclass(frozen=True)
class TarAtFar:
    far_target: float
    tar: float
    threshold: float
    achieved_far: float


@dataclass(frozen=True)
class VerificationMetrics:
    num_pairs: int
    num_genuine: int
    num_impostor: int
    roc_auc: float
    average_precision: float
    eer: float
    eer_threshold: float
    tar_at_far: tuple[TarAtFar, ...]


@dataclass(frozen=True)
class Curves:
    """Curves for plotting: ROC (FAR/TAR) and precision-recall."""

    far: np.ndarray
    tar: np.ndarray
    precision: np.ndarray
    recall: np.ndarray

    @property
    def frr(self) -> np.ndarray:
        return 1.0 - self.tar


def compute_pair_scores(embeddings: np.ndarray, identities: list[str]) -> PairScores:
    """Score all N*(N-1)/2 pairs of L2-normalised embeddings by cosine similarity."""
    if len(embeddings) < 2:
        raise ValueError("At least two embedded images are needed to form pairs")
    # int32 halves the memory of the index arrays, which dominate for large datasets (91M pairs for 13,500 images).
    first, second = (index.astype(np.int32) for index in np.triu_indices(len(embeddings), k=1))
    scores = (embeddings @ embeddings.T)[first, second]
    identity_array = np.asarray(identities)
    return PairScores(scores=scores, genuine=identity_array[first] == identity_array[second], first=first, second=second)


def threshold_at_far(pairs: PairScores, far_target: float) -> TarAtFar:
    """Lowest threshold that accepts at most ``far_target`` of the impostor pairs, and the TAR it gives.

    Taken from the sorted impostor scores rather than from ``roc_curve``, which drops ROC points
    and would report a too-high threshold when TAR stays constant (e.g. at 100%) around the target.
    """
    impostor = np.sort(pairs.impostor_scores)[::-1]
    allowed = int(np.floor(far_target * impostor.size))  # impostor pairs that may be accepted
    if allowed >= impostor.size:
        threshold = -np.inf
    else:
        # Just above the first impostor score that must be rejected; ties with it are rejected too.
        threshold = float(np.nextafter(impostor[allowed], np.inf))
    return TarAtFar(far_target=far_target, tar=float(np.mean(pairs.genuine_scores >= threshold)),
                    threshold=threshold, achieved_far=float(np.mean(pairs.impostor_scores >= threshold)))


def compute_metrics(
    pairs: PairScores, far_targets: tuple[float, ...] = DEFAULT_FAR_TARGETS
) -> tuple[VerificationMetrics, Curves]:
    """Compute ROC-AUC, average precision, EER and TAR at the given FARs.

    The EER is taken at the ROC point where FAR and FRR are closest and reported as their mean.
    TAR@FAR uses the lowest threshold whose FAR does not exceed the target, i.e. the highest TAR
    at that FAR. A pair is accepted when its score is greater than or equal to the threshold.

    Raises:
        ValueError: If there are no genuine or no impostor pairs.
    """
    num_genuine = int(pairs.genuine.sum())
    num_impostor = int(pairs.genuine.size - num_genuine)
    if num_genuine == 0 or num_impostor == 0:
        raise ValueError(f"Need both genuine and impostor pairs (got {num_genuine} genuine, {num_impostor} impostor)")

    far, tar, thresholds = roc_curve(pairs.genuine, pairs.scores)
    frr = 1.0 - tar
    eer_index = int(np.nanargmin(np.abs(far - frr)))

    tar_at_far = [threshold_at_far(pairs, target) for target in far_targets]

    precision, recall, _ = precision_recall_curve(pairs.genuine, pairs.scores)
    # Same formulas as sklearn's roc_auc_score and average_precision_score, without sorting all pairs again.
    roc_auc = auc(far, tar)
    average_precision = -np.sum(np.diff(recall) * precision[:-1])
    if precision.size > MAX_PR_CURVE_POINTS:
        keep = np.unique(np.linspace(0, precision.size - 1, MAX_PR_CURVE_POINTS).astype(np.int64))
        precision, recall = precision[keep], recall[keep]
    metrics = VerificationMetrics(
        num_pairs=int(pairs.scores.size),
        num_genuine=num_genuine,
        num_impostor=num_impostor,
        roc_auc=float(roc_auc),
        average_precision=float(average_precision),
        eer=float((far[eer_index] + frr[eer_index]) / 2.0),
        eer_threshold=float(thresholds[eer_index]),
        tar_at_far=tuple(tar_at_far),
    )
    return metrics, Curves(far=far, tar=tar, precision=precision, recall=recall)

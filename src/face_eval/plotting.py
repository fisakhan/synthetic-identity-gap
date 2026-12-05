"""Figures of a verification evaluation. Every figure is titled with the run it belongs to."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; works without a display

import matplotlib.pyplot as plt
import numpy as np

from .metrics import Curves, VerificationMetrics

LOG_AXIS_FLOOR = 1e-6
GENUINE_COLOR = "green"
IMPOSTOR_COLOR = "red"


def _save(fig: plt.Figure, path: Path, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _score_histogram(ax: plt.Axes, genuine: np.ndarray, impostor: np.ndarray, bins: np.ndarray, log: bool) -> None:
    ax.hist(genuine, bins=bins, alpha=0.6, color=GENUINE_COLOR, label=f"Genuine pairs (N={genuine.size})", log=log)
    ax.hist(impostor, bins=bins, alpha=0.6, color=IMPOSTOR_COLOR, label=f"Impostor pairs (N={impostor.size})", log=log)


def plot_score_distribution(
    genuine: np.ndarray, impostor: np.ndarray, metrics: VerificationMetrics, title: str, path: Path,
    num_bins: int = 50, dpi: int = 300,
) -> None:
    """Genuine vs impostor score histograms on a linear and a logarithmic count axis."""
    bins = np.linspace(-1.0, 1.0, num_bins + 1)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, log in zip(axes, (False, True)):
        _score_histogram(ax, genuine, impostor, bins, log)
        ax.axvline(metrics.eer_threshold, color="black", linestyle="--", label=f"EER threshold ({metrics.eer_threshold:.3f})")
        ax.set_title(f"Score distribution ({'log' if log else 'linear'} scale)")
        ax.set_xlabel("Cosine similarity")
        ax.set_ylabel("Pair count" + (" (log scale)" if log else ""))
        ax.legend(loc="upper right")
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle(title)
    _save(fig, path, dpi)


def plot_roc_pr(curves: Curves, metrics: VerificationMetrics, title: str, path: Path, dpi: int = 300) -> None:
    """ROC curve on linear and log-log axes, and the precision-recall curve."""
    fig, (ax_roc, ax_roc_log, ax_pr) = plt.subplots(1, 3, figsize=(18, 5))
    label = f"ROC (AUC = {metrics.roc_auc:.4f})"

    ax_roc.plot(curves.far, curves.tar, color="blue", lw=2, label=label)
    ax_roc.plot([0, 1], [0, 1], color="gray", linestyle="--")
    ax_roc.set_title("ROC (linear scale)")
    ax_roc.set_xlabel("False Accept Rate (FAR)")
    ax_roc.set_ylabel("True Accept Rate (TAR)")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(True, alpha=0.3)

    ax_roc_log.loglog(np.clip(curves.far, LOG_AXIS_FLOOR, 1.0), np.clip(curves.tar, LOG_AXIS_FLOOR, 1.0),
                      color="darkorange", lw=2, label=label)
    ax_roc_log.set_title("ROC (log-log scale)")
    ax_roc_log.set_xlabel("False Accept Rate (FAR) [log]")
    ax_roc_log.set_ylabel("True Accept Rate (TAR) [log]")
    ax_roc_log.set_xlim(1e-4, 1.0)
    ax_roc_log.set_ylim(1e-2, 1.0)
    ax_roc_log.legend(loc="lower right")
    ax_roc_log.grid(True, which="both", ls="--", alpha=0.3)

    ax_pr.plot(curves.recall, curves.precision, color="purple", lw=2, label=f"PR (AP = {metrics.average_precision:.4f})")
    ax_pr.set_title("Precision-recall")
    ax_pr.set_xlabel("Recall (TAR)")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left")
    ax_pr.grid(True, alpha=0.3)

    fig.suptitle(title)
    _save(fig, path, dpi)


def plot_det(curves: Curves, metrics: VerificationMetrics, title: str, path: Path, dpi: int = 300) -> None:
    """FRR (FNMR) against FAR (FMR) on linear and log-log axes, with the EER point."""
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(16, 5))
    eer_label = f"EER = {metrics.eer * 100:.2f}%"

    ax_lin.plot(curves.far, curves.frr, color="crimson", lw=2, label="FNMR vs FMR")
    ax_lin.plot([0, 1], [0, 1], color="gray", linestyle="--", label="FMR = FNMR")
    ax_lin.plot(metrics.eer, metrics.eer, marker="o", color="black", label=eer_label)
    ax_lin.set_xlim(0.0, 1.0)
    ax_lin.set_ylim(0.0, 1.0)
    ax_lin.set_title("DET (linear scale)")

    ax_log.loglog(np.clip(curves.far, LOG_AXIS_FLOOR, 1.0), np.clip(curves.frr, LOG_AXIS_FLOOR, 1.0),
                  color="darkblue", lw=2, label="FNMR vs FMR")
    ax_log.plot([LOG_AXIS_FLOOR, 1.0], [LOG_AXIS_FLOOR, 1.0], color="gray", linestyle="--", label="FMR = FNMR")
    ax_log.plot(metrics.eer, metrics.eer, marker="o", color="black", label=eer_label)
    ax_log.set_xlim(1e-4, 1.0)
    ax_log.set_ylim(1e-4, 1.0)
    ax_log.set_title("DET (log-log scale)")

    for ax, scale in ((ax_lin, ""), (ax_log, " [log]")):
        ax.set_xlabel(f"False Match Rate (FMR / FAR){scale}")
        ax.set_ylabel(f"False Non-Match Rate (FNMR / FRR){scale}")
        ax.legend(loc="upper right")
        ax.grid(True, which="both", ls="--", alpha=0.3)

    fig.suptitle(title)
    _save(fig, path, dpi)


def plot_score_distribution_comparison(
    distributions: Sequence[tuple[str, np.ndarray, np.ndarray]], title: str, path: Path,
    num_bins: int = 100, dpi: int = 300,
) -> None:
    """One log-scale genuine/impostor histogram per model, stacked with a shared score axis.

    Args:
        distributions: (model name, genuine scores, impostor scores) per model.
    """
    bins = np.linspace(-1.0, 1.0, num_bins + 1)
    fig, axes = plt.subplots(len(distributions), 1, figsize=(10, 4 * len(distributions)), sharex=True, squeeze=False)
    for ax, (name, genuine, impostor) in zip(axes[:, 0], distributions):
        _score_histogram(ax, genuine, impostor, bins, log=True)
        ax.set_title(name)
        ax.set_ylabel("Pair count (log scale)")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Cosine similarity")
    axes[-1, 0].set_xlim(-1.0, 1.0)
    fig.suptitle(title, fontweight="bold")
    _save(fig, path, dpi)

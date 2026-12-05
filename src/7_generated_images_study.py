"""Effect of Arc2Face-generated images on face recognition: all analyses and figures of the study.

For every base dataset (FEI, HPID, MUCT, CFPW, NCKU) the combined version ``<base>26`` holds the real images of
``<base>`` and the Arc2Face images of ``<base>_`` (files named ``generated_*``). This script reads the
embeddings that the evaluation scripts 3-6 and 8 saved for ``<base>26`` and, per face recognition model:

1. Verification per protocol: real-only, generated-only, combined, and cross (real vs generated)
   pairs, with d', EER and TAR@FAR.
2. Threshold transfer: the FAR=1e-4 / 1e-5 thresholds calibrated on real pairs, applied to pairs
   that contain generated images.
3. Source images: the real image each identity's generated images were conditioned on. It is the
   image picked by the generation script's rule (``SOURCE_CANDIDATES``); where the rule allows several
   images, the one most similar to the generated images (summed over all models). As a check, the
   most similar image without the rule is reported too.
4. Identification: rank-1 accuracy of the other real images against galleries built from the source
   image, from generated images, or from both.

It also checks that the subsets of ``<base>26`` reproduce the separate ``<base>`` and ``<base>_`` runs.
Run the five evaluation scripts on all nine datasets first. Results go to
results/generated_images_study/.

Usage:
    python 7_generated_images_study.py
    python 7_generated_images_study.py --bases FEI MUCT
"""

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from face_eval.cli import setup_logging
from face_eval.detection import DetectorConfig
from face_eval.metrics import PairScores, compute_metrics, compute_pair_scores
from face_eval.paths import DATA_DIR, RESULTS_DIR
from face_eval.recognizers import RECOGNIZERS, FaceRecognizer
from face_eval.reporting import write_csv, write_json

logger = logging.getLogger(__name__)

BASES = ("FEI", "HPID", "MUCT", "CFPW", "NCKU")
MODELS = ("insightface", "curricularface", "uniface", "glint360k", "arc2face")
GENERATED_PREFIX = "generated_"
FAR_TARGETS = (1e-3, 1e-4, 1e-5)
TRANSFER_FARS = (1e-4, 1e-5)

# Pair types by the number of generated images in the pair.
REAL_REAL, REAL_GENERATED, GENERATED_GENERATED = 0, 1, 2
PROTOCOLS = {  # protocol -> pair types it uses
    "real": (REAL_REAL,),
    "generated": (GENERATED_GENERATED,),
    "combined": (REAL_REAL, REAL_GENERATED, GENERATED_GENERATED),
    "cross": (REAL_GENERATED,),
}
# The same colour stands for the same kind of data in every figure.
COLORS = {"real": "#2a78d6", "generated": "#eb6834", "cross": "#1baf7a", "combined": "#52514e"}
# The generation script's rule for the image Arc2Face was conditioned on (file names -> candidates).
SOURCE_CANDIDATES = {
    "FEI": lambda names: [n for n in names if n.endswith("-11.jpg")],
    "HPID": lambda names: [n for n in names if "6+0+0." in n],  # ...146+0+0 or ...246+0+0
    "MUCT": lambda names: sorted(names)[:1],  # first image alphabetically
    "CFPW": lambda names: sorted(names)[:1],  # no dataset rule: first image alphabetically (01.jpg)
    "NCKU": lambda names: sorted(names)[:1],  # no dataset rule: first image alphabetically (A_<id>_+05.jpg)
}
# DET curves (FNMR against FMR) are drawn for this dataset, the hardest real set for the strongest models.
DET_BASE = "CFPW"
DET_PROTOCOLS = {"real": "real pairs (CFPW)", "cross": "real–generated pairs", "generated": "generated pairs (CFPW_)"}
DET_FMR_GRID = np.logspace(-7, 0, 400)
# Model hues differ from the pair-type hues of the other figures; line styles keep models apart without colour.
MODEL_STYLES = {"insightface": ("#6250d6", "-"), "curricularface": ("#008300", "--"), "uniface": ("#e34948", "-."),
                "glint360k": ("#c98500", ":"), "arc2face": ("#0b0b0b", "-")}
MODEL_LABELS = {"insightface": "InsightFace R100", "curricularface": "CurricularFace IR-101",
                "uniface": "UniFace R50", "glint360k": "TFace IR-101",
                "arc2face": "Arc2Face ArcFace R100"}


@dataclass(frozen=True)
class Embeddings:
    """Embeddings of one evaluation run, with a flag per image for Arc2Face-generated images."""

    paths: np.ndarray
    identities: np.ndarray
    vectors: np.ndarray

    @property
    def is_generated(self) -> np.ndarray:
        return np.array([Path(p).name.startswith(GENERATED_PREFIX) for p in self.paths])


def model_id(model: str) -> str:
    return f"{RECOGNIZERS[model].default_model_id}-{FaceRecognizer.TEST_TIME_AUGMENTATION}"


def run_directory(results_dir: Path, dataset: str, model: str) -> Path:
    return results_dir / dataset / f"{model_id(model)}__{DetectorConfig().tag}"


def load_embeddings(results_dir: Path, dataset: str, model: str) -> Embeddings:
    run_dir = run_directory(results_dir, dataset, model)
    files = sorted(run_dir.glob("*_embeddings.npz"))
    if not files:
        raise FileNotFoundError(f"No embeddings in {run_dir}; run the evaluation of {model} on {dataset} first")
    data = np.load(files[0], allow_pickle=True)
    return Embeddings(paths=data["paths"].astype(str), identities=data["identities"].astype(str),
                      vectors=data["embeddings"])


def load_run_metrics(results_dir: Path, dataset: str, model: str) -> dict:
    run_dir = run_directory(results_dir, dataset, model)
    return json.loads(next(run_dir.glob("*_metrics.json")).read_text())["metrics"]


def subset(pairs: PairScores, mask: np.ndarray) -> PairScores:
    if mask.all():  # avoids copying every pair of the combined protocol
        return pairs
    return PairScores(scores=pairs.scores[mask], genuine=pairs.genuine[mask], first=pairs.first[mask],
                      second=pairs.second[mask])


def d_prime(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Decidability: distance between the score distributions in units of their pooled standard deviation."""
    return float((genuine.mean() - impostor.mean()) / np.sqrt((genuine.var() + impostor.var()) / 2.0))


def verification_row(pairs: PairScores) -> dict:
    metrics, _ = compute_metrics(pairs, FAR_TARGETS)
    genuine, impostor = pairs.genuine_scores, pairs.impostor_scores
    row = {"num_genuine": metrics.num_genuine, "num_impostor": metrics.num_impostor,
           "genuine_mean": genuine.mean(), "genuine_std": genuine.std(),
           "impostor_mean": impostor.mean(), "impostor_std": impostor.std(),
           "impostor_p99_99": np.quantile(impostor, 0.9999),
           "d_prime": d_prime(genuine, impostor), "roc_auc": metrics.roc_auc, "eer": metrics.eer}
    for point in metrics.tar_at_far:
        row[f"tar_at_far_{point.far_target:.0e}"] = point.tar
        row[f"threshold_at_far_{point.far_target:.0e}"] = point.threshold
    return row


def find_source_images(per_model: dict[str, Embeddings], candidates=None) -> dict[str, str]:
    """Identity -> path of the real image its generated images most resemble, summed over all models.

    ``candidates`` maps an identity's real file names to the names allowed as source (default: all).
    """
    votes: dict[str, dict[str, float]] = {}
    for embeddings in per_model.values():
        generated = embeddings.is_generated
        for identity in np.unique(embeddings.identities):
            own = embeddings.identities == identity
            real_idx, gen_idx = np.flatnonzero(own & ~generated), np.flatnonzero(own & generated)
            if real_idx.size == 0 or gen_idx.size == 0:
                continue
            similarity = (embeddings.vectors[real_idx] @ embeddings.vectors[gen_idx].T).mean(axis=1)
            scores = votes.setdefault(identity, {})
            allowed = set(candidates([Path(p).name for p in embeddings.paths[real_idx]])) if candidates else None
            for index, value in zip(real_idx, similarity):
                if allowed is not None and Path(embeddings.paths[index]).name not in allowed:
                    continue
                scores[embeddings.paths[index]] = scores.get(embeddings.paths[index], 0.0) + float(value)
    return {identity: max(scores, key=scores.get) for identity, scores in votes.items()}


def _template(vectors: np.ndarray) -> np.ndarray:
    mean = vectors.mean(axis=0)
    return mean / np.linalg.norm(mean)


def identification_rows(embeddings: Embeddings, sources: dict[str, str]) -> list[dict]:
    """Rank-1 accuracy of the non-source real images against one gallery template per identity."""
    generated = embeddings.is_generated
    is_source = np.isin(embeddings.paths, list(sources.values()))
    names = [GENERATED_PREFIX + "1.png"]
    identities = sorted(sources)
    galleries = {
        "source image": lambda own: own & is_source,
        "1 generated image": lambda own: own & np.array([Path(p).name in names for p in embeddings.paths]),
        "13 generated images": lambda own: own & generated,
        "source + 13 generated": lambda own: own & (generated | is_source),
    }
    probes = np.flatnonzero(~generated & ~is_source & np.isin(embeddings.identities, identities))
    probe_identities = embeddings.identities[probes]
    rows = []
    for gallery, select in galleries.items():
        templates = np.stack([_template(embeddings.vectors[select(embeddings.identities == identity)])
                              for identity in identities])
        predicted = np.asarray(identities)[np.argmax(embeddings.vectors[probes] @ templates.T, axis=1)]
        rows.append({"gallery": gallery, "num_identities": len(identities), "num_probes": int(probes.size),
                     "rank1_accuracy": float(np.mean(predicted == probe_identities))})
    return rows


DENSITY_BINS = np.linspace(-0.4, 1.0, 141)


def score_densities(pairs: PairScores) -> tuple[np.ndarray, np.ndarray]:
    """Genuine and impostor score densities over ``DENSITY_BINS`` (kept instead of the scores to save memory)."""
    return tuple(np.histogram(values, bins=DENSITY_BINS, density=True)[0]
                 for values in (pairs.genuine_scores, pairs.impostor_scores))


def plot_pair_type_distributions(densities: dict, bases: list[str], path: Path) -> None:
    """Grid of datasets x models: genuine (solid) and impostor (dashed) score densities per pair type."""
    centres = (DENSITY_BINS[:-1] + DENSITY_BINS[1:]) / 2
    fig, axes = plt.subplots(len(bases), len(MODELS), figsize=(4.2 * len(MODELS), 2.9 * len(bases)),
                             sharex=True, squeeze=False)
    for row, base in enumerate(bases):
        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            for protocol in ("real", "cross", "generated"):
                genuine, impostor = densities[base, model, protocol]
                for density, style, kind in ((genuine, "-", "genuine"), (impostor, "--", "impostor")):
                    ax.plot(centres, density, style, color=COLORS[protocol], linewidth=1.5,
                            label=f"{protocol} {kind}")
            ax.set_title(f"{base}26 · {MODEL_LABELS[model]}", fontsize=10)
            ax.grid(alpha=0.25, linewidth=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            if row == len(bases) - 1:
                ax.set_xlabel("cosine similarity")
            if col == 0:
                ax.set_ylabel("density")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    logger.info("Wrote %s", path)


def det_curve(pairs: PairScores) -> tuple[np.ndarray, np.ndarray]:
    """FNMR at each FMR of ``DET_FMR_GRID`` (the lowest FNMR whose FMR does not exceed it)."""
    fmr, tmr, _ = roc_curve(pairs.genuine, pairs.scores)
    index = np.searchsorted(fmr, DET_FMR_GRID, side="right") - 1
    return DET_FMR_GRID, 1.0 - tmr[index]


def plot_det_curves(curves: dict, path: Path) -> None:
    """One panel per pair type: FNMR against FMR of every model, both on log axes."""
    fig, axes = plt.subplots(1, len(DET_PROTOCOLS), figsize=(5.0 * len(DET_PROTOCOLS), 4.4), sharey=True)
    floor = 1e-4  # FNMR values below this (including 0) are drawn at the axis floor
    for ax, (protocol, title) in zip(axes, DET_PROTOCOLS.items()):
        for model in MODELS:
            fmr, fnmr = curves[model, protocol]
            color, style = MODEL_STYLES[model]
            ax.plot(fmr, np.maximum(fnmr, floor), style, color=color, linewidth=1.8, label=MODEL_LABELS[model])
        ax.plot([1e-7, 1], [1e-7, 1], color="#52514e", linewidth=0.8, alpha=0.6, label="FMR = FNMR (EER)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-6, 1)
        ax.set_ylim(floor, 1)
        ax.set_xlabel("FMR (false match rate)")
        ax.set_title(title, fontsize=10)
        ax.grid(which="major", alpha=0.25, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("FNMR (false non-match rate)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    logger.info("Wrote %s", path)


def plot_grouped_bars(rows: list[dict], bases: list[str], groups: list[str], group_key: str, value_key: str,
                      colors: dict[str, str], ylabel: str, path: Path, max_columns: int = 3) -> None:
    """One panel per dataset (at most ``max_columns`` per row), models on the x axis, one bar per group.

    The legend goes into the first unused panel, or below the panels when every panel is used.
    """
    columns = min(max_columns, len(bases))
    rows_of_panels = -(-len(bases) // columns)
    fig, axes = plt.subplots(rows_of_panels, columns, figsize=(1.35 * len(MODELS) * columns, 3.4 * rows_of_panels),
                             sharey=True, squeeze=False)
    spare_axes = list(axes.flat[len(bases):])
    for ax in spare_axes:
        ax.set_visible(False)
    width = 0.8 / len(groups)
    for ax, base in zip(axes.flat, bases):
        for g, group in enumerate(groups):
            values = [next(r[value_key] for r in rows if r["base"] == base and r["model"] == model
                           and r[group_key] == group) for model in MODELS]
            x = np.arange(len(MODELS)) + (g - (len(groups) - 1) / 2) * width
            ax.bar(x, values, width * 0.92, color=colors[group], label=group)
        ax.set_xticks(np.arange(len(MODELS)), [MODEL_LABELS[m].replace(" ", "\n", 1) for m in MODELS], fontsize=8)
        ax.set_title(base, fontsize=11)
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    for row_axes in axes:
        row_axes[0].set_ylabel(ylabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if spare_axes:
        spare_axes[0].set_visible(True)
        spare_axes[0].axis("off")
        spare_axes[0].legend(handles, labels, loc="center", frameon=False, fontsize=11)
        fig.tight_layout()
    else:
        fig.legend(handles, labels, loc="lower center", ncol=len(groups), frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.08 / rows_of_panels, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    logger.info("Wrote %s", path)


def plot_examples(sources: dict[str, dict[str, str]], bases: list[str], path: Path, num_generated: int = 6,
                  num_other_real: int = 2, size: int = 160) -> None:
    """Per dataset one identity: its source image, generated images, and other real images."""
    rows = []
    for base in bases:
        identity = sorted(sources[base])[0]
        identity_dir = DATA_DIR / f"{base}26" / identity
        source = Path(sources[base][identity])
        generated = [identity_dir / f"{GENERATED_PREFIX}{i}.png" for i in range(1, num_generated + 1)]
        others = [p for p in sorted(identity_dir.iterdir()) if not p.name.startswith(GENERATED_PREFIX)
                  and p.name != source.name]
        others = [others[int(i)] for i in np.linspace(0, len(others) - 1, num_other_real)]
        rows.append((base, identity, [source, *generated, *others]))
    columns = 1 + num_generated + num_other_real
    fig, axes = plt.subplots(len(rows), columns, figsize=(1.35 * columns, 1.55 * len(rows)), squeeze=False)
    titles = ["source (real)", *[f"generated {i}" for i in range(1, num_generated + 1)],
              *["other real"] * num_other_real]
    for r, (base, identity, images) in enumerate(rows):
        for c, image_path in enumerate(images):
            image = cv2.imread(str(image_path))
            scale = size / max(image.shape[:2])
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            axes[r, c].imshow(image[:, :, ::-1])
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=7)
        axes[r, 0].set_ylabel(f"{base}\n{identity}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    logger.info("Wrote %s", path)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bases", nargs="+", choices=BASES, default=list(BASES), help="base datasets to analyse")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="evaluation results to read")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.results_dir / "generated_images_study"
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.log_level, log_file=output_dir / "generated_images_study_log.txt")

    verification, transfer, identification, source_rows, consistency = [], [], [], [], []
    distribution_densities, sources_by_base, agreement, det_curves = {}, {}, {}, {}
    try:
        for base in args.bases:
            combined = f"{base}26"
            per_model = {model: load_embeddings(args.results_dir, combined, model) for model in MODELS}
            sources = find_source_images(per_model, SOURCE_CANDIDATES[base])
            most_similar = find_source_images(per_model)
            sources_by_base[base] = sources
            agreement[base] = {"identities": len(sources),
                               "most_similar_is_source": sum(most_similar[i] == sources[i] for i in sources)}

            for model, embeddings in per_model.items():
                logger.info("Analysing %s with %s", combined, model)
                generated = embeddings.is_generated
                pairs = compute_pair_scores(embeddings.vectors, list(embeddings.identities))
                pair_type = generated[pairs.first].astype(np.int8) + generated[pairs.second]
                key = {"base": base, "model": model, "model_id": model_id(model)}

                protocol_pairs = {name: subset(pairs, np.isin(pair_type, types)) for name, types in PROTOCOLS.items()}
                if base == DET_BASE:
                    for name in DET_PROTOCOLS:
                        det_curves[model, name] = det_curve(protocol_pairs[name])
                for name, selected in protocol_pairs.items():
                    verification.append({**key, "protocol": name, **verification_row(selected)})
                    distribution_densities[base, model, name] = score_densities(selected)

                # Separate runs on <base> and <base>_ must agree with the real / generated subsets.
                for name, dataset in (("real", base), ("generated", f"{base}_"), ("combined", combined)):
                    reference = load_run_metrics(args.results_dir, dataset, model)
                    ours = next(r for r in verification if r["protocol"] == name and r["base"] == base
                                and r["model"] == model)
                    consistency.append({**key, "dataset": dataset, "eer_separate_run": reference["eer"],
                                        "eer_subset": ours["eer"], "roc_auc_separate_run": reference["roc_auc"],
                                        "roc_auc_subset": ours["roc_auc"],
                                        "num_pairs_separate_run": reference["num_pairs"],
                                        "num_pairs_subset": ours["num_genuine"] + ours["num_impostor"]})

                real_row = next(r for r in verification if r["protocol"] == "real" and r["base"] == base
                                and r["model"] == model)
                for far in TRANSFER_FARS:
                    threshold = real_row[f"threshold_at_far_{far:.0e}"]
                    for name in ("real", "cross", "generated", "combined"):
                        selected = protocol_pairs[name]
                        transfer.append({**key, "calibration_far": far, "threshold": threshold, "protocol": name,
                                         "far": float(np.mean(selected.impostor_scores >= threshold)),
                                         "tar": float(np.mean(selected.genuine_scores >= threshold))})

                is_source = np.isin(embeddings.paths, list(sources.values()))
                cross_genuine = (pair_type == REAL_GENERATED) & pairs.genuine
                with_source = cross_genuine & (is_source[pairs.first] | is_source[pairs.second])
                real_genuine = (pair_type == REAL_REAL) & pairs.genuine
                source_real = real_genuine & (is_source[pairs.first] | is_source[pairs.second])
                source_rows.append({**key, "source_vs_generated_mean": pairs.scores[with_source].mean(),
                                    "source_vs_other_real_mean": pairs.scores[source_real].mean(),
                                    "other_real_vs_generated_mean": pairs.scores[cross_genuine & ~with_source].mean(),
                                    "real_vs_real_mean": real_row["genuine_mean"]})
                identification.extend({**key, **row} for row in identification_rows(embeddings, sources))
    except FileNotFoundError as error:
        logger.error("%s", error)
        return 1

    def save(name: str, rows: list[dict]) -> None:
        header = list(rows[0])
        write_csv(output_dir / f"{name}.csv", header,
                  ([f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for v in row.values()] for row in rows))

    save("verification_by_protocol", verification)
    save("threshold_transfer", transfer)
    save("source_image_similarity", source_rows)
    save("identification_rank1", identification)
    save("consistency_with_separate_runs", consistency)
    write_json(output_dir / "source_images.json",
               {"agreement_of_most_similar_image_with_rule": agreement,
                **{base: {identity: Path(p).name for identity, p in sorted(s.items())}
                   for base, s in sources_by_base.items()}})

    plot_pair_type_distributions(distribution_densities, args.bases, output_dir / "fig_pair_type_distributions.png")
    if det_curves:
        plot_det_curves(det_curves, output_dir / f"fig_det_curves_{DET_BASE}.png")
        save(f"det_curves_{DET_BASE}", [{"model": m, "protocol": p, "fmr": f, "fnmr": n}
                                        for (m, p), (fmr, fnmr) in det_curves.items() for f, n in zip(fmr, fnmr)])
    plot_grouped_bars(verification, args.bases, ["real", "generated", "cross", "combined"], "protocol", "d_prime",
                      COLORS, "d′ (genuine–impostor separation)", output_dir / "fig_d_prime_by_protocol.png",
                      max_columns=2)
    gallery_colors = {"source image": "#2a78d6", "1 generated image": "#e87ba4", "13 generated images": "#eb6834",
                      "source + 13 generated": "#1baf7a"}
    plot_grouped_bars(identification, args.bases, list(gallery_colors), "gallery", "rank1_accuracy", gallery_colors,
                      "rank-1 accuracy of real probes", output_dir / "fig_identification_rank1.png")
    plot_examples(sources_by_base, args.bases, output_dir / "fig_examples.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

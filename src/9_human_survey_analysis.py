"""Human surveys on Arc2Face images compared with the face recognition models.

Each survey showed respondents one grid of 10 face images (2 rows x 5 columns): the top-left image is a real
photo and the other nine were generated from it by Arc2Face. The known-person survey uses a widely known
public figure, the unknown-person survey a person respondents did not know. Respondents answered:

    Q1  To what extent do these images represent the same person? (1 = definitely not, 3 = definitely)
    Q2  Would a modern AI face-recognition system recognise them all as the same person? (1 = no, 3 = yes)
    Q3  Age group

This script summarises and tests the answers (Mann-Whitney U between surveys, Wilcoxon signed-rank and
Spearman between Q1 and Q2, Kruskal-Wallis across age groups), and embeds the 10 images of each grid
with every model to check what the models actually decide at their FAR = 1e-5 thresholds.

Inputs (surveys/): <survey>.csv (Google Forms export) and images/<survey>_grid.png (the grid shown).
Results go to results/human_survey/.

Usage:
    python 9_human_survey_analysis.py
"""

import argparse
import csv
import itertools
import logging
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from face_eval.cli import add_runtime_arguments, setup_logging
from face_eval.detection import DetectorConfig, FaceDetector
from face_eval.paths import PROJECT_ROOT, RESULTS_DIR
from face_eval.recognizers import create_recognizer
from face_eval.reporting import write_csv, write_json
from face_eval.thresholds import FAR_1E5_THRESHOLDS

logger = logging.getLogger(__name__)

SURVEYS_DIR = PROJECT_ROOT / "surveys"
SURVEYS = {"known_person": "Known person", "unknown_person": "Unknown person"}
QUESTIONS = {"q1": "1.", "q2": "2.", "age": "3."}  # answer column -> prefix of its header in the CSV
QUESTION_LABELS = {"q1": "Q1: same person? (human judgement)", "q2": "Q2: would AI say same person?"}
LEVELS = (1, 2, 3)
LEVEL_LABELS = {1: "1 definitely not", 2: "2", 3: "3 definitely yes"}
AGE_ORDER = ("Below 20", "20 - 29", "30 - 39", "40 - 49", "50 or above")
GRID_ROWS, GRID_COLUMNS, REAL_TILE = 2, 5, 0
PUBLISHABLE_GRIDS = ("unknown_person",)
MODELS = ("insightface", "curricularface", "uniface", "glint360k", "arc2face")
MODEL_LABELS = {"insightface": "InsightFace R100", "curricularface": "CurricularFace IR-101",
                "uniface": "UniFace R50", "glint360k": "TFace IR-101", "arc2face": "Arc2Face ArcFace R100"}
# Ordered answers in shades of one hue; the two surveys in two distinct hues.
LEVEL_COLORS = {1: "#b5d0f0", 2: "#6a9fe0", 3: "#1f5fb4"}
SURVEY_COLORS = {"known_person": "#eb6834", "unknown_person": "#2a78d6"}


def load_responses(path: Path) -> dict[str, np.ndarray]:
    """Answer columns of a Google Forms CSV export, keyed by ``QUESTIONS``."""
    with path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    columns = {key: next(h for h in rows[0] if h.startswith(prefix)) for key, prefix in QUESTIONS.items()}
    age = ["50 or above" if r[columns["age"]] in ("50 - 59", "60 or above") else r[columns["age"]] for r in rows]
    return {"q1": np.array([int(r[columns["q1"]]) for r in rows]),
            "q2": np.array([int(r[columns["q2"]]) for r in rows]),
            "age": np.array(age)}


def describe(answers: np.ndarray) -> dict:
    counts = Counter(answers.tolist())
    return {"n": int(answers.size), **{f"count_{v}": counts.get(v, 0) for v in LEVELS},
            **{f"percent_{v}": 100.0 * counts.get(v, 0) / answers.size for v in LEVELS},
            "mean": float(answers.mean()), "sd": float(answers.std(ddof=1)), "median": float(np.median(answers))}


def compare_surveys(known: np.ndarray, unknown: np.ndarray) -> dict:
    """Mann-Whitney U test; rank-biserial r > 0 means higher answers for the unknown person."""
    result = stats.mannwhitneyu(unknown, known, alternative="two-sided")
    return {"mann_whitney_u": float(result.statistic), "p_value": float(result.pvalue),
            "rank_biserial_r": float(2 * result.statistic / (known.size * unknown.size) - 1)}


def compare_questions(q1: np.ndarray, q2: np.ndarray) -> dict:
    """Paired Q1 vs Q2: Wilcoxon signed-rank (are they rated differently?) and Spearman (do they move together?)."""
    wilcoxon = stats.wilcoxon(q1, q2) if np.any(q1 != q2) else None
    spearman = stats.spearmanr(q1, q2)
    return {"q2_higher": int(np.sum(q2 > q1)), "equal": int(np.sum(q2 == q1)), "q2_lower": int(np.sum(q2 < q1)),
            "wilcoxon_p_value": float(wilcoxon.pvalue) if wilcoxon else 1.0,
            "spearman_rho": float(spearman.statistic), "spearman_p_value": float(spearman.pvalue)}


def age_effect(answers: np.ndarray, age: np.ndarray) -> dict:
    groups = [answers[age == group] for group in AGE_ORDER if np.any(age == group)]
    result = stats.kruskal(*groups)
    return {"kruskal_h": float(result.statistic), "p_value": float(result.pvalue),
            **{f"mean_{group}": float(answers[age == group].mean()) for group in AGE_ORDER if np.any(age == group)},
            **{f"n_{group}": int(np.sum(age == group)) for group in AGE_ORDER}}


def split_grid(image: np.ndarray) -> list[np.ndarray]:
    height, width = image.shape[0] // GRID_ROWS, image.shape[1] // GRID_COLUMNS
    return [image[r * height:(r + 1) * height, c * width:(c + 1) * width]
            for r in range(GRID_ROWS) for c in range(GRID_COLUMNS)]


def machine_scores(tiles: list[np.ndarray], detector: FaceDetector, recognizers: dict) -> tuple[list[dict], list[dict]]:
    """Per model: real-vs-generated and generated-vs-generated similarities and the decisions at FAR = 1e-5."""
    faces = []
    for index, tile in enumerate(tiles):
        face = detector.detect_primary(tile)
        if face is None:
            raise ValueError(f"No face detected in grid image {index + 1}")
        faces.append(face)
    summary, pairs = [], []
    for model, recognizer in recognizers.items():
        embeddings = np.stack([recognizer.embed(tile, face) for tile, face in zip(tiles, faces)])
        similarity = embeddings @ embeddings.T
        threshold = FAR_1E5_THRESHOLDS[model]
        generated = [i for i in range(len(tiles)) if i != REAL_TILE]
        real_vs_generated = similarity[REAL_TILE, generated]
        generated_pairs = np.array([similarity[i, j] for i, j in itertools.combinations(generated, 2)])
        all_pairs = np.array([similarity[i, j] for i, j in itertools.combinations(range(len(tiles)), 2)])
        summary.append({"model": model, "model_id": recognizer.model_id, "threshold": threshold,
                        "real_vs_generated_mean": real_vs_generated.mean(), "real_vs_generated_min": real_vs_generated.min(),
                        "real_vs_generated_max": real_vs_generated.max(),
                        "generated_pairs_mean": generated_pairs.mean(), "generated_pairs_min": generated_pairs.min(),
                        "real_vs_generated_accepted": int(np.sum(real_vs_generated >= threshold)),
                        "all_pairs_accepted": int(np.sum(all_pairs >= threshold)), "all_pairs": int(all_pairs.size),
                        "all_same_person": bool(np.all(all_pairs >= threshold))})
        pairs.extend({"model": model, "image_1": i + 1, "image_2": j + 1, "similarity": float(similarity[i, j]),
                      "same_person_at_far_1e-5": bool(similarity[i, j] >= threshold)}
                     for i, j in itertools.combinations(range(len(tiles)), 2))
    return summary, pairs


def plot_responses(responses: dict, path: Path) -> None:
    """100% stacked bars of the answers to Q1 and Q2 in each survey."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.8), sharey=True)
    for ax, question in zip(axes, ("q1", "q2")):
        for row, survey in enumerate(SURVEYS):
            answers = responses[survey][question]
            left = 0.0
            for level in LEVELS:
                share = 100.0 * np.mean(answers == level)
                ax.barh(row, share, left=left, color=LEVEL_COLORS[level], edgecolor="white", linewidth=2,
                        label=LEVEL_LABELS[level] if row == 0 else None)
                if share >= 6:
                    ax.text(left + share / 2, row, f"{share:.0f}%", ha="center", va="center", fontsize=9,
                            color="white" if level > 1 else "#0b0b0b")
                left += share
        ax.set_yticks(range(len(SURVEYS)),
                      [f"{label}\n(n = {responses[s]['q1'].size})" for s, label in SURVEYS.items()])
        ax.set_xlim(0, 100)
        ax.set_xlabel("respondents (%)")
        ax.set_title(QUESTION_LABELS[question], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    logger.info("Wrote %s", path)


def plot_machine(pairs: dict, path: Path) -> None:
    """Real-vs-generated similarity of the nine generated images per model, with each model's threshold."""
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for m, model in enumerate(MODELS):
        for s, survey in enumerate(SURVEYS):
            values = [p["similarity"] for p in pairs[survey] if p["model"] == model and p["image_1"] == REAL_TILE + 1]
            x = m + (s - 0.5) * 0.3
            ax.scatter(np.full(len(values), x), values, s=22, color=SURVEY_COLORS[survey], alpha=0.85,
                       label=SURVEYS[survey] if m == 0 else None, zorder=3)
        threshold = FAR_1E5_THRESHOLDS[model]
        ax.hlines(threshold, m - 0.4, m + 0.4, color="#52514e", linestyle=":", linewidth=1.2,
                  label="threshold at FAR = 1e-5" if m == 0 else None)
    ax.set_xticks(range(len(MODELS)), [MODEL_LABELS[m].replace(" ", "\n", 1) for m in MODELS], fontsize=8)
    ax.set_ylabel("cosine similarity to the real image")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    logger.info("Wrote %s", path)


def plot_grids(grids: dict, path: Path) -> None:
    """Grids as shown to respondents, with the real image marked."""
    fig, axes = plt.subplots(len(grids), 1, figsize=(10, 4.3 * len(grids)))
    for ax, (survey, image) in zip(np.atleast_1d(axes), grids.items()):
        ax.imshow(image[:, :, ::-1])
        height, width = image.shape[0] // GRID_ROWS, image.shape[1] // GRID_COLUMNS
        ax.add_patch(plt.Rectangle((0, 0), width - 1, height - 1, fill=False, edgecolor="#e34948", linewidth=3))
        ax.text(8, height - 12, "real", color="white", fontsize=11, fontweight="bold",
                bbox={"facecolor": "#e34948", "edgecolor": "none", "pad": 2})
        ax.set_title(f"{SURVEYS[survey]} survey", fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    logger.info("Wrote %s", path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="where to write results/human_survey")
    add_runtime_arguments(parser)
    args = parser.parse_args(argv)
    output_dir = args.results_dir / "human_survey"
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.log_level, log_file=output_dir / "human_survey_log.txt")

    try:
        responses = {survey: load_responses(SURVEYS_DIR / f"{survey}.csv") for survey in SURVEYS}
        grids = {survey: cv2.imread(str(SURVEYS_DIR / "images" / f"{survey}_grid.png")) for survey in SURVEYS}
        if any(grid is None for grid in grids.values()):
            raise FileNotFoundError(f"Missing grid image in {SURVEYS_DIR / 'images'}")
    except (FileNotFoundError, StopIteration) as error:
        logger.error("Cannot read the surveys: %s", error)
        return 1

    human_rows = [{"survey": survey, "question": question, **describe(answers[question])}
                  for survey, answers in responses.items() for question in ("q1", "q2")]
    tests = {
        "known_vs_unknown": {q: compare_surveys(responses["known_person"][q], responses["unknown_person"][q])
                             for q in ("q1", "q2")},
        "q1_vs_q2": {survey: compare_questions(a["q1"], a["q2"]) for survey, a in responses.items()},
        "age_effect_q1": {survey: age_effect(a["q1"], a["age"]) for survey, a in responses.items()},
        "age_effect_q2": {survey: age_effect(a["q2"], a["age"]) for survey, a in responses.items()},
    }

    detector = FaceDetector(DetectorConfig(), gpu_id=args.gpu_id)
    recognizers = {model: create_recognizer(model, gpu_id=args.gpu_id) for model in MODELS}
    machine_rows, pair_rows = [], {}
    for survey, grid in grids.items():
        summary, pairs = machine_scores(split_grid(grid), detector, recognizers)
        machine_rows.extend({"survey": survey, **row} for row in summary)
        pair_rows[survey] = pairs

    def save(name: str, rows: list[dict]) -> None:
        write_csv(output_dir / f"{name}.csv", list(rows[0]),
                  ([f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for v in row.values()] for row in rows))

    save("human_responses", human_rows)
    save("machine_scores", machine_rows)
    save("machine_pair_similarities", [{"survey": s, **p} for s, pairs in pair_rows.items() for p in pairs])
    write_json(output_dir / "statistical_tests.json", tests)
    plot_responses(responses, output_dir / "fig_human_responses.png")
    plot_machine(pair_rows, output_dir / "fig_machine_similarity.png")
    # Only the unknown person's images may be published; the known person's grid is never plotted.
    plot_grids({survey: grids[survey] for survey in PUBLISHABLE_GRIDS}, output_dir / "fig_unknown_person_grid.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

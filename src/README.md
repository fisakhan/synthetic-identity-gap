# Face recognition evaluation

1:1 face verification experiments comparing face recognition models on datasets laid out as
`data/<dataset>/<identity>/<image>`. Every image is paired with every other image; a pair is
genuine when both images are in the same identity folder.

All models share the same detection and alignment (SCRFD from InsightFace `buffalo_l`,
5-landmark alignment to 112x112), so differences in the results come from the recognition
backbone alone.

All models also use flip averaging, as in their official evaluation code: the embeddings of the
aligned face and of its horizontal mirror image are summed, then L2-normalised. Model ids end in
`-flip` to show this (e.g. `curricularface-ir101-flip`).

## Scripts

Run from any directory with the `evaluation` virtualenv (`pip install -r requirements.txt`).
Every script has `--help`.

| Script | Purpose |
|---|---|
| `0_insightface_detection.py IMAGE` | Draw detected faces (primary face in green) and landmarks |
| `1_verify.py IMAGE1 IMAGE2 [--models ...]` | Same person or not, per model |
| `2_frequency_distribution.py DATASET [--models ...]` | Score distributions of several models side by side |
| `3_insightface_evaluation.py DATASET` | Full evaluation of InsightFace ArcFace R100 (`glintr100`, Glint360K); `--weights ../models/buffalo_l/w600k_r50.onnx` for the R50 |
| `4_curricularface_evaluation.py DATASET` | Full evaluation of CurricularFace IR-101 |
| `5_uniface_evaluation.py DATASET` | Full evaluation of UniFace R50 (CASIA-WebFace) |
| `6_tface_glint360k_evaluation.py DATASET` | Full evaluation of Tencent TFace IR-101 (Glint360K, WebFace, MS1M) |
| `7_generated_images_study.py [--bases ...]` | Effect of Arc2Face-generated images (needs scripts 3–6 and 8 run on `X`, `X_` and `X26`); writes `results/generated_images_study/` |
| `8_arc2face_arcface_evaluation.py DATASET` | Full evaluation of Arc2Face's identity encoder (ArcFace IR-100, WebFace42M) |
| `9_human_survey_analysis.py` | Human surveys in `surveys/` (Google Forms CSVs and grid images) vs the five models; writes `results/human_survey/` |
| `remove_images_by_suffix.py DATASET --suffix S` | Remove images by file-name suffix (dry run unless `--delete`) |

`DATASET` is a name under `data/` (e.g. `HPID26`) or a path to a dataset directory.

Common options: `--det-size`, `--det-thresh`, `--min-face-score` (detection),
`--gpu-id` (`-1` = CPU), `--results-dir`. The evaluations also take `--weights` (other
weights for the same architecture), `--far` (TAR@FAR operating points) and `--strict`
(abort instead of skipping images without a face).

## Results

An evaluation writes to `results/<dataset>/<model id>__<detector tag>/`, and every file name
starts with the run name `<dataset>__<model id>__<detector tag>`, for example
`HPID26__uniface-r50-casiawebface-flip__scrfd320-dt0.20-q0.50_det_curves.png`:

| File | Content |
|---|---|
| `_metrics.json` | Configuration, counts, ROC-AUC, average precision, EER, TAR@FAR, package versions |
| `_score_distribution.png` | Genuine/impostor score histograms (linear and log) |
| `_roc_pr_curves.png` | ROC (linear and log-log) and precision-recall curves |
| `_det_curves.png` | FNMR vs FMR (linear and log-log) with the EER point |
| `_false_matches.csv` | Impostor pairs accepted at the EER threshold, highest score first |
| `_false_non_matches.csv` | Genuine pairs rejected at the EER threshold, lowest score first |
| `_failed_images.csv` | Images skipped as unreadable or without a face |
| `_embeddings.npz` | Embeddings with image paths and identities |
| `_log.txt` | Log of the run |

Each evaluation also appends a row to `results/<dataset>/<dataset>_evaluation_summary.csv`,
which collects all models evaluated on that dataset in one table.

The detector tag `scrfd320-dt0.20-q0.50` encodes the detector input size, detection threshold
and minimum score for the primary face. Custom `--weights` change the model id to
`<model>-<weights file name>`.

## Layout

```
src/
  face_eval/            shared package (detection, recognizers, metrics, plots, result files, CLI)
  CurricularFace/       CurricularFace backbone code (third-party, imported by the recognizer)
models/                 all model weights
  buffalo_l/            InsightFace SCRFD detector and ArcFace R50 w600k_r50 (folder name required by InsightFace)
  glintr100/            InsightFace ArcFace R100 (Glint360K) from antelopev2, the default InsightFace recognizer
  arc2face/             ArcFace IR-100 (WebFace42M) that Arc2Face is conditioned on (arcface.onnx)
  curricularface/       CurricularFace IR-101 weights
  uniface/              UniFace R50 ONNX weights and README
  glint360k/            Tencent TFace IR-101 ONNX weights (Glint360K, WebFace, MS1M)
```

To add a recognizer, subclass `FaceRecognizer` in `face_eval/recognizers.py`, register it in
`RECOGNIZERS`, and add a script that calls `run_evaluation_cli("<key>")`.

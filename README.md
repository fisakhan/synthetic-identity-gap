# Eyes versus Algorithms: The Synthetic Identity Gap

Code for the study *"Eyes versus Algorithms: The Synthetic Identity Gap"*, which evaluates Arc2Face-generated faces with face recognition
models and human observers.


[Arc2Face](https://arc2face.github.io/) turns the ArcFace embedding of one photo into any number of
photo-realistic images of the same person. This repository measures whether such images behave like real
photographs of the person, for face recognition (FR) models and for people. It adds 13 Arc2Face images per
identity to five face datasets, evaluates five FR models on the real images, the generated images and both
together (75 all-pairs evaluations), and compares the models with two human surveys.

In short: Arc2Face turns one photo into images that every face recognition model accepts as the same person,
but they are too uniform within a person and too alike across people to replace real photos. In an exploratory
pilot survey, most strangers also accepted them, while most people who knew the person did not.

![The image grid shown in the unknown-person survey](surveys/images/unknown_person_grid.png)

## Contents

```
src/                        all code (run the scripts from this folder)
  face_eval/                shared package: detection, recognizers, metrics, plots, result files, CLI
  CurricularFace/           official CurricularFace code (git submodule, MIT licence)
  0_ ... 10_*.py            numbered scripts (see "Scripts")
  requirements.txt          pinned Python packages
models/                     empty model folders: download the weights into them (see "Models")
data/                       empty dataset folders: put the images into them (see "Data")
surveys/                    human survey exports (anonymous) and the unknown-person grid
results/                    aggregated results of the study and the surveys (per-run results are not distributed)
```

## Requirements

- Linux with an NVIDIA GPU and CUDA for `onnxruntime-gpu` and PyTorch. Every script also runs on the CPU
  with `--gpu-id -1`, much more slowly.
- Python 3.12.
- At least 16 GB of RAM. The largest evaluation, CFPW26 (13,500 images, 91 million pairs), peaks at about
  13 GB; all other runs need less than 7 GB.

```bash
git clone --recursive https://github.com/fisakhan/synthetic-identity-gap.git
cd synthetic-identity-gap   # or, in an existing clone: git submodule update --init
python3.12 -m venv ~/.virtualenvs/evaluation
source ~/.virtualenvs/evaluation/bin/activate
pip install -r src/requirements.txt
```

Tested with Python 3.12.3, insightface 0.7.3, onnxruntime-gpu 1.25.1, torch 2.11.0, numpy 2.4.4,
scikit-learn 1.8.0, scipy 1.17.1 and OpenCV 4.13 on an NVIDIA RTX 4060 Laptop GPU with 30 GB of RAM.

## Models

The weights are not part of this repository. Download them from their sources and place them as shown;
each script finds its model at the path below, and `--weights` selects other weights of the same
architecture. Several sources (for example the InsightFace model packs) allow non-commercial research use
only; check each licence before use.

| Script key | Model | Backbone, training data | Path under `models/` | MD5 |
|---|---|---|---|---|
| `insightface` | InsightFace `glintr100`, from the `antelopev2` pack | ResNet-100, Glint360K, ArcFace loss | `glintr100/glintr100.onnx` | `3b366b98f786426f79629ddb2e56629c` |
| `curricularface` | Official CurricularFace model | IR-101, MS1MV2, CurricularFace loss | `curricularface/CurricularFace_Backbone.pth` | `60aaf6fc864d5fcac177650f74cd92a6` |
| `uniface` | Official UniFace model | LResNet50E-IR, CASIA-WebFace, UniFace loss | `uniface/UniFace_LResNet50EIR_casiawebface.onnx` | `f17c902990c50a7f420c7cd2310c3a8f` |
| `glint360k` | Tencent TFace IR-101 | IR-101, Glint360K, WebFace and MS1M (from the file name) | `glint360k/IR_101_glint360k_webface_glinms1m_megaface.onnx` | `6e917c4715d9d34f7dceabd161ddf03f` |
| `arc2face` | Arc2Face's identity encoder (reference model) | IR-100, WebFace42M, ArcFace loss | `arc2face/arcface.onnx` | `e7d9c8d75698dc35bcd2e342c3bb42e5` |
| detector | SCRFD-10G, from the `buffalo_l` pack | used by every model | `buffalo_l/det_10g.onnx` | `4c10eef5c9e168357a16fdd580fa8371` |

Sources:

- **`glintr100.onnx`** and **`det_10g.onnx`**: the InsightFace model packs `antelopev2` and `buffalo_l`
  ([InsightFace model zoo](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md)).
  The folder must be named `buffalo_l`, as InsightFace looks the detector up by pack name.
  `buffalo_l/w600k_r50.onnx` (ResNet-50, WebFace600K) can be evaluated with
  `--weights ../models/buffalo_l/w600k_r50.onnx`; it is not used in the paper.
- **`CurricularFace_Backbone.pth`**: the pre-trained IR-101 linked in the
  [CurricularFace repository](https://github.com/HuangYG123/CurricularFace) (Google Drive or Baidu Cloud).
- **`UniFace_LResNet50EIR_casiawebface.onnx`**: the authors' pre-trained ResNet-50 (CASIA-WebFace) linked in
  the [UniFace repository](https://github.com/Jason-Zhou-JC/UniFace), released as `model.onnx` and renamed.
  This export already sums the embeddings of the face and its mirror image.
- **`IR_101_glint360k_webface_glinms1m_megaface.onnx`**: an IR-101 from the
  [Tencent TFace](https://github.com/Tencent/TFace) model zoo, exported to ONNX. Its training loss is not
  documented.
- **`arcface.onnx`**: the encoder Arc2Face is conditioned on, from the
  [Arc2Face Hugging Face repository](https://huggingface.co/FoivosPar/Arc2Face) (`FoivosPar/Arc2Face`,
  file `arcface.onnx`).

All models share one front end, so differences come from the recognition backbone alone:

1. **Detection:** SCRFD-10G at 320×320, detection threshold 0.2. The primary face is the largest face
   scoring at least 0.5, otherwise the highest-scoring face.
2. **Alignment:** similarity transform of the five landmarks onto the standard ArcFace template, 112×112.
3. **Input:** RGB scaled to [−1, 1] for all five models.
4. **Flip averaging:** the embeddings of the crop and its mirror image are summed, as in the official
   evaluation code of the four independent models, then L2-normalised. Model ids end in `-flip`.
5. **Score:** cosine similarity of the normalised embeddings.

## Data

The datasets are not distributed here; obtain them from their providers under their terms. Each dataset is
used in three versions, laid out as `data/<dataset>/<identity>/<image>`:

| Folder | Content |
|---|---|
| `data/X` | Real images |
| `data/X_` | 13 Arc2Face images per identity, named `generated_1.png` … `generated_13.png` |
| `data/X26` | `X` + `X_`: the same identity folders holding both the real and the generated files (26 stands for the year 2026, not a number of images) |

| Dataset | Identities | Real images | Source | Generation source image |
|---|---|---|---|---|
| FEI | 199 | 2,587 (13 per identity) | [FEI face database](https://fei.edu.br/~cet/facedatabase.html) | `<id>-11.jpg` |
| HPID | 15 | 2,787 | [Head Pose Image Database (Pointing'04)](http://crowley-coutaz.fr/Head%20Pose%20Image%20Database.html) | `…146+0+0.jpg` or `…246+0+0.jpg` |
| MUCT | 274 | 3,755 | [MUCT database](http://www.milbo.org/muct) | first file alphabetically |
| CFPW | 500 | 7,000 (14 per identity) | [Celebrities in Frontal-Profile in the Wild](http://www.cfpw.io/) | `01.jpg` |
| NCKU | 90 | 6,623 | [NCKU face database](http://robotics.csie.ncku.edu.tw/Databases/FaceDetect_PoseEstimate.htm) | `A_<id>_+05.jpg` |

Notes on the data:

- **FEI:** identities are `id001` … `id200` without `id071`, which shows the same person as `id002`.
- **CFPW:** identity `100` failed to generate: its 13 Arc2Face images show a different person. It is kept in
  all results.
- **NCKU:** only 37 views per person were photographed; series `B` is series `A` mirrored by the database
  authors (`B_<id>_−θ` is `A_<id>_+θ` mirrored). One identity has no `B` series.
- **CFPW and NCKU** contain a few byte-identical images within one identity (27 groups and 2 groups).

### Generating the Arc2Face images

The generated images were made with the [Arc2Face](https://github.com/foivospar/Arc2Face) code, which is not
part of this repository. For each identity, one real source image (table above) was detected with the
`antelopev2` SCRFD detector at 640×640; the largest face's `arcface.onnx` embedding was L2-normalised and
given to Arc2Face (Stable Diffusion 1.5) with these settings:

| Setting | Value |
|---|---|
| Scheduler and steps | DPM-Solver, 25 steps |
| Guidance scale | 3.0 |
| Precision | float16 |
| Images per identity | 13, at 512×512 |
| Seed | 42 for MUCT, CFPW and NCKU; none for FEI and HPID |
| CFPW only | source padded with a 150-pixel white border before detection (tight crops) |

## Scripts

Run every script from `src/` with the virtual environment active. Every script has `--help`.

| Script | Purpose |
|---|---|
| `0_insightface_detection.py IMAGE` | Draw the detected faces (primary face in green) and landmarks |
| `1_verify.py IMAGE1 IMAGE2` | Same person or not, for each of the five models |
| `2_frequency_distribution.py DATASET` | Score distributions of several models side by side |
| `3_insightface_evaluation.py DATASET` | Full evaluation of InsightFace R100 (Glint360K) |
| `4_curricularface_evaluation.py DATASET` | Full evaluation of CurricularFace IR-101 |
| `5_uniface_evaluation.py DATASET` | Full evaluation of UniFace R50 |
| `6_tface_glint360k_evaluation.py DATASET` | Full evaluation of TFace IR-101 |
| `7_generated_images_study.py` | All analyses and figures of the study (needs scripts 3–6 and 8 on all 15 dataset versions) |
| `8_arc2face_arcface_evaluation.py DATASET` | Full evaluation of Arc2Face's identity encoder |
| `9_human_survey_analysis.py` | Human surveys compared with the five models |
| `10_revision_controls.py` | Control analyses: CFPW without identity 100, NCKU with grayscale generated images |
| `arc2face_embedding.py IMAGE` | Standalone Arc2Face-encoder embedding of one image (NumPy, OpenCV and ONNX Runtime only) |

`DATASET` is a folder name under `data/` (for example `HPID26`) or a path to a dataset folder. Common options:
`--det-size`, `--det-thresh` and `--min-face-score` (detection), `--gpu-id` (`-1` for the CPU) and
`--results-dir`. The evaluations also take `--weights`, `--far` (TAR@FAR operating points) and `--strict`
(stop instead of skipping images without a face).

`1_verify.py` accepts a pair when the cosine similarity reaches the model's threshold at FAR = 10⁻⁵, measured
on HPID26 (`src/face_eval/thresholds.py`): InsightFace 0.366, CurricularFace 0.363, UniFace 0.482,
TFace 0.362, Arc2Face encoder 0.318. Thresholds depend on the dataset; override them with
`--threshold MODEL=VALUE`.

## Reproducing the study

```bash
cd src

# 1. Evaluate the five models on all 15 dataset versions (75 runs, about 2.5 hours on one GPU).
for ds in FEI FEI_ FEI26 HPID HPID_ HPID26 MUCT MUCT_ MUCT26 CFPW CFPW_ CFPW26 NCKU NCKU_ NCKU26; do
  for script in 3_insightface_evaluation.py 4_curricularface_evaluation.py 5_uniface_evaluation.py \
                6_tface_glint360k_evaluation.py 8_arc2face_arcface_evaluation.py; do
    python "$script" "$ds"
  done
done

# 2. Analyses and figures of the study (about 20 minutes, up to 10 GB of RAM).
python 7_generated_images_study.py

# 3. Human surveys compared with the models.
python 9_human_survey_analysis.py

# 4. Control analyses: CFPW without identity 100, NCKU with grayscale generated images.
python 10_revision_controls.py
```

The study computes its real, generated and real–generated protocols from the embeddings of the `X26` runs;
it checks that the real and generated subsets reproduce the separate `X` and `X_` runs
(`consistency_with_separate_runs.csv`). GPU computation makes embeddings differ by about 10⁻⁴ between runs,
which leaves the reported metrics unchanged at the precision shown.

### Human surveys

Two Google Forms surveys each showed one grid of 10 face images (2 rows × 5 columns): the real photo at the
top left and nine Arc2Face images generated from it. The known-person survey showed a widely known public
figure (146 respondents), the unknown-person survey a person the respondents did not know (163 respondents).
Both asked the same questions on a 1–3 scale: whether the images show the same person, whether an AI
face-recognition system would recognize them as the same person, and the respondent's age group.

`9_human_survey_analysis.py` expects:

| File | Content |
|---|---|
| `surveys/known_person.csv`, `surveys/unknown_person.csv` | Google Forms exports: timestamp, the two answers and the age group; no personal data |
| `surveys/images/known_person_grid.png`, `surveys/images/unknown_person_grid.png` | The grids as shown (2560×1024, 512×512 tiles) |

Q1 asked: "To what extent do you believe, based solely on your visual judgment, that these images represent the
same person/identity?"; Q2: "Do you think a modern AI face-recognition system would recognize all these images
as the same person?". The known-person grid shows a public figure and is not distributed, so step 3 cannot be rerun from
this repository alone; its outputs are included in `results/human_survey/`. The script never draws the
known-person grid in its figures; only the unknown-person grid is plotted.

## Results

Per-run results are not distributed, because they name or show dataset images; the scripts recreate them.
Each evaluation writes `results/<dataset>/<model id>__<detector tag>/`, every file starting with
`<dataset>__<model id>__<detector tag>` (for example `CFPW26__uniface-r50-casiawebface-flip__scrfd320-dt0.20-q0.50`):

| File | Content |
|---|---|
| `_metrics.json` | Configuration, counts, ROC-AUC, average precision, EER, TAR@FAR, package versions |
| `_embeddings.npz` | Embeddings with image paths and identities |
| `_score_distribution.png`, `_roc_pr_curves.png`, `_det_curves.png` | Score histograms, ROC and precision-recall curves, DET curves |
| `_false_matches.csv`, `_false_non_matches.csv` | Error pairs at the EER threshold |
| `_failed_images.csv`, `_log.txt` | Skipped images and the run log |

Each run also appends a row to `results/<dataset>/<dataset>_evaluation_summary.csv`. The detector tag
`scrfd320-dt0.20-q0.50` encodes the detector input size, detection threshold and minimum primary-face score.

`7_generated_images_study.py` writes `results/generated_images_study/`:

| File | Content |
|---|---|
| `verification_by_protocol.csv` | d′, EER, TAR@FAR and score statistics per dataset, model and protocol |
| `threshold_transfer.csv` | Real-calibrated thresholds applied to real–generated and generated pairs |
| `source_image_similarity.csv`, `source_images.json` | Similarity to the source image; the source image of each identity |
| `identification_rank1.csv` | Rank-1 accuracy of real probes against source and generated galleries |
| `consistency_with_separate_runs.csv` | Check against the separate `X` and `X_` runs |
| `det_curves_CFPW.csv` | DET curve points on CFPW (`DET_BASE` in the script selects the dataset) |
| `fig_examples.png`, `fig_d_prime_by_protocol.png`, `fig_det_curves_CFPW.png`, `fig_pair_type_distributions.png`, `fig_identification_rank1.png` | Figures |

`9_human_survey_analysis.py` writes `results/human_survey/`: answer summaries (`human_responses.csv`),
statistical tests (`statistical_tests.json`), model decisions and similarities (`machine_scores.csv`,
`machine_pair_similarities.csv`) and figures.

`10_revision_controls.py` writes `results/revision_controls/`: `CFPW_without_identity_100.csv` and
`NCKU_greyscale_generated.csv`, each with every protocol's verification metrics and
the FAR and TAR at the real-pair threshold for FAR = 10⁻⁵.

## Acknowledgements

This work uses Arc2Face (Paraperas Papantoniou et al., ECCV 2024), ArcFace and SCRFD from InsightFace,
CurricularFace (Huang et al., CVPR 2020), UniFace (Zhou et al., ICCV 2023), Tencent TFace, and the FEI, HPID
(Pointing'04), MUCT, CFPW (Sengupta et al., WACV 2016) and NCKU face databases. Please cite the original works
when you use them.

## Citation

<!-- Add the paper's citation once published. -->

## Licence

The code in this repository is released under the [MIT Licence](LICENSE). The CurricularFace submodule has its
own MIT licence. Model weights and datasets are not part of this repository and keep the licences of their
sources.

"""1:1 face verification evaluation of InsightFace ArcFace ResNet-100 (antelopev2 glintr100, Glint360K) on a dataset.

Every image is paired with every other image; pairs of the same identity folder are genuine.
Results are written to results/<dataset>/<model id>__<detector tag>/.

Usage:
    python 3_insightface_evaluation.py HPID26
    python 3_insightface_evaluation.py /path/to/dataset --far 1e-2 1e-3
    python 3_insightface_evaluation.py --help
"""

import sys

from face_eval.cli import run_evaluation_cli

if __name__ == "__main__":
    sys.exit(run_evaluation_cli("insightface"))

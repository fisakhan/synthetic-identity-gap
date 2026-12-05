"""1:1 face verification evaluation of Tencent TFace IR-101 (Glint360K, WebFace, MS1M) on a dataset.

Every image is paired with every other image; pairs of the same identity folder are genuine.
Results are written to results/<dataset>/<model id>__<detector tag>/.

Usage:
    python 6_tface_glint360k_evaluation.py HPID26
    python 6_tface_glint360k_evaluation.py /path/to/dataset --far 1e-2 1e-3
    python 6_tface_glint360k_evaluation.py --help
"""

import sys

from face_eval.cli import run_evaluation_cli

if __name__ == "__main__":
    sys.exit(run_evaluation_cli("glint360k"))

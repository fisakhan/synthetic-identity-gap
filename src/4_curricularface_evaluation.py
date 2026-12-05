"""1:1 face verification evaluation of CurricularFace IR-101 on a dataset.

Every image is paired with every other image; pairs of the same identity folder are genuine.
Results are written to results/<dataset>/<model id>__<detector tag>/.

Usage:
    python 4_curricularface_evaluation.py HPID26
    python 4_curricularface_evaluation.py /path/to/dataset --far 1e-2 1e-3
    python 4_curricularface_evaluation.py --help
"""

import sys

from face_eval.cli import run_evaluation_cli

if __name__ == "__main__":
    sys.exit(run_evaluation_cli("curricularface"))

"""Shared building blocks for the Arc2FaceResearch face-recognition experiments.

Modules:
    paths        Project directory layout and dataset resolution.
    dataset      Scanning of identity-per-folder image datasets.
    detection    SCRFD face detection, primary-face selection and alignment.
    recognizers  Face recognition models behind a common embedding interface.
    extraction   Batch embedding extraction over a dataset.
    metrics      Pairwise verification scores and metrics (ROC, EER, TAR@FAR).
    plotting     Score-distribution, ROC/PR and DET figures.
    reporting    Result files (JSON, CSV, NPZ) and run naming.
    evaluation   End-to-end verification evaluation of one recognizer.
    cli          Shared command-line arguments and logging setup.
"""

"""Default verification thresholds of every recognizer."""

# Cosine-similarity thresholds at FAR = 1e-5 (1 accepted impostor pair in 100,000), measured on HPID26
# with the default detector settings and flip averaging, rounded up to 3 decimals so FAR stays <= 1e-5.
# Thresholds depend on the dataset.
FAR_1E5_THRESHOLDS = {
    "insightface": 0.366,
    "curricularface": 0.363,
    "uniface": 0.482,
    "glint360k": 0.362,
    "arc2face": 0.318,
}

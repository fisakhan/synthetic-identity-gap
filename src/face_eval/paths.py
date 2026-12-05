"""Project directory layout, resolved relative to this file (independent of the working directory)."""

from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"


def resolve_dataset(name_or_path: str) -> Path:
    """Return the directory of a dataset given either its path or its name under ``data/``.

    Raises:
        FileNotFoundError: If neither interpretation points to an existing directory.
    """
    candidate = Path(name_or_path).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    named = DATA_DIR / name_or_path
    if named.is_dir():
        return named.resolve()

    available = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir()) if DATA_DIR.is_dir() else []
    raise FileNotFoundError(
        f"Dataset '{name_or_path}' not found as a path or under {DATA_DIR}. "
        f"Available datasets: {', '.join(available) or 'none'}"
    )

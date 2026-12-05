"""Scanning of datasets laid out as ``<root>/<identity>/<image files>``."""

from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp"})


@dataclass(frozen=True)
class ImageRecord:
    """One image of the dataset and the identity (folder name) it belongs to."""

    path: Path
    identity: str


def scan_dataset(root: Path) -> list[ImageRecord]:
    """List all images of a dataset in a deterministic (sorted) order.

    Every sub-directory of ``root`` is one identity; files directly inside ``root`` are ignored.

    Raises:
        ValueError: If the dataset contains no images.
    """
    records = [
        ImageRecord(path=image_path, identity=identity_dir.name)
        for identity_dir in sorted(p for p in root.iterdir() if p.is_dir())
        for image_path in sorted(identity_dir.iterdir())
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not records:
        raise ValueError(f"No images found in {root} (expected <root>/<identity>/<image>)")
    return records

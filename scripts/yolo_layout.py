"""Locate YOLO images and labels without modifying the selected dataset."""
from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from safe_io import safe_read_text

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing"}


def load_dataset_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError:
        return {}
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig", errors="replace"))
    except (OSError, yaml.YAMLError):
        return {}
    return config if isinstance(config, dict) else {}


def _within(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root)
    except (OSError, RuntimeError, ValueError):
        return False


def _mirrored_label(image: Path) -> tuple[Path, Path, bool]:
    for parent in image.parents:
        if parent.name.casefold() in {"images", "jpegimages"}:
            relative = image.relative_to(parent).with_suffix(".txt")
            return parent.parent / "labels" / relative, parent.parent, True
    root = image.parent.parent
    return root / "labels" / f"{image.stem}.txt", root, False


def mirrored_yolo_label(image: Path) -> Path:
    return _mirrored_label(image)[0]


def _is_dataset_image(path: Path) -> bool:
    if path.suffix.casefold() not in IMAGE_SUFFIXES or path.name.startswith("."):
        return False
    # The region review editor keeps generated masks under drafts/<case>/<revision>/.
    # They can coexist with the original pictures in a selected dataset.
    return not (path.name.endswith(".mask.png") and len(path.parents) > 2 and path.parents[2].name == "drafts")


def find_yolo_label(image: Path, root: Path | None = None) -> Path | None:
    """Match image-tree or flat review-package labels within the dataset."""
    mirrored, layout_root, has_image_tree = _mirrored_label(image)
    sidecar = image.with_suffix(".txt")
    adjacent = [(sidecar, image.parent)] if sidecar.name.casefold() != "classes.txt" else []
    if has_image_tree:
        candidates = [(mirrored, layout_root), *adjacent]
    else:
        # Flat review packages keep images at the root and boxes under labels/.
        package_label = image.parent / "labels" / sidecar.name
        candidates = [*adjacent, (package_label, image.parent), (mirrored, layout_root)]
    for path, candidate_root in candidates:
        if _within(path, root if root is not None else candidate_root.resolve()) and path.is_file():
            return path
    return None


def _images(directory: Path, root: Path, *, recursive: bool = False) -> Iterator[Path]:
    if not _within(directory, root) or not directory.is_dir():
        return
    for folder, subdirs, filenames in os.walk(directory):
        subdirs[:] = sorted(name for name in subdirs if not name.startswith(".")) if recursive else []
        for filename in sorted(filenames):
            path = Path(folder) / filename
            if _is_dataset_image(path) and _within(path, root) and path.is_file():
                yield path


def _yaml_images(config: dict, root: Path) -> Iterator[tuple[Path, str]]:
    base = config.get("path")
    base = root / base if isinstance(base, str) and base else root
    if not _within(base, root) or not base.is_dir():
        base = root
    for split in ("train", "val", "test"):
        entries = config.get(split)
        entries = entries if isinstance(entries, list) else [entries]
        for entry in entries:
            if not isinstance(entry, str) or not entry.strip():
                continue
            source = base / entry.strip()
            if not _within(source, root):
                continue
            if source.is_dir():
                split_name = source.name if source.parent.name.casefold() == "images" else split
                yield from ((path, split_name) for path in _images(source, root, recursive=True))
            elif _is_dataset_image(source) and source.is_file():
                yield source, split
            elif source.suffix.casefold() == ".txt" and source.is_file():
                for line in safe_read_text(source).splitlines():
                    entry = line.strip()
                    if not entry or entry.startswith("#"):
                        continue
                    for path in (source.parent / entry, base / entry):
                        if _is_dataset_image(path) and _within(path, root) and path.is_file():
                            yield path, split
                            break


def _has_yolo_sidecar(images: list[Path], root: Path) -> bool:
    for image in images:
        sidecar = find_yolo_label(image, root)
        if sidecar is None:
            continue
        rows = safe_read_text(sidecar).split()
        if not rows:
            return True  # YOLO background image with an explicitly empty annotation.
        try:
            if len(rows) >= 5:
                int(rows[0])
                tuple(float(value) for value in rows[1:5])
                return True
        except ValueError:
            continue
    return False


def detector_image_paths(folder: Path) -> tuple[bool, list[tuple[Path, str]]]:
    """Recognize configured, images-first, split-first and flat detector roots."""
    from label_formats import folder_has_annotations

    root = folder.resolve()
    if not root.is_dir():
        return False, []
    config_path = root / "data.yaml"
    config = load_dataset_yaml(config_path) if _within(config_path, root) else {}
    configured = list(_yaml_images(config, root))
    if configured:
        return True, configured

    recognized = False
    found: list[tuple[Path, str]] = []
    splits = [root, *(path for path in sorted(root.iterdir()) if path.name.casefold() in SPLIT_NAMES)]
    for split in splits:
        if not _within(split, root) or not split.is_dir():
            continue
        images = split / "images"
        voc_images = split / "JPEGImages"
        if _within(images, root) and images.is_dir():
            recognized = True
            for path in _images(images, root, recursive=True):
                relative = path.relative_to(images)
                name = relative.parts[0] if split == root and len(relative.parts) > 1 else split.name
                found.append((path, name))
        elif _within(voc_images, root) and voc_images.is_dir():
            recognized = True
            found.extend((path, split.name) for path in _images(voc_images, root))
        else:
            flat = list(_images(split, root))
            if _has_yolo_sidecar(flat, root) or folder_has_annotations(split):
                recognized = True
                found.extend((path, split.name) for path in flat)
    return recognized, found

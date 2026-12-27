"""Local synthetic imagery shared by the model-assisted worker and browser cases."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def pattern(label, marker):
    image = Image.new("RGB", (160, 160), (230, 25, 20) if label == "A" else (18, 36, 225))
    draw = ImageDraw.Draw(image)
    for i in range(5, 160, 16):
        draw.rectangle((i, 0, i+6, 159) if label == "A" else (0, i, 159, i+6), fill="white")
    draw.rectangle((0, 0, 5, 5), fill=(37, marker, 11))
    return image


def fixture_images(root, swapped=True):
    for i, (split, label) in enumerate([("train", name) for name in "AB" for _ in range(12)]
                                      + [("val", "A"), ("test", "B")]):
        target = root / split / label
        target.mkdir(parents=True, exist_ok=True)
        visual = ("B" if label == "A" else "A") if swapped and i in (0, 12) else label
        pattern(visual, i).save(target / f"item-{i:02}.png")
    (root / "test/A").mkdir()
    shutil.copyfile(root / "train/A/item-01.png", root / "test/A/duplicate.png")
    return [root / split for split in ("train", "val", "test")]


def fixture_objects(root):
    images = root / "images/train"
    labels = root / "labels/train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    (root / "classes.txt").write_text("A\nB\nunused\n")
    for i in range(12):
        image = Image.new("RGB", (320, 160))
        image.paste(pattern("A", i), (0, 0))
        image.paste(pattern("B", i + 20), (160, 0))
        image.save(images / f"pair-{i:02}.png")
        ids = [1, 0] if i == 0 else [0, 1]
        (labels / f"pair-{i:02}.txt").write_text(f"{ids[0]} 0.25 0.5 0.45 0.9\n{ids[1]} 0.75 0.5 0.45 0.9\n")
    for directory, suffix in ((images, ".png"), (labels, ".txt")):
        shutil.copyfile(directory / ("pair-01" + suffix), directory / ("copy" + suffix))
    return [root]


def pattern_vector(source):
    if not isinstance(source, Image.Image):
        with Image.open(source) as image:
            return pattern_vector(image)
    red, _, blue = np.asarray(source.convert("RGB")).mean(axis=(0, 1))
    return np.eye(3, dtype=np.float32)[int(blue > red)]


def analyze(folders, objects=False):
    from react_visualize import run_image_visualization
    result = run_image_visualization(folders, "fixture-model", mode="detector" if objects else "classifier",
        unit="object" if objects else "image", include_raw_embeddings=True, model_loader=lambda _: pattern_vector,
        object_model_loader=lambda _, **kwargs: pattern_vector)
    return result, result.pop("_raw_embeddings")["fixture-model"]

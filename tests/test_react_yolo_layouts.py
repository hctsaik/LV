"""Data exploration reads common YOLO layouts through the normal run pipeline."""

import numpy as np
import pytest
from PIL import Image

from react_visualize import run_image_visualization


def write_sample(root, image_rel, label_rel, color, label):
    image_path = root / image_rel
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (48, 32), color).save(image_path)
    label_path = root / label_rel
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text(label + "\n", encoding="utf-8")
    return image_path.resolve()


def image_embedding(image):
    return np.asarray(image.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))


def load_image_model(_model_id):
    def embed(path):
        with Image.open(path) as image:
            return image_embedding(image)

    return embed


def load_object_model(_model_id, **_policy):
    return image_embedding


def run_detector(folders, unit):
    return run_image_visualization(
        folders, model_name="fixture-model", mode="detector", unit=unit,
        model_loader=load_image_model, object_model_loader=load_object_model,
    )


@pytest.mark.parametrize("unit", ["image", "object"])
@pytest.mark.parametrize("layout", [
    "images-first",
    "split-first",
    "split-first-sidecars",
    "flat-sidecars",
    "flat-review-package",
    "yaml-split-paths",
])
def test_visualize_pairs_yolo_labels_from_common_root_layouts(tmp_path, monkeypatch, unit, layout):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    if layout == "images-first":
        train_images, train_labels = "images/train", "labels/train"
        val_images, val_labels = "images/val", "labels/val"
    elif layout == "split-first":
        train_images, train_labels = "train/images", "train/labels"
        val_images, val_labels = "val/images", "val/labels"
    elif layout == "split-first-sidecars":
        train_images = train_labels = "train"
        val_images = val_labels = "val"
        (dataset / "labels").mkdir()
        (dataset / "labels" / "panel.txt").write_text("1 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    elif layout in {"flat-sidecars", "flat-review-package"}:
        train_images = val_images = "."
        train_labels = val_labels = "labels" if layout == "flat-review-package" else "."
    else:
        train_images, train_labels = "collections/batch-a/images", "collections/batch-a/labels"
        val_images, val_labels = "separate/batch-b/images", "separate/batch-b/labels"

    if layout == "yaml-split-paths":
        # Some demo datasets point train and val at the same physical images.
        # Scanning the YAML must include each shared image only once.
        (dataset / "data.yaml").write_text(
            f"train: {train_images}\nval: ./{train_images}\ntest: {val_images}\n"
            "names: {0: 刮痕, 1: 污漬}\n",
            encoding="utf-8",
        )
    else:
        (dataset / "classes.txt").write_text("刮痕\n污漬\n", encoding="utf-8")

    val_stem = "another-panel" if train_images == val_images else "panel"
    first = write_sample(
        dataset, f"{train_images}/panel.jpg", f"{train_labels}/panel.txt",
        (180, 65, 40), "0 0.25 0.5 0.25 0.5",
    )
    second = write_sample(
        dataset, f"{val_images}/{val_stem}.jpg", f"{val_labels}/{val_stem}.txt",
        (35, 75, 180), "1 0.75 0.5 0.4 0.5 0.9",
    )
    mask = dataset / train_images / "drafts" / "case-id" / "revision-id" / "region.mask.png"
    mask.parent.mkdir(parents=True)
    Image.new("L", (48, 32), color=255).save(mask)
    original_files = {path: path.read_bytes() for path in dataset.rglob("*") if path.is_file()}
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))

    run = run_detector([dataset], unit)

    assert run["class_names"] == ["刮痕", "污漬"]
    assert len(run["records"]) == 2
    records = dict(zip(run["image_paths"], run["records"], strict=True))
    assert set(records) == {first, second}
    assert records[first]["label"] == "刮痕"
    assert records[second]["label"] == "污漬"
    for image_path, row in records.items():
        assert row["filename"] == image_path.name
    if train_images != val_images:
        assert records[first]["split"] != records[second]["split"]
    if unit == "object":
        assert records[first]["bbox"] == [0.25, 0.5, 0.25, 0.5]
        assert records[second]["bbox"] == [0.75, 0.5, 0.4, 0.5]
        assert records[first]["score"] is None
        assert records[second]["score"] == pytest.approx(0.9)
    assert {path: path.read_bytes() for path in dataset.rglob("*") if path.is_file()} == original_files


@pytest.mark.parametrize("unit", ["image", "object"])
def test_visualize_resolves_local_yaml_image_lists_but_excludes_outside_paths(tmp_path, monkeypatch, unit):
    dataset = tmp_path / "selected"
    sibling = tmp_path / "other"
    first = write_sample(
        dataset, "collection/images/train/panel.jpg", "collection/labels/train/panel.txt",
        (180, 65, 40), "0 0.25 0.5 0.25 0.5",
    )
    second = write_sample(
        dataset, "collection/images/val/panel.jpg", "collection/labels/val/panel.txt",
        (35, 75, 180), "1 0.75 0.5 0.4 0.5 0.9",
    )
    outside = write_sample(
        sibling, "images/train/outside.jpg", "labels/train/outside.txt",
        (120, 160, 60), "1 0.5 0.5 0.4 0.4",
    )
    (sibling / "outside-list.txt").write_text("images/train/outside.jpg\n", encoding="utf-8")

    # Keep an in-root image whose matching annotation points outside the root.
    inside_with_outside_label = dataset / "collection/images/val/inside.jpg"
    Image.new("RGB", (48, 32), (140, 40, 95)).save(inside_with_outside_label)
    (dataset / "collection/labels/val/inside.txt").symlink_to(sibling / "labels/train/outside.txt")
    image_symlink = dataset / "collection/images/train/external-link.jpg"
    image_symlink.symlink_to(outside)

    lists = dataset / "lists"
    lists.mkdir()
    (lists / "train.txt").write_text(
        "# Paths relative to this list\n"
        "../collection/images/train/panel.jpg\n"
        "../../other/images/train/outside.jpg\n"
        "../collection/images/train/external-link.jpg\n"
        f"{outside.as_posix()}\n",
        encoding="utf-8",
    )
    (lists / "val.txt").write_text(
        "collection/images/val/panel.jpg\n"
        "../collection/images/val/inside.jpg\n",
        encoding="utf-8",
    )
    (dataset / "data.yaml").write_text(
        "train: lists/train.txt\nval: lists/val.txt\ntest: ../other/outside-list.txt\n"
        "names: [刮痕, 污漬]\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))

    run = run_detector([dataset], unit)
    records = dict(zip(run["image_paths"], run["records"], strict=True))
    expected = {first, second}
    if unit == "image":
        expected.add(inside_with_outside_label.resolve())
    assert len(run["records"]) == len(expected)
    assert set(records) == expected
    assert records[first]["label"] == "刮痕"
    assert records[second]["label"] == "污漬"
    assert records[first]["split"] != records[second]["split"]
    if unit == "image":
        assert records[inside_with_outside_label.resolve()]["label"] == "unknown"


@pytest.mark.parametrize("unit", ["image", "object"])
@pytest.mark.parametrize("select_split_first", [False, True])
def test_visualize_deduplicates_overlapping_dataset_and_split_selections(tmp_path, monkeypatch, unit, select_split_first):
    dataset = tmp_path / "dataset"
    first = write_sample(dataset, "train/images/panel.jpg", "train/labels/panel.txt",
                         (180, 65, 40), "0 0.25 0.5 0.25 0.5")
    second = write_sample(dataset, "val/images/panel.jpg", "val/labels/panel.txt",
                          (35, 75, 180), "1 0.75 0.5 0.4 0.5")
    (dataset / "classes.txt").write_text("刮痕\n污漬\n", encoding="utf-8")
    folders = [dataset / "train", dataset] if select_split_first else [dataset, dataset / "train"]
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))

    run = run_detector(folders, unit)

    assert len(run["records"]) == 2
    assert dict(zip(run["image_paths"], (row["label"] for row in run["records"]), strict=True)) == {
        first: "刮痕",
        second: "污漬",
    }


@pytest.mark.parametrize("unit", ["image", "object"])
def test_visualize_same_directory_yolo_preserves_numeric_classes_without_taxonomy(tmp_path, monkeypatch, unit):
    dataset = tmp_path / "dataset"
    first = write_sample(dataset, "a.jpg", "a.txt", (180, 65, 40), "7 0.25 0.5 0.25 0.5")
    second = write_sample(dataset, "b.jpg", "b.txt", (35, 75, 180), "23 0.75 0.5 0.4 0.5")
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))

    run = run_detector([dataset], unit)

    records = dict(zip(run["image_paths"], run["records"], strict=True))
    assert set(records) == {first, second}
    assert records[first]["label"] == "class_7"
    assert records[second]["label"] == "class_23"
    if unit == "object":
        assert records[first]["class_id"] == 7
        assert records[second]["class_id"] == 23

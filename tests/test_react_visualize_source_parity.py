import json

import numpy as np
import pytest
from PIL import Image

from react_visualize import (
    VisualizationInputError,
    _detector_class_names,
    run_image_visualization,
)


@pytest.mark.parametrize("unit", ["image", "object"])
def test_visualize_reads_yolo_and_flat_labelme_in_the_same_run(tmp_path, monkeypatch, unit):
    dataset = tmp_path / "dataset"
    yolo = dataset / "train"
    flat = dataset / "test"
    (yolo / "images").mkdir(parents=True)
    (yolo / "labels").mkdir()
    flat.mkdir()
    (dataset / "data.yaml").write_text("names:\n  1: 污漬\n  0: 刮痕\n", encoding="utf-8")
    (yolo / "classes.txt").write_text("舊刮痕\n舊污漬\n", encoding="utf-8")
    Image.new("RGB", (48, 32), (30, 60, 90)).save(yolo / "images" / "panel-yolo.png")
    (yolo / "labels" / "panel-yolo.txt").write_text("1 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    Image.new("RGB", (48, 32), (90, 60, 30)).save(flat / "panel-labelme.png")
    (flat / "panel-labelme.json").write_text(json.dumps({
        "imagePath": "panel-labelme.png", "imageWidth": 48, "imageHeight": 32,
        "shapes": [{"label": "刮痕", "points": [[12, 8], [36, 24]], "shape_type": "rectangle"}],
    }), encoding="utf-8")

    before = {path: path.read_bytes() for path in dataset.rglob("*") if path.is_file()}
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))

    def object_embedding(image):
        return np.asarray(image.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))

    def image_model(_model):
        def embed(path):
            with Image.open(path) as image:
                return object_embedding(image)
        return embed

    run = run_image_visualization(
        [yolo, flat], model_name="fixture-model", mode="detector", unit=unit,
        class_names=["備用刮痕", "備用污漬"], model_loader=image_model,
        object_model_loader=lambda _model, **_policy: object_embedding,
    )

    assert run["class_names"] == ["刮痕", "污漬"]
    assert [(row["filename"], row["split"], row["label"]) for row in run["records"]] == [
        ("panel-yolo.png", "train", "污漬"), ("panel-labelme.png", "test", "刮痕"),
    ]
    if unit == "object":
        assert [row["bbox"] for row in run["records"]] == [[0.5, 0.5, 0.5, 0.5]] * 2
    assert [point["label"] for point in run["points"]] == ["污漬", "刮痕"]
    assert before == {path: path.read_bytes() for path in dataset.rglob("*") if path.is_file()}


def test_visualize_taxonomy_interleaves_files_in_legacy_location_order(tmp_path):
    parent = tmp_path / "dataset"
    folder = parent / "train"
    folder.mkdir(parents=True)
    sources = [
        (parent / "classes.txt", "parent.txt"),
        (parent / "data.yaml", "parent.yaml"),
        (folder / "classes.txt", "selected.txt"),
        (folder / "data.yaml", "selected.yaml"),
        (tmp_path / "classes.txt", "grandparent.txt"),
        (tmp_path / "data.yaml", "grandparent.yaml"),
    ]
    for path, name in sources:
        value = f"names: [{name}]\n" if path.suffix == ".yaml" else f"{name}\n"
        path.write_text(value, encoding="utf-8")

    for path, name in sources:
        assert _detector_class_names([folder], ["manual"]) == [name]
        path.unlink()
    assert _detector_class_names([folder], ["manual"]) == ["manual"]


def test_visualize_uses_first_folder_and_preserves_manual_class_ids(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (second / "classes.txt").write_text("其他類別\n", encoding="utf-8")
    manual = ["共同", " 共同 ", "各異"]
    assert _detector_class_names([first, second], manual) == ["共同", "共同", "各異"]
    assert _detector_class_names([second, first], manual) == ["其他類別"]

    (first / "data.yaml").write_text("names: [第一類]\n", encoding="utf-8")
    assert _detector_class_names([first, second], manual) == ["第一類"]
    with pytest.raises(VisualizationInputError) as error:
        _detector_class_names([first, second], manual, coverage_discovery=True)
    assert error.value.code == "CLASS_NAMES_MISMATCH"


def test_coverage_preserves_its_taxonomy_fallback_order(tmp_path):
    folder = tmp_path / "train"
    folder.mkdir()
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text("names: [metadata]\n", encoding="utf-8")
    classes = folder / "classes.txt"
    classes.write_text("explicit\n", encoding="utf-8")
    assert _detector_class_names([folder], [], coverage_discovery=True) == ["explicit"]
    classes.unlink()
    assert _detector_class_names([folder], [], coverage_discovery=True) == ["metadata"]
    yaml_path.unlink()
    assert _detector_class_names([folder], [], coverage_discovery=True) == []


def test_visualize_rejects_unannotated_flat_detector_folder(tmp_path):
    image = tmp_path / "panel.png"
    Image.new("RGB", (48, 32), (30, 60, 90)).save(image)

    with pytest.raises(VisualizationInputError) as error:
        run_image_visualization([tmp_path], model_name="fixture-model", mode="detector", class_names=["part"])

    assert error.value.code == "INVALID_DETECTOR_DATASET"
    assert "LabelMe" in str(error.value)

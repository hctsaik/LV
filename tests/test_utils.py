import numpy as np
import pytest
from pathlib import Path


def test_extract_embeddings_shape(tmp_path):
    from _utils import extract_embeddings

    def mock_embed(path: Path) -> np.ndarray:
        return np.ones(64)

    paths = [tmp_path / f"{i}.jpg" for i in range(5)]
    for p in paths:
        p.write_bytes(b"x")

    result = extract_embeddings(paths, mock_embed)
    assert result.shape == (5, 64)


def test_extract_embeddings_preserves_values(tmp_path):
    from _utils import extract_embeddings

    def mock_embed(path: Path) -> np.ndarray:
        return np.array([float(path.stem)])

    paths = [tmp_path / f"{i}.jpg" for i in range(3)]
    for p in paths:
        p.write_bytes(b"x")

    result = extract_embeddings(paths, mock_embed)
    assert result[0, 0] == 0.0
    assert result[1, 0] == 1.0
    assert result[2, 0] == 2.0


def test_load_model_reuses_extractor_with_independent_crop_options(tmp_path, monkeypatch):
    import models
    from PIL import Image
    from _utils import load_model

    checkpoint = tmp_path / "dinov2_test" / "dinov2_test.pth"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    created = []

    class FakeExtractor:
        def __init__(self, model_name, pth_path, head):
            self.head = head
            created.append(self)

        def __call__(self, image):
            return np.array([image.width, image.height, self.head == "meanpool"])

    monkeypatch.setattr(models, "Dinov2Extractor", FakeExtractor)
    cache = {}
    cls = load_model("dinov2_test", tmp_path, keep_aspect=True, target_res=224,
                     head="cls", extractor_cache=cache)
    mean = load_model("dinov2_test", tmp_path, keep_aspect=True, target_res=336,
                      head="meanpool", extractor_cache=cache)
    image = Image.new("RGB", (64, 32))
    np.testing.assert_array_equal(cls(image), [224, 112, 0])
    np.testing.assert_array_equal(mean(image), [336, 168, 1])
    np.testing.assert_array_equal(cls(image), [224, 112, 0])
    assert len(created) == 1



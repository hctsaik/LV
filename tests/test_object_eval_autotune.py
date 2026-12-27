import numpy as np
from PIL import Image

import object_eval


def test_autotune_reuses_model_and_keeps_incremental_cache(tmp_path, monkeypatch):
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (32, 24), (40, 80, 120)).save(image_path)
    metadata = [{"image_path": image_path, "obj_index": 0, "class_id": 0,
                 "bbox": (0.5, 0.5, 0.5, 0.5)}]
    monkeypatch.setattr(object_eval, "dataset_fingerprint", lambda *args: {})
    monkeypatch.setattr(object_eval, "discover_yolo_objects", lambda *args: metadata)
    seen_caches = []

    def loader(name, *, extractor_cache, keep_aspect, target_res, head):
        seen_caches.append(extractor_cache)
        return lambda image: np.array([target_res, head == "meanpool"], dtype=np.float32)

    monkeypatch.setattr(object_eval, "load_model", loader)
    cache_dir = tmp_path / "cache"
    rows, _, _ = object_eval.run_autotune([image_path], [], cache_dir=cache_dir)
    assert len(rows) == 6
    assert len(seen_caches) == 6
    assert all(cache is seen_caches[0] for cache in seen_caches)
    seen_caches.clear()
    object_eval.run_autotune([image_path], [], cache_dir=cache_dir)
    assert not seen_caches

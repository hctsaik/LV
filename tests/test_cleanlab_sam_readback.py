"""Check that a SAM mask remains lossless in Annotation while LV gets detection bounds."""
import base64
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

import cleanlab_audit_api as api


def patch(value=255):
    image = Image.new("L", (5, 4))
    image.putpixel((4, 3), value)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return dict(label="spot", shape_type="mask", points=[[5, 6], [9, 9]],
                mask=base64.b64encode(buf.getvalue()).decode())


def test_cleanlab_returns_mask_bounds_and_keeps_original_sidecar(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(api.labeling, "handoff_root", lambda: root)
    path = root / "input.png"
    Image.new("RGB", (10, 10)).save(path)
    src = SimpleNamespace(path=path, sha=api.sha256_file(path))
    hid = "cleanlab_20261220_120000_abcdef"
    folder = root / hid
    (folder / "images").mkdir(parents=True)
    staged = folder / "images" / (src.sha + ".png")
    staged.write_bytes(path.read_bytes())
    issue = {"id": "example"}
    spec = dict(handoff_id=hid, source="cleanlab", items=[dict(sha256=src.sha, seed_sha="0" * 64)],
                payload=dict(kind="cleanlab_geometry", snapshot="snap", issue=issue))
    (folder / "_handoff.json").write_text(json.dumps(spec))
    rect = dict(label="scratch", shape_type="rectangle", points=[[0, 0], [2, 4]])
    raw = json.dumps(dict(imagePath=staged.name, imageWidth=10, imageHeight=10, shapes=[patch(), rect]))
    staged.with_suffix(".json").write_text(raw)
    result = api.readback(hid, src, ["scratch", "spot"], issue, "snap")
    assert result["boxes"] == [[1, .95, .95, .1, .1], [0, .1, .2, .2, .4]]
    assert staged.with_suffix(".json").read_text() == raw
    with pytest.raises(ValueError):
        api.readback(hid, src, ["scratch"], issue, "snap")


@pytest.mark.parametrize("change", [patch(0), patch(127), {"mask": "@@"}, {"points": [[5, 6], [9, 10]]},
                                    {"points": [[5, 6], [8, 9]]}, {"points": [[5.5, 6], [9, 9]]}])
def test_bad_mask_cannot_be_used_as_a_rectangle(change):
    with pytest.raises(ValueError):
        api._mask_box({**patch(), **change}, 10, 10)

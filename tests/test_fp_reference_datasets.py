import io
import json
import stat
import zipfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from fp_case_store import FalsePositiveCaseStore, digest, utc_now
from fp_reference_datasets import PREFIX, ReferenceDatasetRegistry, reference_dataset_router
from fp_reference_import import expand_uploads


def png(color="red"):
    output = io.BytesIO()
    Image.new("RGB", (32, 16), color).save(output, format="PNG")
    return output.getvalue()


def make_zip(files):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files:
            archive.writestr(name, data)
    return output.getvalue()


def client_at(path):
    store = FalsePositiveCaseStore(path)
    registry = ReferenceDatasetRegistry(store)
    app = FastAPI()
    app.include_router(reference_dataset_router(registry))
    return TestClient(app), registry


def post_preview(client, files, **options):
    return client.post(f"{PREFIX}/previews", data={"options": json.dumps(options)},
                       files=[("files", (name, data)) for name, data in files])


def test_zip_normal_preview_save_restore_and_protected_source(tmp_path):
    client, registry = client_at(tmp_path)
    data = png()
    link = zipfile.ZipInfo("bad/linked.png")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    archive = make_zip([
        ("cam-A/part.png", data), ("cam-B/part.png", data), ("missing.png", png("blue")),
        ("cam-A/part.txt", b"0 0.5 0.5 0.5 0.5"), ("labels/cam-B.txt", b""),
        ("unused.txt", b""), ("bad.png", b"invalid bytes"), ("../escape.png", data), (link, b"outside"),
    ])
    response = post_preview(client, [("bundle.zip", archive)], class_map={"0": "scratch"},
                            annotation_role="prediction", pairings={"cam-B/part.png": "labels/cam-B.txt"},
                            annotation_roles={"cam-A/part.txt": "ground_truth", "labels/cam-B.txt": "ground_truth"})
    assert response.status_code == 200, response.text
    preview = response.json()
    preview_path = f"{PREFIX}/previews/{preview['preview_id']}"
    images = {row["name"]: row for row in preview["images"]}
    assert client.get(PREFIX).json() == {"items": []}
    assert list(registry.store.assets.iterdir()) == []
    assert set(images) == {"cam-A/part.png", "cam-B/part.png", "missing.png"}
    a, b = images["cam-A/part.png"], images["cam-B/part.png"]
    assert a["annotation"]["boxes"] == [{"class": "scratch", "box": [0.25, 0.25, 0.75, 0.75]}]
    assert b["annotation"]["status"] == "empty" and b["duplicate_of"] == a["id"]
    assert images["missing.png"]["annotation"]["status"] == "missing"
    assert {row["name"] for row in preview["errors"]} == {"bad.png", "../escape.png", "bad/linked.png"}
    assert preview["unpaired"] == ["unused.txt"]
    preview_image = client.get(f"{preview_path}/images/{a['id']}")
    assert preview_image.content == data and preview_image.headers["content-type"] == "image/png"
    assert client.post(preview_path, json={"name": "  "}).status_code == 400

    saved_response = client.post(preview_path, json={"name": "  共用樣本  "})
    assert saved_response.status_code == 200, saved_response.text
    saved = saved_response.json()
    saved_id = saved["id"]
    assert saved["name"] == "共用樣本" and saved["image_count"] == 3
    assert saved["unpaired"] == ["unused.txt"]
    assert all("source" not in row and "raw_text" not in row["annotation"] for row in saved["images"])
    assert str(tmp_path) not in saved_response.text
    assert client.post(preview_path, json={"name": "retry"}).json() == saved
    assert client.get(f"{preview_path}/images/{a['id']}").status_code == 404
    assert len(list(registry.store.assets.iterdir())) == 2

    restarted, reread = client_at(tmp_path)
    registry_image = reread.load(saved_id)["images"][0]
    assert registry_image["annotation"]["raw_text"] == "0 0.5 0.5 0.5 0.5"
    path = reread.store.image_path(registry_image["source"])
    assert restarted.get(f"{PREFIX}/{saved_id}/images/{a['id']}").content == path.read_bytes() == data
    assert restarted.get(PREFIX).json()["items"][0]["id"] == saved_id
    assert restarted.get(f"{PREFIX}/{saved_id}").json() == saved
    path.write_bytes(png("green"))
    assert restarted.get(f"{PREFIX}/{saved_id}/images/{a['id']}").status_code == 400


def test_individual_file_strict_role_and_csv_shared_paths(tmp_path):
    client, _ = client_at(tmp_path)
    data = png()
    prediction = post_preview(client, [("part.png", data), ("part.txt", b"0 .5 .5 .5 .5")], class_map={"0": "scratch"})
    assert prediction.status_code == 200, prediction.text
    annotation = prediction.json()["images"][0]["annotation"]
    assert annotation["role"] == "prediction" and annotation["status"] == "error" and not annotation["boxes"]
    preview_path = f"{PREFIX}/previews/{prediction.json()['preview_id']}"
    assert client.delete(preview_path).status_code == 204
    assert client.post(preview_path, json={"name": "discarded"}).status_code == 404

    upload = make_zip([
        ("source-a/part.png", data), ("source-b/part.png", png("blue")),
        ("boxes.csv", b"path,cat,left,top,right,bottom,prob\nsource-b/part.png,scratch,8,4,16,8,0.75\n"),
    ])
    proposal = post_preview(client, [("nested.zip", upload)], annotation_format="csv", coordinates="pixels",
                            box_format="xyxy", class_map={"scratch": "瑕疵"},
                            field_map={"image": "path", "class": "cat", "x": "left", "y": "top", "w": "right", "h": "bottom", "score": "prob"})
    assert proposal.status_code == 200, proposal.text
    a, b = proposal.json()["images"]
    assert a["annotation"]["status"] == "missing"
    assert b["annotation"]["boxes"] == [{"class": "瑕疵", "box": [0.25, 0.25, 0.5, 0.5], "score": 0.75}]


def test_legacy_manifest_readback_preserves_bytes(tmp_path):
    client, registry = client_at(tmp_path)
    data = png()
    stored = registry.store.ingest(data, "a.png", "reference")
    source = {**stored, "source_path": "/original/an/operator/local/path.png"}
    identity = "dataset_" + "f" * 32
    image_id = "image_" + "e" * 16
    legacy = {"id": identity, "name": "原 Streamlit 資料", "created_at": utc_now(), "images": [{
        "id": image_id, "name": "nested/a.png", "sha256": digest(data), "size": [32, 16],
        "annotation": {"status": "missing", "role": "ground_truth", "boxes": []},
        "duplicate_of": None, "source": source,
    }], "errors": []}
    path = registry.root / f"{identity}.json"
    original = json.dumps(legacy).encode()
    path.write_bytes(original)
    (registry.root / "dataset_link.json").symlink_to(path)
    response = client.get(f"{PREFIX}/{identity}")
    assert response.status_code == 200 and response.json()["name"] == legacy["name"]
    assert "/original" not in response.text and stored["asset"] not in response.text
    assert client.get(f"{PREFIX}/{identity}/images/{image_id}").content == data
    assert client.get(f"{PREFIX}/dataset_link").status_code == 400
    assert client.get(f"{PREFIX}/dataset_missing").status_code == 404
    assert client.get(PREFIX).json()["items"][0]["id"] == identity
    assert registry.load(identity) == legacy and path.read_bytes() == original


def test_zip_entry_budget_applies_to_invalid_members_and_directories():
    data = make_zip([("ignored/", b""), ("../invalid", b""), ("valid.png", png())])
    entries, errors = expand_uploads([("many.zip", data)], max_files=2)
    assert not entries
    assert [entry["name"] for entry in errors] == ["../invalid", "many.zip"]


def test_intake_group_split_append_replay_and_revision_conflict(tmp_path):
    import uuid
    from threading import RLock

    from fp_reference_intake import reference_dataset_intake_router

    client, registry = client_at(tmp_path)
    client.app.include_router(reference_dataset_intake_router(registry, RLock()))
    red, blue = png(), png("blue")
    proposal = post_preview(client, [("bundle.zip", make_zip([
        ("cam-A/part.png", red), ("cam-A/part.txt", b"0 .5 .5 .5 .5 .4"),
        ("cam-B/part.png", red), ("cam-B/part.txt", b"0 .5 .5 .5 .5"),
        ("other.png", blue), ("other.txt", b""),
    ]))], class_map={"0": "scratch"}, annotation_roles={"cam-B/part.txt": "ground_truth", "other.txt": "ground_truth"})
    assert proposal.status_code == 200, proposal.text
    saved = client.post(f"{PREFIX}/previews/{proposal.json()['preview_id']}", json={"name": "測試批次"}).json()
    path = f"{PREFIX}/{saved['id']}/intake"

    grouped_payload = {"operation_id": str(uuid.uuid4()), "mode": "grouped", "title": "同一案件"}
    response = client.post(path, json=grouped_payload)
    assert response.status_code == 200, response.text
    grouped = response.json()
    assert (grouped["added_sources"], grouped["added_regions"]) == (2, 1)
    case = grouped["cases"][0]
    assert case["title"] == "同一案件" and case["revision"] == 1 and len(case["sources"]) == 2
    assert {source["kind"] for source in case["sources"]} == {"original"}
    assert case["items"][0]["review"]["verdict"] == "pending"
    assert case["items"][0]["origin"] == "imported_prediction" and case["items"][0]["score"] == 0.4
    annotations = [entry["annotation"] for entry in case["evidence"] if entry["role"] == "imported_record"]
    assert [(entry["role"], entry["status"]) for entry in annotations] == [
        ("prediction", "provided"), ("ground_truth", "provided"), ("ground_truth", "empty"),
    ]
    assert client.post(path, json=grouped_payload).json() == grouped
    assert client.post(path, json={**grouped_payload, "title": "Changed"}).status_code == 409

    payload = {"operation_id": str(uuid.uuid4()), "mode": "append", "case_id": case["id"], "expected_revision": 1, "source_kind": "screenshot"}
    appended = client.post(path, json=payload)
    assert appended.status_code == 200, appended.text
    new_case = appended.json()["cases"][0]
    assert len(new_case["sources"]) == 4 and len(new_case["items"]) == 2 and new_case["revision"] == 2
    assert {source["kind"] for source in new_case["sources"]} == {"original", "screenshot"}
    assert client.post(path, json=payload).json() == appended.json()
    assert client.post(path, json={**payload, "operation_id": str(uuid.uuid4())}).status_code == 409
    no_duplicate = client.post(path, json={**payload, "expected_revision": 2, "operation_id": str(uuid.uuid4())})
    assert no_duplicate.status_code == 200 and no_duplicate.json()["added_sources"] == no_duplicate.json()["added_regions"] == 0
    assert len(no_duplicate.json()["cases"][0]["evidence"]) == len(new_case["evidence"])

    split_payload = {"operation_id": str(uuid.uuid4()), "mode": "split", "title": "拆開"}
    split = client.post(path, json=split_payload)
    assert split.status_code == 200, split.text
    returned = split.json()["cases"]
    assert len(returned) == 3 and len(registry.store.list()) == 4
    assert [record["title"] for record in returned] == ["拆開 · cam-A/part.png", "拆開 · cam-B/part.png", "拆開 · other.png"]
    assert returned[1]["items"][0]["origin"] == "imported_ground_truth"
    assert returned[1]["items"][0]["review"]["verdict"] == "pending"
    assert returned[1]["items"][0]["score"] is None
    assert not returned[2]["items"]
    assert client.post(path, json=split_payload).json() == split.json()
    assert str(tmp_path) not in split.text

    bad_asset = registry.store.image_path(registry.load(saved["id"])["images"][-1]["source"])
    bad_asset.write_bytes(red)
    assert client.post(path, json={**split_payload, "operation_id": str(uuid.uuid4())}).status_code == 422
    assert len(registry.store.list()) == 4


def test_bulk_case_write_rolls_back_new_case_on_later_revision_conflict(tmp_path):
    import pytest

    _, registry = client_at(tmp_path)
    store = registry.store
    source = store.ingest(png(), "a.png", "original")
    previous = store.create(source)
    refreshed = store.save(previous)
    pending = store.new_case(source, "new case")
    with pytest.raises(ValueError, match="已在另一個視窗更新"):
        store.save_many([pending, previous])
    assert store.list() == [refreshed]
    with store._connect() as con:
        assert con.execute("SELECT COUNT(*) FROM history").fetchone()[0] == 2


def test_direct_intake_disallows_duplicate_names_and_confirms_uploaded_preview(tmp_path):
    import uuid
    from threading import RLock

    from fp_reference_intake import reference_dataset_intake_router

    client, registry = client_at(tmp_path)
    client.app.include_router(reference_dataset_intake_router(registry, RLock()))
    duplicates = post_preview(client, [("箔面.png", png()), ("箔面.png", png("blue"))], case_intake=True)
    assert duplicates.status_code == 400 and "重複檔名" in duplicates.json()["detail"]
    assert not list(registry.previews.iterdir())
    unsupported = post_preview(client, [("batch.zip", make_zip([("a.png", png())]))], case_intake=True)
    assert unsupported.status_code == 400

    proposal = post_preview(client, [
        ("箔面.png", png()), ("箔面.txt", b"0 .5 .5 .5 .5"),
        ("正常.png", png("green")), ("正常.txt", b""), ("待覆核.png", png("blue")),
    ], case_intake=True, annotation_role="ground_truth", class_map={"0": "刮痕"})
    assert proposal.status_code == 200, proposal.text
    preview = proposal.json()
    assert [row["annotation"]["status"] for row in preview["images"]] == ["provided", "empty", "missing"]
    preview_path = f"{PREFIX}/previews/{preview['preview_id']}"
    assert client.get(f"{preview_path}/images/{preview['images'][0]['id']}").content == png()
    assert client.get(PREFIX).json()["items"] == [] and not registry.store.list()
    assert not list(registry.store.assets.iterdir())
    assert client.post(preview_path, json={"name": "incorrect save path"}).status_code == 400
    payload = {"operation_id": str(uuid.uuid4()), "source_kind": "screenshot", "mode": "split", "title": "批次中文"}
    response = client.post(f"{preview_path}/intake", json=payload)
    assert response.status_code == 200, response.text
    imported = response.json()
    cases = imported["cases"]
    assert [case["title"] for case in cases] == ["批次中文 · 箔面.png", "批次中文 · 正常.png", "批次中文 · 待覆核.png"]
    assert [case["sources"][0]["name"] for case in cases] == ["箔面.png", "正常.png", "待覆核.png"]
    assert all(case["sources"][0]["kind"] == "screenshot" for case in cases)
    assert len(cases[0]["items"]) == 1 and not cases[1]["items"] and not cases[2]["items"]
    region = cases[0]["items"][0]
    assert (region["origin"], region["review"]["verdict"], region["label"]) == ("imported_ground_truth", "pending", "刮痕")
    assert client.post(f"{preview_path}/intake", json=payload).json() == imported
    assert client.get(PREFIX).json()["items"] == [imported["dataset"]]
    assert registry.load(imported["dataset"]["id"])["images"][0]["source"]["kind"] == "screenshot"
    assert client.get(f"{preview_path}/images/{preview['images'][0]['id']}").status_code == 404

    incoming = post_preview(client, [("補入.png", png("yellow"))], case_intake=True)
    incoming_path = f"{PREFIX}/previews/{incoming.json()['preview_id']}/intake"
    assert client.post(incoming_path, json=payload).status_code == 409
    assert len(client.get(PREFIX).json()["items"]) == 1
    advanced = registry.store.save(registry.store.load(cases[0]["id"]))
    append_payload = {"operation_id": str(uuid.uuid4()), "mode": "append", "source_kind": "original", "case_id": advanced["id"]}
    conflict = client.post(incoming_path, json={**append_payload, "expected_revision": 1})
    assert conflict.status_code == 409
    assert len(client.get(PREFIX).json()["items"]) == 1
    appended = client.post(incoming_path, json={**append_payload, "expected_revision": advanced["revision"]})
    assert appended.status_code == 200, appended.text
    updated = appended.json()["cases"][0]
    assert [source["kind"] for source in updated["sources"]] == ["screenshot", "original"]
    assert appended.json()["dataset"]["name"] == advanced["title"]

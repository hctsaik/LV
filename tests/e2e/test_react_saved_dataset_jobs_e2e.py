"""Run saved human-reviewed data against pinned executable ONNX revisions in the UI."""
from __future__ import annotations

import csv
import hashlib
import json
from io import BytesIO
from urllib.parse import urlencode
from zipfile import ZipFile

import pytest

from fp_case_store import FalsePositiveCaseStore
from fp_onnx_demo import make_demo_model
from react_web_shell import create_app
from .test_react_reference_evaluation_e2e import png
from .test_react_web_shell_e2e import ROOT, _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]


def test_saved_dataset_runs_pinned_detector_pair_and_reopens_evaluation(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before running the browser test")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    store = FalsePositiveCaseStore()
    source = store.ingest(png("#777777"), "報案.png", "original")
    case = store.create(source, "固定前後模型評估")
    other = store.create(source, "另一案件")
    normal_image = png("#505050")
    defect_image = png("#e6e6e6")
    upload = BytesIO()
    with ZipFile(upload, "w") as archive:
        archive.writestr("01-正常.png", normal_image)
        archive.writestr("01-正常.txt", "")
        archive.writestr("02-瑕疵.png", defect_image)
        archive.writestr("02-瑕疵.txt", "0 .5 .5 .75 .75")
    baseline_model = make_demo_model(tmp_path / "baseline.onnx", detection=True, bias=0.3)
    candidate_model = make_demo_model(tmp_path / "candidate.onnx", detection=True)

    server, thread, base_url = _start_api(create_app(model_catalog=lambda: []))
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1450, "height": 1020})
            base_profiles = base_url + "/api/v1/external-model-profiles"
            base_assets = base_url + "/api/v1/external-model-assets"
            config = {"output_format": "xyxy", "class_names": ["刮痕"], "normal_classes": [],
                      "input_size": [32, 32], "resize": "stretch", "threshold": 0.5}

            def profile(path, name):
                asset = page.request.post(f"{base_assets}?filename={path.name}", data=path.read_bytes(),
                                          headers={"Content-Type": "application/octet-stream"})
                assert asset.status == 201, asset.text()
                result = page.request.post(base_profiles, data={"name": name, "asset_sha256": asset.json()["sha256"],
                                                                "config": {**config, "model_version": name}})
                assert result.status == 201, result.text()
                return result.json()

            baseline = profile(baseline_model, "改善前")
            candidate = profile(candidate_model, "改善後")
            revised = page.request.patch(f"{base_profiles}/{baseline['id']}", data={
                "expected_revision": 1, "name": "改善前（較新版）", "asset_sha256": candidate["asset"]["sha256"],
            })
            assert revised.ok and revised.json()["revision"] == 2

            reference = base_url + "/api/v1/fp-reference-datasets/previews"
            preview = page.request.post(reference, multipart={
                "files": {"name": "固定評估.zip", "mimeType": "application/zip", "buffer": upload.getvalue()},
                "options": json.dumps({"annotation_role": "ground_truth", "class_map": {"0": "刮痕"}}),
            })
            assert preview.ok, preview.text()
            stored = page.request.post(f"{reference}/{preview.json()['preview_id']}", data={"name": "固定測試批次"})
            assert stored.ok, stored.text()
            dataset = stored.json()
            page.goto(f"{base_url}/?{urlencode({'inv_case': case['id']})}")
            review = page.get_by_test_id("reference-dataset-evaluation")
            expect(review.get_by_test_id("reference-evaluation-dataset")).to_have_value(dataset["id"])
            review.get_by_label("評估用途").select_option("independent")
            review.get_by_label("確認未用於訓練、選樣或調整門檻").check()
            review.get_by_label("獨立切分依據").fill("另一批次，未參與開發")
            review.get_by_role("radio", name="表格編輯").check()
            table = review.get_by_test_id("reference-evaluation-table")
            for name, truth, group in (("01-正常.png", "normal", "lot-normal"), ("02-瑕疵.png", "defect", "lot-defect")):
                table.get_by_label(f"{name} 真值").select_option(truth)
                table.get_by_label(f"已人工確認 {name}").check()
                table.get_by_label(f"{name} 覆核者").fill("測試工程師")
                table.get_by_label(f"{name} 框標註完整").check()
                table.get_by_label(f"{name} 批次／群組").fill(group)
            prepare = review.get_by_test_id("prepare-reference-evaluation")
            with page.expect_response(lambda value: value.url.endswith("/evaluation-manifest")) as prepared:
                prepare.click()
            assert prepared.value.ok, prepared.value.text()
            fingerprint = prepared.value.json()["dataset_fingerprint"]
            page.get_by_label("評估改善前模型").select_option(baseline["id"])
            page.get_by_label("評估改善前版本").select_option("1")
            page.get_by_label("評估改善後模型").select_option(candidate["id"])
            page.get_by_label("評估最低支持數").fill("1")

            with page.expect_response(lambda value: value.url.endswith("/evaluations") and value.request.method == "POST") as queued:
                page.get_by_test_id("fp-run-paired-evaluation").click()
            assert queued.value.status == 202, queued.value.text()
            submitted = queued.value.request.post_data_json
            assert submitted["reference_dataset"]["dataset_fingerprint"] == fingerprint
            assert "manifest" not in submitted and "base_dir" not in submitted
            job = queued.value.json()["job"]
            other_job_path = f"{base_url}/api/v1/fp-cases/{other['id']}/evaluation-jobs/{job['id']}"
            assert page.request.get(other_job_path).status == 404
            expect(page.get_by_test_id("fp-evaluation-job")).to_contain_text("模型評估已保存", timeout=90_000)
            result_area = page.get_by_test_id("fp-paired-evaluation-result")
            expect(result_area).to_contain_text("符合本次固定資料集驗收門檻")
            result = store.load(case["id"])["evaluations"][0]
            assert result["dataset_fingerprint"] == fingerprint
            assert result["baseline_profile"]["revision"] == 1
            assert result["baseline_profile"]["asset_sha256"] == hashlib.sha256(baseline_model.read_bytes()).hexdigest()
            assert result["candidate_profile"]["asset_sha256"] == hashlib.sha256(candidate_model.read_bytes()).hexdigest()
            assert [result[key]["false_alarms"] for key in ("baseline", "candidate")] == [1, 0]
            assert [result[key]["misses"] for key in ("baseline", "candidate")] == [0, 0]
            assert [result[key]["detection"]["fp"] for key in ("baseline", "candidate")] == [1, 0]
            assert [result[key]["detection"]["tp"] for key in ("baseline", "candidate")] == [1, 1]
            assert [row["sha256"] for row in result["manifest"]["items"]] == [
                hashlib.sha256(data).hexdigest() for data in (normal_image, defect_image)
            ]
            job_url = f"{base_url}/api/v1/fp-cases/{case['id']}/evaluation-jobs/{job['id']}"
            assert page.request.post(job_url + "/result").json()["evaluation"]["id"] == result["id"]
            assert len(store.load(case["id"])["evaluations"]) == 1

            page.reload()
            expect(page.get_by_label("評估紀錄")).to_have_value(result["id"])
            review = result_area.get_by_role("region", name="逐圖回查")
            expect(review.get_by_role("row")).to_have_count(3)
            review.get_by_label("變化類型").select_option("recovered")
            expect(review.get_by_role("row")).to_have_count(2)
            expected_sha = hashlib.sha256(normal_image).hexdigest()
            review.get_by_role("searchbox").fill(expected_sha)
            review.get_by_role("table").get_by_role("button").click()
            expect(review.get_by_role("img", name="評估原圖")).to_be_visible()
            with page.expect_download() as table_download:
                review.get_by_role("button", name="下載篩選結果 CSV（AI4BI）").click()
            with table_download.value.path().open(encoding="utf-8", newline="") as stream:
                record, = csv.DictReader(stream)
            assert record["evaluation_id"] == result["id"]
            assert record["image_id"] == expected_sha
            assert record["transition"] == "recovered"
            assert record["candidate_asset_sha256"] == result["candidate_profile"]["asset_sha256"]
            assert record["baseline_result"] == "false_alarm"
            assert record["candidate_result"] == "correct"
            assert "reviewer" not in record and "path" not in record
            review.get_by_role("searchbox").fill("no-such-id")
            expect(review.get_by_role("button", name="下載篩選結果 CSV（AI4BI）")).to_be_disabled()
            with page.expect_download() as export:
                result_area.get_by_role("button", name="下載評估 JSON").click()
            exported = export.value.path().read_text(encoding="utf-8")
            assert json.loads(exported)["id"] == result["id"]
            assert "model_path" not in exported and str(tmp_path) not in exported
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)

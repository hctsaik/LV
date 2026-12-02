"""Run managed browser comparison with real DINO weights and opaque folder grants."""
from __future__ import annotations

import hashlib
from io import BytesIO
from urllib.parse import urlencode

import pytest
from PIL import Image, ImageDraw

import react_web_shell
from fp_case_store import FalsePositiveCaseStore
from react_web_shell import create_app
from .test_react_web_shell_e2e import ROOT, _pinned_dinov2_models_dir, _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]


def comparison_image(background, foreground):
    image = Image.new("RGB", (92, 65), background)
    ImageDraw.Draw(image).polygon([(12, 44), (45, 13), (77, 39), (49, 58)], fill=foreground)
    data = BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def test_real_dino_saved_reference_pack_and_native_folder_search(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before running the browser test")
    from playwright.sync_api import expect, sync_playwright

    models_dir = _pinned_dinov2_models_dir(tmp_path)
    monkeypatch.setenv("LV_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("NATIVEAPP_APP_ID", "visuallatent")

    defect_folder = tmp_path / "private-folder"
    defect_folder.mkdir()
    defect = defect_folder / "瑕疵樣本.png"
    defect.write_bytes(comparison_image("#373b55", "#c64854"))
    before = hashlib.sha256(defect.read_bytes()).hexdigest()

    def resolve(grant_id, app_id):
        assert (grant_id, app_id) == ("granted-defect", "visuallatent")
        return defect_folder.resolve()

    monkeypatch.setattr(react_web_shell, "_resolve_nativeapp_folder_grant", resolve)
    store = FalsePositiveCaseStore()
    source = store.ingest(comparison_image("#caaf45", "#2c8987"), "報案原圖.png", "original")
    case = store.create(source, "在案件重用對照來源")
    item = store.add_region(case, source["id"], [.2, .15, .8, .85], "篩檢區域")
    case = store.save(case)
    other = store.create(source, "其他案件")

    server, thread, url = _start_api(create_app(model_catalog=lambda: []))
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            page.add_init_script("""window.cimHost = {
                chooseFile: async () => ({ grant_id: "granted-defect", display_name: "瑕疵樣本資料夾" })
            };""")
            uploads = f"{url}/api/v1/fp-reference-datasets/previews"
            preview = page.request.post(uploads, multipart={"files": {
                "name": "正常樣本.png", "mimeType": "image/png",
                "buffer": comparison_image("#bbab43", "#32939d"),
            }})
            assert preview.ok, preview.text()
            dataset = page.request.post(f"{uploads}/{preview.json()['preview_id']}", data={"name": "已保存正常樣本"})
            assert dataset.ok, dataset.text()
            dataset_id = dataset.json()["id"]
            path = f"{url}/api/v1/fp-cases/{case['id']}"
            search_path = path + "/searches"
            search_request = {
                "expected_revision": case["revision"], "item_id": item["id"],
                "normal_dataset_id": dataset_id, "defect_folder": str(defect_folder),
                "include_history": False, "background": True,
            }
            rejected = page.request.post(search_path, data=search_request)
            assert rejected.status == 403 and rejected.json()["code"] == "FOLDER_GRANT_REQUIRED"
            mismatched = page.request.post(search_path, data={
                **search_request, "defect_folder": "@nativeapp-folder:another-folder",
                "defect_folder_grant_id": "granted-defect",
            })
            assert mismatched.status == 403 and mismatched.json()["code"] == "FOLDER_GRANT_MISMATCH"
            assert store.load(case["id"])["searches"] == []

            query = urlencode({"inv_case": case["id"], "inv_item": item["id"]})
            page.goto(f"{url}/?{query}")
            page.get_by_role("combobox", name="正常對照資料集").select_option(dataset_id)
            page.get_by_role("button", name="選擇真瑕疵對照資料夾").click()
            expect(page.get_by_role("textbox", name="真瑕疵對照資料夾（可留空）")).to_have_value("瑕疵樣本資料夾")
            page.get_by_role("combobox", name="對照圖片比對範圍").select_option("same_roi")
            page.get_by_role("checkbox", name="包含已覆核歷史案件").uncheck()
            with page.expect_response(lambda response: response.url == search_path) as queued:
                page.get_by_role("button", name="找對照案例").click()
            response = queued.value
            assert response.status == 202, response.text()
            payload = response.request.post_data_json
            assert payload["defect_folder"] == "@nativeapp-folder:granted-defect"
            assert payload["defect_folder_grant_id"] == "granted-defect"
            job_area = page.get_by_test_id("fp-comparison-job")
            job_id = response.json()["job"]["id"]
            other_path = f"{url}/api/v1/fp-cases/{other['id']}/comparison-jobs/{job_id}"
            assert page.request.get(other_path).status == 404
            page.get_by_role("button", name="取消搜尋").click()
            expect(job_area).to_contain_text("已取消搜尋")
            assert store.load(case["id"])["searches"] == []
            with page.expect_response(lambda response: response.url.endswith(f"{job_id}/retry")) as retried:
                page.get_by_role("button", name="重試搜尋").click()
            assert retried.value.status == 202
            retry_id = retried.value.json()["id"]
            assert retry_id != job_id
            expect(job_area).to_contain_text("對照搜尋已保存", timeout=120_000)
            normal = page.get_by_test_id("fp-search-normal")
            expect(normal).to_contain_text("正常樣本.png")
            expect(normal).to_contain_text("來源資料集 已保存正常樣本")
            expect(page.get_by_test_id("fp-search-defect")).to_contain_text("瑕疵樣本.png")
            selected_search = store.load(case["id"])["searches"][0]
            assert selected_search["query_roi"] == item["roi"]
            assert selected_search["recipe"]["model"] == "dinov2_vits14"
            assert selected_search["recipe"]["checkpoint_sha256"] == "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
            assert selected_search["groups"]["normal"][0]["dataset_id"] == dataset_id
            assert selected_search["groups"]["normal"][0]["label_status"] == "supplied_dataset_label"
            assert selected_search["groups"]["defect"][0]["sha256"] == before
            repeated = page.request.post(f"{path}/comparison-jobs/{retry_id}/result")
            assert repeated.ok and repeated.json()["search_id"] == selected_search["id"]
            assert len(store.load(case["id"])["searches"]) == 1
            cancelled = page.request.get(f"{path}/comparison-jobs/{job_id}")
            assert cancelled.ok and cancelled.json()["state"] == "cancelled"
            page.reload()
            expect(page.get_by_test_id("fp-search-normal")).to_contain_text("來源資料集 已保存正常樣本")
            expect(page.get_by_text("搜尋設定", exact=True)).to_be_visible()
            expect(page.get_by_role("combobox", name="正常對照資料集")).to_have_count(0)
            page.get_by_text("搜尋設定", exact=True).click()
            expect(page.get_by_role("combobox", name="正常對照資料集")).to_be_visible()
            assert str(defect_folder) not in page.request.get(path).text()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert hashlib.sha256(defect.read_bytes()).hexdigest() == before

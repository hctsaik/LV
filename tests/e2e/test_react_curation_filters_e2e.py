"""Verify the cart and inline Anomaly ZIP keep their respective export scopes."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from react_web_shell import create_app
from .test_react_web_shell_e2e import _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]
ROOT = Path(__file__).resolve().parents[2]


def _archive_contents(content: bytes) -> tuple[list[dict], dict[str, bytes]]:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))
        images = {name: archive.read(name) for name in archive.namelist() if name.startswith("images/")}
    return rows, images


def test_curation_downloads_follow_the_visible_source_and_inline_zip_uses_unique_originals(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the React workspace before running the browser test")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    app = create_app(model_catalog=lambda: [], model_loader=lambda _model: None)
    sources = tmp_path / "sources"
    sources.mkdir()

    def make_image(name: str, size: tuple[int, int], color: tuple[int, int, int]) -> Path:
        path = sources / name
        Image.new("RGB", size, color).save(path)
        return path

    original = make_image("original.png", (36, 28), (221, 27, 47))
    first_crop = make_image("first-crop.png", (12, 10), (225, 30, 50))
    second_crop = make_image("second-crop.png", (11, 14), (79, 23, 41))
    manual = make_image("older-manual.png", (24, 24), (25, 128, 180))

    def snapshot(path: Path, **fields) -> dict:
        return {
            "filename": path.name, "path": str(path), "image_path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "label": "example", "split": "train", "level": "image", "score": None,
            **fields,
        }

    assert app.state.curation_store.add([
        snapshot(first_crop, source="anomaly", image_path=str(original), level="object", obj_index=0),
        snapshot(second_crop, source="anomaly", image_path=str(original), level="object", obj_index=1),
        snapshot(manual),
    ]) == (3, 0)

    server, thread, base_url = _start_api(app)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(accept_downloads=True)
            page.goto(base_url, wait_until="networkidle")
            page.get_by_test_id("open-curation").click()
            selector = page.get_by_role("combobox", name="依來源篩選策展清單")
            rows = page.get_by_test_id("curation-item")
            expect(selector).to_have_value("all")
            expect(rows).to_have_count(3)

            def download(format: str, filename: str) -> bytes:
                with page.expect_download() as pending:
                    page.get_by_test_id(f"curation-export-{format}").click()
                result = pending.value
                assert result.suggested_filename == filename
                return result.path().read_bytes()

            def csv_rows(content: bytes) -> list[dict]:
                return list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))

            all_rows = csv_rows(download("csv", "curation_cart.csv"))
            assert {row["filename"] for row in all_rows} == {first_crop.name, second_crop.name, manual.name}

            selector.select_option("anomaly")
            expect(rows).to_have_count(2)
            crop_names = {first_crop.name, second_crop.name}
            filtered_rows = csv_rows(download("csv", "curation_cart.csv"))
            assert {row["filename"] for row in filtered_rows} == crop_names
            assert {row["source"] for row in filtered_rows} == {"anomaly"}
            expect(page.get_by_role("status").filter(has_text="已匯出")).to_have_text("已匯出 2 筆項目為 CSV。")

            items = json.loads(download("json", "curation_cart.json"))
            assert {item["filename"] for item in items} == crop_names
            assert {item["image_path"] for item in items} == {str(original)}
            manifest, images = _archive_contents(download("zip", "curation_cart_images.zip"))
            assert {row["filename"] for row in manifest} == crop_names
            assert images == {f"images/train/{path.name}": path.read_bytes() for path in (first_crop, second_crop)}

            originals_query = "?source=anomaly&original_images=true"
            count = page.request.get(base_url + "/api/v1/curation/items" + originals_query)
            assert count.ok and count.json()["total"] == 1
            inline = page.request.get(base_url + "/api/v1/curation.zip" + originals_query)
            assert inline.ok
            assert inline.headers["content-disposition"] == 'attachment; filename="anomaly_subset.zip"'
            manifest, images = _archive_contents(inline.body())
            assert [row["filename"] for row in manifest] == [original.name]
            assert images == {f"images/train/{original.name}": original.read_bytes()}

            selector.select_option("manual")
            expect(rows).to_have_count(1)
            assert [row["filename"] for row in csv_rows(download("csv", "curation_cart.csv"))] == [manual.name]
            subset = tmp_path / "subset"
            page.get_by_test_id("curation-subset-destination").fill(str(subset))
            page.get_by_test_id("curation-subset-preview-button").click()
            expect(page.get_by_test_id("curation-subset-preview")).to_contain_text("可用 1 筆 · 不重複 1 張")
            page.get_by_test_id("curation-subset-export-button").click()
            expect(page.get_by_role("status").filter(has_text="已匯出 YOLO 子集")).to_contain_text("共 1 張影像")
            assert [path.read_bytes() for path in subset.rglob(manual.name)] == [manual.read_bytes()]
            rows.get_by_role("button", name=f"從策展清單移除 {manual.name}").click()
            expect(rows).to_have_count(0)
            expect(page.get_by_role("status").filter(has_text="已從策展清單移除")).to_have_text("已從策展清單移除 1 筆。")
            expect(selector).to_have_value("manual")
            expect(selector.locator('option[value="manual"]')).to_have_text("手動選取 (0)")
            for format in ("csv", "json", "zip"):
                expect(page.get_by_test_id(f"curation-export-{format}")).to_be_disabled()
            page.get_by_role("button", name="顯示所有來源").click()
            expect(rows).to_have_count(2)
            expect(page.get_by_test_id("curation-export-zip")).to_be_enabled()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)

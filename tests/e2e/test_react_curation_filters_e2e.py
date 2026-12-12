"""Verify the cart and inline Anomaly ZIP keep their respective export scopes."""
from __future__ import annotations

import csv
import errno
import hashlib
import io
import json
import os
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
            curation_rows = page.get_by_test_id("curation-item")
            expect(curation_rows).to_have_count(3)
            page.get_by_role("button", name="Visualize", exact=True).click()
            page.get_by_role("tab").filter(has_text="匯出清單").click()
            selector = page.get_by_label("策展來源篩選")
            rows = page.locator(".visualize-export-item")
            expect(selector).to_have_value("all")
            expect(rows).to_have_count(3)

            def download(format: str, filename: str) -> bytes:
                with page.expect_download() as pending:
                    page.get_by_role("button", name={"csv": "匯出 CSV", "zip": "匯出 ZIP"}[format]).click()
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
            expect(page.locator(".visualize-export-notice")).to_have_text("已匯出策展清單 CSV。")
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
            page.get_by_test_id("open-curation").click()
            subset = tmp_path / "subset"
            page.get_by_test_id("curation-subset-destination").fill(str(subset))
            page.get_by_test_id("curation-subset-preview-button").click()
            expect(page.get_by_test_id("curation-subset-preview")).to_contain_text("可用 1 筆 · 不重複 1 張")
            page.get_by_test_id("curation-subset-export-button").click()
            expect(page.get_by_role("status").filter(has_text="已匯出 YOLO 子集")).to_contain_text("共 1 張影像")
            assert [path.read_bytes() for path in subset.rglob(manual.name)] == [manual.read_bytes()]

            warning_subset = tmp_path / "warning-subset"
            denied_subset = tmp_path / "denied-subset"
            warning_subset.mkdir()
            denied_subset.mkdir()
            label_path = tmp_path / "labels" / f"{manual.stem}.txt"
            label_path.parent.mkdir()
            label_bytes = f"{tmp_path / 'private-annotation-value'}\n".encode()
            label_path.write_bytes(label_bytes)
            monkeypatch.setenv("NATIVEAPP_APP_ID", "visuallatent")
            grants = {"hostgrant_warning": warning_subset, "hostgrant_denied": denied_subset}
            monkeypatch.setattr(
                "react_web_shell._resolve_nativeapp_folder_grant", lambda grant, _app: grants[grant].resolve(),
            )
            page.evaluate("""() => {
                const grants = [
                    { grant_id: 'hostgrant_warning', display_name: 'Warning output' },
                    { grant_id: 'hostgrant_denied', display_name: 'Denied output' },
                ];
                window.cimHost = { chooseFile: async () => grants.shift() };
            }""")

            def export_managed_subset(display_name: str):
                page.get_by_test_id("curation-subset-choose-folder").click()
                expect(page.get_by_test_id("curation-subset-destination")).to_have_value(display_name)
                page.get_by_test_id("curation-subset-preview-button").click()
                with page.expect_response(lambda response: response.url.endswith("/curation/subset/export") and response.ok) as export:
                    page.get_by_test_id("curation-subset-export-button").click()
                assert str(tmp_path) not in export.value.text()
                return export.value.json()

            warning_report = export_managed_subset("Warning output")
            assert warning_report["exported"] == 1
            assert warning_report["issues"] == [{
                "severity": "warning", "code": "label-parse", "filename": label_path.name, "line": 1,
            }]
            details = page.get_by_test_id("curation-subset-issues")
            warning = details.get_by_text("YOLO 標註列格式有誤，該列已略過。", exact=False)
            expect(warning).to_be_hidden()
            details.get_by_text("查看匯出問題（1）", exact=True).click()
            expect(warning).to_be_visible()
            expect(warning).to_contain_text(f"{label_path.name} · 第 1 列")
            expect(details).not_to_contain_text(str(tmp_path))

            # Exercise one scoped OS error through the real exporter regardless of host symlink policy.
            real_symlink = os.symlink

            def deny_export_link(src, dst, *args, **kwargs):
                if Path(dst).is_relative_to(denied_subset):
                    raise PermissionError(errno.EACCES, "Permission denied", str(src), None, str(dst))
                return real_symlink(src, dst, *args, **kwargs)

            monkeypatch.setattr("export_subset.os.symlink", deny_export_link)
            page.get_by_label("子集的影像輸出方式").select_option("symlink")
            denied_report = export_managed_subset("Denied output")
            assert denied_report["exported"] == 0
            assert denied_report["issues"] == [{
                "severity": "error", "code": "symlink-permission", "filename": manual.name,
            }]
            details.get_by_text("查看匯出問題（1）", exact=True).click()
            expect(details.get_by_text("沒有權限建立符號連結。請改用複製影像。", exact=False)).to_be_visible()
            page.get_by_label("介面語言").select_option("en")
            expect(details.get_by_text("Permission denied when creating the symlink.", exact=False)).to_be_visible()
            page.get_by_label("Interface language").select_option("zh-Hant")
            assert label_path.read_bytes() == label_bytes

            page.get_by_role("button", name="Visualize", exact=True).click()
            page.get_by_role("tab").filter(has_text="匯出清單").click()
            selector = page.get_by_label("策展來源篩選")
            rows = page.locator(".visualize-export-item")
            rows.get_by_role("button", name="移除").click()
            expect(rows).to_have_count(0)
            expect(page.locator(".visualize-export-notice")).to_have_text("已從策展清單移除 1 筆。")
            for label in ("匯出 CSV", "匯出 ZIP"):
                expect(page.get_by_role("button", name=label)).to_be_disabled()
            selector.select_option("all")
            expect(rows).to_have_count(2)
            expect(page.get_by_role("button", name="匯出 ZIP")).to_be_enabled()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)

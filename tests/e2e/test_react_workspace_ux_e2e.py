"""Browser checks of task navigation, sample analysis and worker recovery."""

import re
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from react_web_shell import create_app
from .test_react_web_shell_e2e import _start_api, _worker_fixture_model


pytestmark = pytest.mark.e2e
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def base_url(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the LV React frontend first")
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "inbox"))
    server, thread, url = _start_api(create_app(
        model_catalog=lambda: ["fixture-model"], model_loader=_worker_fixture_model,
    ))
    try:
        yield url
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.mark.react_default_locale
def test_traditional_chinese_tool_map_and_direct_labeling_feedback(base_url):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 390, "height": 900})
        page.goto(base_url)
        expect(page.locator("html")).to_have_attribute("lang", "zh-Hant")
        expect(page.get_by_test_id("analysis-mode")).to_have_value("detector")
        expect(page.get_by_test_id("detector-unit")).to_have_value("object")
        nav = page.get_by_role("navigation", name="LV 工具")
        expect(nav.get_by_role("button", name="完整度熱力圖", exact=True)).to_be_visible()
        nav.get_by_role("button", name="功能地圖", exact=True).click()
        expect(nav.get_by_test_id("open-anomaly-bank")).to_contain_text("瑕疵偵測")
        expect(nav.get_by_test_id("open-fewshot-samples")).to_contain_text("以樣搜樣")
        expect(nav.get_by_test_id("open-groupdiff")).to_contain_text("差異探索")
        # LV-WEB-10-HIDDEN-01 applies to the primary toolbar and expanded tool map.
        retired_tools = re.compile("組考卷|灰帶覆核")
        expect(nav.get_by_role("button", name=retired_tools)).to_have_count(0)
        expect(nav.get_by_role("link", name=retired_tools)).to_have_count(0)
        page.keyboard.press("Escape")
        nav.get_by_test_id("open-labeling-feedback").click()
        expect(page.get_by_role("heading", name="標註回饋", exact=True)).to_be_focused()
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.get_by_role("combobox", name="介面語言").select_option("en")
        expect(page.get_by_role("heading", name="Labeling feedback", exact=True)).to_be_visible()
        page.reload()
        expect(page.locator("html")).to_have_attribute("lang", "en")
        english_nav = page.get_by_role("navigation", name="LV tools")
        expect(english_nav).to_be_visible()
        english_nav.get_by_role("button", name="More tools", exact=True).click()
        expect(english_nav.get_by_test_id("open-groupdiff")).to_be_visible()
        retired_tools_english = re.compile(r"quiz|gr[ae]y[ -]zone", re.IGNORECASE)
        expect(english_nav.get_by_role("button", name=retired_tools_english)).to_have_count(0)
        expect(english_nav.get_by_role("link", name=retired_tools_english)).to_have_count(0)
        browser.close()


@pytest.mark.parametrize("width", [1440, 768, 390])
def test_workspace_tasks_are_visible_and_keyboard_operable(base_url, width):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": width, "height": 900})
        page.goto(base_url)
        navigation = page.get_by_role("navigation", name="LV tools")
        page.keyboard.press("Tab")
        skip = page.get_by_role("link", name="Skip to workspace")
        expect(skip).to_be_focused()
        skip.press("Enter")
        expect(page.locator("#lv-workspace-content")).to_be_focused()
        expect(navigation.get_by_role("button", name="Visualize", exact=True)).to_have_attribute("aria-current", "page")
        for task in ("Compare", "Coverage", "More tools", "Curation"):
            expect(navigation.get_by_role("button", name=task, exact=task != "Curation")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        assert page.evaluate("""() => {
          const status = document.querySelector('.workspace-worker').getBoundingClientRect();
          return [...document.querySelectorAll('.workspace-navigation > button, .workspace-more > button')].every(button => {
            const box = button.getBoundingClientRect();
            return status.right <= box.left || status.left >= box.right || status.bottom <= box.top || status.top >= box.bottom;
          });
        }""")
        if width <= 768:
            expect(page.get_by_role("heading", name="Visualize embeddings")).to_be_in_viewport()
            expect(page.get_by_role("textbox", name="Image folder", exact=True)).not_to_be_visible()
            page.get_by_role("button", name="Add image folder", exact=True).click()
            expect(page.get_by_role("textbox", name="Image folder", exact=True)).to_be_focused()
            page.get_by_role("button", name="Hide run setup").click()

        more = navigation.get_by_role("button", name=re.compile(r"^More tools"))
        more.focus()
        more.press("Enter")
        expect(more).to_have_attribute("aria-expanded", "true")
        expect(navigation.get_by_text("Locate changes within aligned images.")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.keyboard.press("Escape")
        expect(more).to_be_focused()
        expect(more).to_have_attribute("aria-expanded", "false")

        more.press("Space")
        differences = navigation.get_by_test_id("open-groupdiff")
        differences.focus()
        differences.press("Enter")
        expect(more).to_have_accessible_name("More tools: Image differences")
        expect(more).to_have_attribute("aria-expanded", "false")
        expect(page.get_by_test_id("groupdiff-run")).to_be_visible()
        browser.close()


@pytest.mark.react_default_locale
def test_folder_picker_failure_cancel_and_retry_follow_the_interface_language(base_url):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.add_init_script("""(() => {
            let calls = 0;
            window.cimHost = { chooseFile: async () => {
                calls += 1;
                if (calls === 1) return { canceled: true, code: 'FOLDER_GRANT_REJECTED', error: 'NativeApp rejected the permission.' };
                if (calls === 2) return { canceled: true };
                if (calls === 3) return { grant_id: 'qa-live-folder', display_name: '已授權資料集' };
                throw new Error('choose_folder requires the requesting App ID and instance ID');
            } };
        })()""")
        page.goto(base_url)
        pick = page.get_by_role("button", name="從裝置選擇資料夾", exact=True)
        folders = page.get_by_role("list", name="已加入的資料夾")

        pick.click()
        expect(page.get_by_role("alert")).to_have_text("NativeApp 無法驗證此資料夾的授權。請用「從裝置選擇資料夾」重新選取。")
        expect(folders).to_have_count(0)
        pick.click()
        expect(page.get_by_role("alert")).to_have_count(0)
        expect(folders).to_have_count(0)
        pick.click()
        expect(folders).to_contain_text("已授權資料集")
        expect(page.get_by_role("alert")).to_have_count(0)

        page.get_by_role("button", name="資料分布比較", exact=True).click()
        page.get_by_role("button", name="從裝置選擇資料夾 A", exact=True).click()
        expect(page.get_by_role("alert")).to_have_text("NativeApp 無法授權這個資料夾，請重新選取。")
        page.get_by_role("combobox", name="介面語言").select_option("en")
        page.get_by_role("button", name="Choose Folder A from device", exact=True).click()
        expect(page.get_by_role("alert")).to_have_text("NativeApp could not authorize the folder. Try selecting it again.")
        browser.close()


def test_offline_sample_and_worker_retry_preserve_setup(base_url):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.route("**/api/v1/health", lambda route: route.fulfill(status=503, json={"message": "Fixture offline"}))
        page.goto(base_url)
        expect(page.get_by_text("Local worker offline", exact=True)).to_be_visible()
        expect(page.get_by_role("button", name="Run analysis")).to_be_disabled()

        page.get_by_role("button", name="Add image folder", exact=True).click()
        folder = page.get_by_role("textbox", name="Image folder", exact=True)
        expect(folder).to_be_focused()
        folder.fill("/fixture/local-images")
        folder.press("Enter")
        expect(page.get_by_role("list", name="Selected folders")).to_contain_text("local-images")
        expect(page.get_by_role("button", name="Choose folder from device")).to_have_count(0)

        requests = []
        page.on("request", lambda request: requests.append(request.url) if "/api/" in request.url else None)
        sample = page.get_by_role("button", name="Explore sample", exact=True)
        sample.click()
        expect(page.get_by_role("heading", name="Sample embeddings")).to_be_focused()
        page.get_by_role("button", name="Scratch", exact=True).click()
        example = page.get_by_test_id("visualize-example")
        expect(example.get_by_role("button", name=re.compile("Scratch sample"))).to_have_count(12)
        marker = example.get_by_role("button", name="Scratch sample 13, test")
        marker.focus()
        marker.press("Enter")
        expect(marker).to_have_attribute("aria-pressed", "true")
        expect(example.get_by_role("region", name="Sample point details")).to_contain_text("Sample 13")
        page.get_by_role("button", name="Close sample").click()
        expect(sample).to_be_focused()
        assert requests == []

        page.unroute("**/api/v1/health")
        page.get_by_role("button", name="Retry", exact=True).click()
        expect(page.get_by_text("Local worker connected", exact=True)).to_be_visible()
        expect(page.get_by_role("button", name="Run analysis")).to_be_enabled()
        expect(page.get_by_role("list", name="Selected folders")).to_contain_text("local-images")
        browser.close()


@pytest.mark.parametrize("terminal_state", ["failed", "cancelled"])
def test_desktop_setup_collapses_when_accepted_and_reopens_after_failure_or_cancel(base_url, terminal_state):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        job_id = "setup-collapse-fixture"
        create_url = "**/api/v1/visualize/jobs"
        job_url = f"**/api/v1/jobs/{job_id}"
        pending_creates = []
        pending_polls = []

        def handle_job(route):
            if route.request.method == "DELETE":
                route.fulfill(json={"job_id": job_id, "state": "cancelling"})
            else:
                pending_polls.append(route)

        page.route(create_url, lambda route: pending_creates.append(route))
        page.route(job_url, handle_job)
        page.goto(base_url)

        setup = page.locator("#visualize-setup")
        hide_setup = page.get_by_role("button", name="Hide run setup", exact=True)
        show_setup = page.get_by_role("button", name="Show run setup", exact=True)
        expect(setup).to_be_visible()
        expect(hide_setup).to_have_attribute("aria-expanded", "true")
        page.get_by_test_id("projection-sumap").uncheck()
        page.get_by_test_id("projection-pca").check()
        folder = page.get_by_role("textbox", name="Image folder", exact=True)
        folder.fill("/fixture/local-images")
        folder.press("Enter")

        canvas = page.locator(".visualize-workspace .results-area")
        open_width = canvas.bounding_box()["width"]
        hide_setup.click()
        expect(setup).to_be_hidden()
        expect(show_setup).to_have_attribute("aria-expanded", "false")
        assert canvas.bounding_box()["width"] > open_width + 100

        navigation = page.get_by_role("navigation", name="LV tools")
        navigation.get_by_role("button", name="Compare", exact=True).click()
        navigation.get_by_role("button", name="Visualize", exact=True).click()
        expect(setup).to_be_visible()
        expect(page.get_by_test_id("projection-pca")).to_be_checked()
        expect(page.get_by_role("list", name="Selected folders")).to_contain_text("local-images")

        run = page.get_by_role("button", name="Run analysis", exact=True)
        with page.expect_request(create_url):
            run.click()
        language = page.get_by_role("combobox", name="Interface language")
        language.focus()
        with page.expect_request(job_url):
            pending_creates.pop().fulfill(status=202, json={"job_id": job_id, "state": "queued"})
        expect(setup).to_be_hidden()
        expect(show_setup).to_be_visible()
        page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
        expect(language).to_be_focused()
        expect(page.get_by_test_id("job-status")).to_be_visible()
        assert len(pending_polls) == 1

        if terminal_state == "cancelled":
            with page.expect_response(lambda response: response.request.method == "DELETE"):
                page.get_by_role("button", name="Cancel analysis", exact=True).click()
            expect(page.get_by_test_id("job-status")).to_contain_text("Cancellation requested")
        error = {"message": "Fixture analysis failed after acceptance"} if terminal_state == "failed" else None
        pending_polls.pop().fulfill(json={
            "job_id": job_id, "state": terminal_state, "phase": terminal_state,
            "done": 0, "total": 1, "percent": 0, "message": terminal_state,
            "run_id": None, "error": error, "can_cancel": False,
        })

        expect(setup).to_be_visible()
        expect(hide_setup).to_have_attribute("aria-expanded", "true")
        expect(run).to_be_enabled()
        expect(page.get_by_test_id("projection-pca")).to_be_checked()
        expect(page.get_by_role("list", name="Selected folders")).to_contain_text("local-images")
        if error:
            expect(page.get_by_text(error["message"], exact=True)).to_be_visible()
        else:
            expect(page.get_by_test_id("job-status")).to_contain_text("Cancelled")
        browser.close()


def test_previous_result_survives_failed_run_and_source_image_can_be_inspected(base_url, tmp_path):
    image_dir = tmp_path / "train" / "surface"
    image_dir.mkdir(parents=True)
    for index, color in enumerate(((45, 80, 145), (164, 70, 80), (212, 153, 24))):
        Image.new("RGB", (80, 65), color).save(image_dir / f"part-{index}.png")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto(base_url)
        page.get_by_test_id("projection-sumap").uncheck()
        page.get_by_test_id("projection-pca").check()
        page.get_by_role("textbox", name="Image folder", exact=True).fill(str(image_dir.parent))
        run_button = page.get_by_role("button", name="Run analysis")
        run_button.click()
        expect(page.get_by_test_id("job-status")).to_contain_text("Completed")
        expect(page.locator("#visualize-setup")).to_be_hidden()
        points = page.get_by_test_id("embedding-point")
        expect(points).to_have_count(3)
        points.first.focus()
        points.first.press("Enter")
        current_filename = page.get_by_test_id("selected-image-name").inner_text()
        journal = page.get_by_test_id("curation-journal")
        journal.get_by_text("Curation journal", exact=True).click()
        journal.get_by_label("Reason for this selection").fill("Recheck first image")
        journal.get_by_test_id("curation-journal-save").click()
        expect(journal.get_by_text("Recheck first image", exact=False)).to_be_visible()
        page.get_by_role("button", name="Clear selection", exact=True).click()
        journal.get_by_test_id("curation-journal-reselect").click()
        expect(page.get_by_test_id("selected-image-name")).to_have_text(current_filename)
        journal.get_by_text("Curation journal", exact=True).click()
        preview = page.get_by_role("button", name="Open full-size image")
        preview.click()
        source = page.get_by_role("dialog", name=current_filename)
        expect(source.get_by_text("80 × 65 px")).to_be_visible()
        zoom = source.get_by_role("button", name="100%")
        zoom.click()
        expect(zoom).to_have_attribute("aria-pressed", "true")
        page.keyboard.press("Escape")
        expect(source).not_to_be_visible()
        expect(preview).to_be_focused()

        page.get_by_role("button", name="Show run setup", exact=True).click()
        page.get_by_test_id("projection-tsne").check()
        expect(page.get_by_text("Setup changed · rerun to update", exact=True)).to_be_visible()
        expect(points).to_have_count(3)
        page.route("**/api/v1/visualize/jobs", lambda route: route.fulfill(status=422, json={"message": "Fixture run failed"}))
        run_button.click()
        expect(page.get_by_text("Fixture run failed", exact=True)).to_be_visible()
        expect(page.locator("#visualize-setup")).to_be_visible()
        expect(page.get_by_text("Previous result", exact=True)).to_be_visible()
        expect(points).to_have_count(3)
        expect(page.get_by_test_id("selected-image-name")).to_have_text(current_filename)
        expect(page.get_by_test_id("selection-count")).to_have_text("1 selected")

        page.get_by_test_id("dimension-3d").click()
        chart = page.get_by_test_id("embedding-plot-3d")
        expect(chart.get_by_role("button", name="Orbital rotation", exact=True)).to_have_count(1)
        expect(chart.get_by_role("button", name="Share chart...", exact=True)).to_have_count(0)
        camera = chart.get_by_role("group", name="3D camera views")
        top_view = camera.get_by_role("button", name="View C1 and C2")
        expect(top_view).to_be_enabled()
        top_view.focus()
        page.keyboard.press("Enter")
        expect(camera.get_by_role("status")).to_have_text("XY shown")
        plot_query = "[data-testid='embedding-plot-3d'] .js-plotly-plot"
        page.wait_for_function("selector => document.querySelector(selector)?.layout.scene.camera.eye.z === 2.6", arg=plot_query)

        keyboard_points = chart.get_by_role("group", name="Keyboard point selection")
        current_point = keyboard_points.locator("button[tabindex='0']")
        current_point.focus()
        page.keyboard.press("ArrowRight")
        expect(current_point).to_be_focused()
        expect(current_point).to_have_accessible_name(re.compile(r"point 2 of 3$"))
        page.keyboard.press("Space")
        expect(current_point).to_have_attribute("aria-pressed", "true")
        assert page.locator(plot_query).evaluate("plot => plot.layout.scene.camera.eye.z") == 2.6

        perspective = camera.get_by_role("button", name="Reset to perspective view")
        perspective.focus()
        page.keyboard.press("Enter")
        expect(camera.get_by_role("status")).to_have_text("Perspective shown")
        page.wait_for_function("selector => document.querySelector(selector)?.layout.scene.camera.eye.z === 1.85", arg=plot_query)

        plot = page.locator(plot_query)
        plot.scroll_into_view_if_needed()
        bounds = plot.bounding_box()
        assert bounds is not None
        page.mouse.move(bounds["x"] + bounds["width"] / 2, bounds["y"] + bounds["height"] / 2)
        page.mouse.down()
        page.mouse.move(bounds["x"] + bounds["width"] / 2 + 45, bounds["y"] + bounds["height"] / 2 + 20, steps=10)
        page.mouse.up()
        page.wait_for_function("selector => Math.abs(document.querySelector(selector)._fullLayout.scene.camera.eye.x - 1.85) > 0.01", arg=plot_query)
        rotated = plot.evaluate("element => JSON.stringify(element._fullLayout.scene.camera)")
        initial_width = plot.evaluate("element => element._fullLayout.width")
        chart.evaluate("element => { element.style.width = '70%'; }")
        page.wait_for_function("([selector, width]) => document.querySelector(selector)._fullLayout.width < width * 0.9", arg=[plot_query, initial_width])
        assert plot.evaluate("element => JSON.stringify(element._fullLayout.scene.camera)") == rotated
        chart.evaluate("element => { element.style.width = ''; }")
        page.wait_for_function("([selector, width]) => document.querySelector(selector)._fullLayout.width >= width - 1", arg=[plot_query, initial_width])
        assert plot.evaluate("element => JSON.stringify(element._fullLayout.scene.camera)") == rotated

        page.get_by_label("Interface language").select_option("zh-Hant")
        expect(chart.get_by_role("button", name="環繞旋轉", exact=True)).to_have_count(1)
        localized_points = chart.get_by_role("group", name="以鍵盤選取資料點")
        localized_point = localized_points.locator("button[tabindex='0']")
        expect(localized_point).to_have_accessible_name(re.compile(r"^選取 part-\d+\.png，資料集 · 類別 surface · 資料分割 train，第 2／3 點$"))
        expect(localized_point).to_have_attribute("aria-pressed", "true")
        localized_point.press("End")
        expect(localized_point).to_be_focused()
        expect(localized_point).to_have_accessible_name(re.compile(r"第 3／3 點$"))

        page.get_by_test_id("dimension-2d").click()
        localized_marker = page.locator("svg.visualize-scatter").get_by_test_id("embedding-point").first
        expect(localized_marker).to_have_accessible_name("選取 part-0.png，類別 surface，資料分割 train")
        expect(localized_marker.locator("title")).to_contain_text("資料分割：train")
        expect(page.locator("svg.visualize-scatter").locator(".visualize-axis-title")).to_have_text(["投影分量 1", "投影分量 2"])

        page.get_by_role("button", name="清除選取", exact=True).click()
        ranked_index = 0
        ranked_thumbnail = page.locator(f'[data-testid="default-ranking-thumbnail"][data-index="{ranked_index}"]')
        ranked_thumbnail.click()
        page.get_by_test_id("dimension-3d").click()
        page.wait_for_function("""([selector, index]) => document.querySelector(selector)?.data
            ?.some(trace => trace.marker?.symbol === 'circle-open' && trace.customdata?.[0]?.[0] === index)""",
            arg=[plot_query, ranked_index])
        expect(page.get_by_test_id("selection-count")).to_have_text("已選 0 筆")

        unavailable_index = 2  # Its thumbnail was visible, but its full image has not been opened.
        page.route(f"**/images/{unavailable_index}", lambda route: route.fulfill(status=404))
        chart_plot = page.locator(plot_query)
        chart_plot.evaluate("""(plot, index) => plot.emit('plotly_click', {
            points: [{ curveNumber: 0, customdata: [index] }], event: { shiftKey: false }
        })""", unavailable_index)
        expect(page.get_by_test_id("selection-count")).to_have_text("已選 1 筆")
        expect(page.get_by_test_id("selected-image-name")).to_have_text(f"part-{unavailable_index}.png")
        expect(page.get_by_role("alert").filter(has_text="無法載入這張影像")).to_be_visible()
        expect(page.get_by_test_id("selected-image")).to_be_hidden()
        chart_plot.evaluate("""(plot, index) => plot.emit('plotly_click', {
            points: [{ curveNumber: 0, customdata: [index] }], event: { shiftKey: false }
        })""", ranked_index)
        expect(page.get_by_test_id("selected-image")).to_have_js_property("naturalWidth", 80)
        expect(page.get_by_role("alert").filter(has_text="無法載入這張影像")).to_have_count(0)
        browser.close()


def test_visualize_svg_viewport_zoom_pan_reset_and_box_selection(base_url, tmp_path):
    dataset = tmp_path / "viewport-images"
    labels = [dataset / "type-a", dataset / "type-b"]
    for label in labels:
        label.mkdir(parents=True)
    colors = ((215, 42, 64), (36, 160, 78), (24, 52, 215), (242, 147, 28), (168, 40, 197), (25, 210, 216))
    for index, color in enumerate(colors):
        Image.new("RGB", (52, 42), color).save(labels[index % 2] / f"image-{index}.png")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.goto(base_url)
        page.get_by_test_id("projection-sumap").uncheck()
        page.get_by_test_id("projection-pca").check()
        folder = page.get_by_role("textbox", name="Image folder", exact=True)
        folder.fill(str(dataset))
        folder.press("Enter")
        page.get_by_role("button", name="Run analysis", exact=True).click()

        chart = page.get_by_test_id("embedding-plot")
        plot = chart.locator("svg.visualize-scatter")
        pan = chart.get_by_role("button", name="Pan", exact=True)
        reset = chart.get_by_role("button", name="Reset axes", exact=True)
        selection = page.get_by_test_id("selection-count")
        thumbnail = page.get_by_test_id("selection-thumbnail")
        expect(pan).to_have_attribute("aria-pressed", "true")
        expect(plot.get_by_test_id("embedding-point")).to_have_count(6)
        plot.scroll_into_view_if_needed()

        def positions():
            return plot.evaluate("""svg => Object.fromEntries([...svg.querySelectorAll('[data-index]')].map(marker => {
                const point = new DOMPoint(0, 0).matrixTransform(marker.getScreenCTM());
                return [marker.dataset.index, [point.x, point.y]];
            }))""")

        def drag(start, end):
            page.mouse.move(*start)
            page.mouse.down()
            page.mouse.move(*end, steps=10)
            page.mouse.up()

        def drag_around(point, pixels):
            x, y = point
            drag((x - pixels, y - pixels), (x + pixels, y + pixels))

        initial = positions()
        original = next(iter(initial))
        origin_x, origin_y = initial[original]
        target = max(initial, key=lambda index: (initial[index][0] - origin_x) ** 2 + (initial[index][1] - origin_y) ** 2)
        plot.locator(f'[data-index="{original}"]').click()
        expect(thumbnail).to_have_attribute("data-index", original)
        expect(page.get_by_test_id("selected-image")).to_have_attribute("src", re.compile(f"/images/{original}$"))

        chart.get_by_role("button", name="Zoom to area", exact=True).click()
        plot.scroll_into_view_if_needed()
        drag_around(positions()[target], 20)
        expect(plot.get_by_test_id("embedding-point")).to_have_count(1)
        expect(plot.get_by_test_id("embedding-point")).to_have_attribute("data-index", target)
        expect(selection).to_have_text("1 selected")
        expect(thumbnail).to_have_attribute("data-index", original)

        pan.click()
        plot.scroll_into_view_if_needed()
        x, y = positions()[target]
        drag((x, y), (x + 35, y + 18))
        assert positions()[target] == pytest.approx([x + 35, y + 18], abs=2)
        expect(thumbnail).to_have_attribute("data-index", original)

        box = chart.get_by_role("button", name="Box select", exact=True)
        box.click()
        plot.scroll_into_view_if_needed()
        drag_around(positions()[target], 12)
        expect(thumbnail).to_have_attribute("data-index", target)
        expect(selection).to_have_text("1 selected")
        expect(page.get_by_test_id("selected-image")).to_have_count(0)

        reset.press("Enter")
        expect(plot.get_by_test_id("embedding-point")).to_have_count(6)
        expect(thumbnail).to_have_attribute("data-index", target)
        expect(box).to_have_attribute("aria-pressed", "true")
        plot.scroll_into_view_if_needed()
        drag_around(positions()[original], 10)
        expect(thumbnail).to_have_attribute("data-index", original)
        expect(selection).to_have_text("1 selected")

        chart.get_by_role("button", name="Zoom in", exact=True).press("Enter")
        assert len(positions()) < 6
        chart.get_by_role("button", name="Zoom out", exact=True).press("Enter")
        expect(plot.get_by_test_id("embedding-point")).to_have_count(6)
        expect(thumbnail).to_have_attribute("data-index", original)

        color_by = page.get_by_label("Color embedding by", exact=True)
        color_by.select_option("disagreement")
        expect(box).to_have_attribute("aria-pressed", "true")
        expect(plot.get_by_test_id("embedding-point")).to_have_count(6)
        color_by.select_option("class")
        expect(pan).to_have_attribute("aria-pressed", "true")
        expect(thumbnail).to_have_attribute("data-index", original)
        browser.close()


def test_visualize_uses_webgl_above_legacy_point_threshold(base_url):
    """WebGL point clicks immediately inspect the selected crop and keep stable data IDs."""
    records = [
        {
            "index": index, "filename": f"image-{index}.png",
            "label": "one" if index % 2 else "two", "split": "train",
            "class_id": index % 2, "obj_index": 0, "bbox": [0.5, 0.5, 0.25, 0.25],
            "score": None, "short_px": 16,
        }
        for index in range(2001)
    ]
    points = [dict(record, x=index % 37, y=index // 37, z=0) for index, record in enumerate(records)]
    model, run_id = "fixture-model", "large-run"
    run = {
        "mode": "detector", "unit": "object", "object_policy": {"pad": 0.12, "target_res": 224, "head": "cls"},
        "class_names": ["two", "one"],
        "model_id": model, "models": [model], "method": "pca", "methods": ["pca"],
        "records": records, "points": points, "views": [{"model_id": model, "method": "pca", "points": points}],
        "embedding_shapes": {model: [len(records), 3]}, "embedding_shape": [len(records), 3],
        "embedding_finite": True, "embedding_nonzero": True, "warnings": [],
        "umap_reference": {"enabled": False, "by_model": {}},
    }
    job = {"job_id": "large-job", "state": "completed", "done": len(records), "total": len(records),
           "phase": "completed", "percent": 100, "message": "Completed", "run_id": run_id, "error": None, "can_cancel": False}
    crop = BytesIO()
    Image.new("RGB", (16, 16), (68, 126, 201)).save(crop, "JPEG")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.route("**/api/v1/visualize/jobs", lambda route: route.fulfill(status=202, json={"job_id": "large-job"}))
        page.route("**/api/v1/jobs/large-job", lambda route: route.fulfill(json=job))
        page.route("**/api/v1/runs/large-run", lambda route: route.fulfill(json=run))
        page.route("**/api/v1/runs/large-run/images/*/crop", lambda route: route.fulfill(
            body=crop.getvalue(), content_type="image/jpeg",
        ))
        page.goto(base_url)
        page.get_by_test_id("analysis-mode").select_option("detector")
        page.get_by_test_id("detector-unit").select_option("object")
        page.get_by_test_id("projection-sumap").uncheck()
        page.get_by_test_id("projection-pca").check()
        folder = page.get_by_role("textbox", name="Image folder", exact=True)
        folder.fill("/fixture/large-dataset")
        folder.press("Enter")
        page.get_by_role("button", name="Run analysis", exact=True).click()
        expect(page.get_by_text("WebGL acceleration is active.", exact=False)).to_be_visible()
        page.wait_for_function("document.querySelector('.js-plotly-plot')?.data?.[0]?.type === 'scattergl'")
        plot = page.get_by_test_id("embedding-plot")

        def expect_crop(index: int) -> None:
            expect(page.get_by_test_id("selected-image-name")).to_have_text(f"image-{index}.png")
            expect(page.get_by_test_id("selected-image")).to_have_attribute(
                "src", f"/api/v1/runs/large-run/images/{index}/crop",
            )
            page.wait_for_function("""index => {
                const preview = document.querySelector('[data-testid="selected-image"]');
                return preview?.src.endsWith(`/images/${index}/crop`) && preview.naturalWidth === 16;
            }""", arg=index)

        plot.get_by_test_id("embedding-point").first.press("Enter")
        expect(page.get_by_test_id("selection-count")).to_have_text("1 selected")
        expect_crop(0)
        surface = plot.locator(".js-plotly-plot")
        surface.scroll_into_view_if_needed()

        def wait_for_drag_mode(mode: str) -> None:
            page.wait_for_function(
                """mode => document.querySelector('[data-testid="embedding-plot"] .js-plotly-plot')
                                ?._fullLayout?.dragmode === mode""",
                arg=mode,
            )

        def point_position(index: int):
            surface.scroll_into_view_if_needed()
            return surface.evaluate("""(chart, index) => {
                const box = chart.getBoundingClientRect();
                const { xaxis, yaxis } = chart._fullLayout;
                const [series] = chart.data;
                return [box.left + xaxis._offset + xaxis.l2p(series.x[index]),
                        box.top + yaxis._offset + yaxis.l2p(series.y[index])];
            }""", index)

        def click_point(index: int, *, shift: bool = False) -> None:
            x, y = point_position(index)
            page.mouse.move(x, y)
            expect(surface.locator(".hoverlayer")).to_contain_text(f"image-{index}.png")
            if shift:
                page.keyboard.down("Shift")
            page.mouse.click(x, y)
            if shift:
                page.keyboard.up("Shift")

        def select_area(first: int, columns: int, rows: int, *, lasso: bool = False) -> None:
            wait_for_drag_mode("lasso" if lasso else "select")
            expected = {first + column + 37 * row for row in range(rows) for column in range(columns)}
            top_left = point_position(first)
            bottom_right = point_position(max(expected))
            next_column = point_position(first + 1)
            next_row = point_position(first + 37)
            gap_x = abs(next_column[0] - top_left[0]) / 3
            gap_y = abs(next_row[1] - top_left[1]) / 3
            left = min(top_left[0], bottom_right[0]) - gap_x
            right = max(top_left[0], bottom_right[0]) + gap_x
            top = min(top_left[1], bottom_right[1]) - gap_y
            bottom = max(top_left[1], bottom_right[1]) + gap_y
            page.mouse.move(left, top)
            page.mouse.down()
            if lasso:
                for x, y in ((right, top), (right, bottom), (left, bottom), (left, top)):
                    page.mouse.move(x, y, steps=5)
            else:
                page.mouse.move(right, bottom, steps=8)
            page.mouse.up()
            gallery = page.locator(".detail-card").get_by_test_id("selection-gallery").get_by_test_id("selection-thumbnail")
            expect(gallery).to_have_count(len(expected))
            assert set(gallery.evaluate_all("items => items.map(item => Number(item.dataset.index))")) == expected
            expect(page.get_by_test_id("selected-image")).to_have_count(0)

        click_point(784)
        expect(page.get_by_test_id("selection-count")).to_have_text("1 selected")
        expect_crop(784)
        page.get_by_role("button", name="Close image inspection", exact=True).click()
        expect(page.get_by_test_id("selected-image")).to_have_count(0)
        click_point(784)
        expect(page.get_by_test_id("selection-count")).to_have_text("1 selected")
        expect_crop(784)
        click_point(1011, shift=True)
        expect(page.get_by_test_id("selection-count")).to_have_text("2 selected")
        expect_crop(1011)
        click_point(1011, shift=True)
        expect(page.get_by_test_id("selection-count")).to_have_text("1 selected")
        expect_crop(784)

        plot.get_by_test_id("embedding-selection-mode-box").click()
        select_area(784, 3, 6)
        clear_selection = page.get_by_role("button", name="Clear selection", exact=True)
        clear_selection.click()
        expect(page.get_by_test_id("selection-count")).to_have_text("0 selected")
        expect(surface.locator(".selectionlayer path")).to_have_count(0)
        assert not surface.evaluate("plot => plot.layout.selections?.length")
        plot.get_by_role("group", name="2D selection mode").get_by_role("button", name="Pan", exact=True).click()
        wait_for_drag_mode("pan")
        click_point(784)
        expect_crop(784)

        lasso = plot.get_by_test_id("embedding-selection-mode-lasso")
        lasso.click()
        select_area(1011, 3, 6, lasso=True)
        surface.locator('[data-attr="dragmode"][data-val="zoom"]').click()
        expect(lasso).to_have_attribute("aria-pressed", "false")
        wait_for_drag_mode("zoom")
        click_point(784)
        expect_crop(784)

        page.get_by_label("Interface language").select_option("zh-Hant")
        expect(surface.locator(".xtitle")).to_have_text("投影分量 1")
        expect(surface.locator(".ytitle")).to_have_text("投影分量 2")
        page.get_by_label("介面語言").select_option("en")
        page.get_by_label("Filter by class").select_option("two")
        expect(plot.locator("svg.visualize-scatter")).to_be_visible()
        expect(page.get_by_test_id("selection-count")).to_have_text("1 selected")
        expect_crop(784)
        clear_selection.click()
        expect(page.get_by_test_id("selection-count")).to_have_text("0 selected")
        expect(page.get_by_test_id("selected-image")).to_have_count(0)
        browser.close()

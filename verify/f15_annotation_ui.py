"""Drive the real Annotation direct editor for the Viewer 640x480 A/B fixtures.

Pass the Annotation frame or its native file:// parent page. The caller owns
delivery, acknowledgement, closing the window and accepting/rejecting in Viewer.
The returned HTTP receipt is evidence only, never a substitute for that bridge.
"""

import re
from math import isclose
from urllib.parse import urlsplit

from playwright.sync_api import Frame, FrameLocator, Page, expect


def _candidate(request):
    return request.method == "POST" and urlsplit(request.url).path.endswith(
        "/viewer-session/candidate"
    )


def _drag(mouse, start, end):
    mouse.move(*start)
    mouse.down()
    try:
        mouse.move(*end, steps=6)
    finally:
        mouse.up()


def _center(locator):
    expect(locator).to_be_visible(timeout=10000)
    rect = locator.bounding_box()
    if not rect:
        raise AssertionError("Cannot locate Annotation selection handle")
    return rect["x"] + rect["width"] / 2, rect["y"] + rect["height"] / 2


def edit(
    page: Page | Frame | FrameLocator,
    action: str,
    *,
    host_dialogs: bool = False,
    target: tuple[int, int, int, int] = (38, 36, 126, 94),
) -> dict | None:
    """Resize A (optionally to an initial proposal), or draw B then cancel/save."""
    if action not in ("correct", "cancel", "add"):
        raise ValueError(f"Unknown Annotation action {action!r}")
    editor = page
    if isinstance(page, Page) and "#cv-review" not in page.url:
        editor = page.frame_locator('iframe[src*="cv-review"]')
    canvas = editor.get_by_label("圖片與標注框", exact=True)
    window = canvas.page
    send = editor.get_by_role("button", name=re.compile("儲存並返回 Viewer"))
    first = editor.get_by_label("第 1 個框選類別", exact=True)
    expect(canvas).to_be_visible(timeout=30000)
    expect(send).to_be_enabled(timeout=15000)
    expect(canvas).to_have_attribute("width", "640")
    expect(canvas).to_have_attribute("height", "480")
    canvas.scroll_into_view_if_needed()
    bounds = canvas.bounding_box()
    if not bounds:
        raise AssertionError("Annotation canvas is missing")

    def point(x, y):
        return (
            bounds["x"] + bounds["width"] * x / 640,
            bounds["y"] + bounds["height"] * y / 480,
        )

    if action == "correct":
        expect(first).to_have_count(1)
        expect(editor.get_by_label("第 2 個框選類別", exact=True)).to_have_count(0)
        # Drag both handles of the one assigned object, preserving the class.
        left, top, right, bottom = target
        for corner, x, y in (("nw", left, top), ("se", right, bottom)):
            handle = editor.locator(f'[data-handle="{corner}"]')
            start = _center(handle)
            _drag(window.mouse, start, point(x, y))
    else:
        expect(first).to_have_count(0)
        target = (272, 162, 368, 222)
        canvas.press("b")
        _drag(window.mouse, point(*target[:2]), point(*target[2:]))
        expect(first).to_have_count(1)

    if action == "cancel":
        writes = []

        def watch(request):
            if _candidate(request):
                writes.append(request.url)

        def discard(dialog):
            if host_dialogs:
                return
            if dialog.type == "confirm" and "放棄本次未送出" in dialog.message:
                dialog.accept()
            else:
                dialog.dismiss()

        window.on("request", watch)
        window.on("dialog", discard)
        try:
            editor.get_by_role("button", name="取消補標", exact=True).click()
            expect(editor.get_by_text(re.compile("本次補標已取消"))).to_be_visible()
        finally:
            window.remove_listener("dialog", discard)
            window.remove_listener("request", watch)
        if writes:
            raise AssertionError("Annotation submitted a candidate while cancelling")
        return None

    # NativeApp removes the iframe immediately after it acknowledges the
    # return. Read the real service response before forwarding it unchanged.
    receipts = []

    def forward(route):
        result = route.fetch(max_redirects=0)
        if result.status == 200:
            receipts.append(result.json())
        route.fulfill(response=result)

    endpoint = "**/viewer-session/candidate"
    window.route(endpoint, forward)
    try:
        with window.expect_response(
            lambda r: _candidate(r.request), timeout=30000
        ) as saved:
            send.click()
    finally:
        window.unroute(endpoint, forward)
    response = saved.value
    if response.status != 200:
        raise AssertionError(f"Annotation candidate save failed ({response.status})")
    (receipt,) = receipts
    (shape,) = receipt["annotation"]["shapes"]
    if (
        not receipt.get("candidate_id")
        or shape["shape_type"] != "rectangle"
        or shape["label"] != "defect"
    ):
        raise AssertionError("Unexpected Annotation candidate")
    # The rendered canvas can be scaled. Check pointer accuracy in source
    # pixels while retaining the exact, unrounded result received from the app.
    actual = [n for point_pair in shape["points"] for n in point_pair]
    if not all(isclose(a, b, abs_tol=0.5) for a, b in zip(actual, target, strict=True)):
        raise AssertionError(f"Annotation geometry {actual} differs from {target}")
    return receipt

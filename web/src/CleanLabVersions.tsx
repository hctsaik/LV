import { useEffect, useRef, useState } from "react";
import { request } from "./api";
import { useUiLanguage } from "./UiLanguage";

type History = { detector?: boolean; token: string; versions: { id: number; created: string; name: string }[] };
type Box = { class_id: number; xyxy: number[] };
type Selection = {
  format: "lv.selection.v1";
  number: number;
  dataset_id: string;
  revision: string;
  classes: string[];
  items: {
    item_id: string;
    relative: string;
    sha256: string;
    objects: (Box & { object_id: string })[];
  }[];
};
type Decision = {
  item_id: string;
  sha256: string;
  target_id: string | null;
  reviewer: string;
  reason: string;
  status: "accepted" | "cancelled" | "pending" | "rejected";
  box: Box | null;
};
type Review = { format: string; dataset_id: string; revision: string; task_id: string; items: Decision[] };
type Draft = {
  review: Review;
  selection: Selection;
  rows: { item: Decision; relative: string; before?: Box }[];
};

function downloadSelection(data: Selection) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  link.download = `lv-selection-v${data.number}.json`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}

// The preview is bound to the exact downloaded revision. The worker checks it
// again against the files and saved edits when the user confirms.
function preview(selection: Selection, review: Review, invalid: string, mismatch: string): Draft {
  if (
    review?.format !== "lv.review.v1" || typeof review.task_id !== "string" ||
    !Array.isArray(review.items) || !review.items.length
  ) throw new Error(invalid);
  if (review.dataset_id !== selection.dataset_id || review.revision !== selection.revision) {
    throw new Error(mismatch);
  }
  const sources = new Map(selection.items.map((r) => [r.item_id, r]));
  const rows = review.items.map((item) => {
    if (
      !item || typeof item.reviewer !== "string" || typeof item.reason !== "string" ||
      !["accepted", "cancelled", "pending", "rejected"].includes(item.status) ||
      (item.status === "accepted" && !item.box) ||
      (item.box != null && (!Number.isInteger(item.box.class_id) || !selection.classes[item.box.class_id] ||
        !Array.isArray(item.box.xyxy) || item.box.xyxy.length !== 4 || !item.box.xyxy.every(Number.isFinite)))
    ) throw new Error(invalid);
    const source = sources.get(item.item_id);
    const before = source?.objects.find((object) => object.object_id === item.target_id);
    if (!source || source.sha256 !== item.sha256 || (item.target_id !== null && !before)) {
      throw new Error(mismatch);
    }
    return { item, relative: source.relative, before };
  });
  return { selection, review, rows };
}
type Metric = {
  samples: number;
  train?: number;
  test?: number;
  candidates?: number;
  separation?: number;
  accuracy?: number;
  map50?: number;
  prediction_id?: string;
};
type Diff = {
  changes: { relative: string; kinds: string[]; before: unknown; after: unknown }[];
  metrics: Metric[];
  conditions: { model: string; method: string; features?: string }[];
  comparable: boolean;
  map_comparable: boolean;
  reason: string;
};
const percent = (n?: number) => (n === undefined || n === null ? "—" : (100 * n).toFixed(1) + "%");

export default function Versions({
  runId,
  modelId,
  onRestore,
}: {
  runId: string;
  modelId: string;
  onRestore: () => void;
}) {
  const { t } = useUiLanguage();
  const base = "/api/v1/runs/" + encodeURIComponent(runId) + "/cleanlab/versions";
  const [history, show] = useState<History>();
  const [name, setName] = useState("");
  const [a, left] = useState(1),
    [b, right] = useState(1);
  const [diff, compare] = useState<Diff>();
  const [error, fail] = useState("");
  const [draft, setDraft] = useState<Draft>();
  const [message, setMessage] = useState("");
  const file = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false),
    [confirm, ask] = useState(false);
  const active = useRef<AbortController | null>(null);
  useEffect(() => {
    show(undefined);
    setDraft(undefined);
    setMessage("");
    setBusy(false);
    ask(false);
    compare(undefined);
    fail("");
    return () => active.current?.abort();
  }, [base]);
  const [refreshBase, setRefreshBase] = useState("");
  useEffect(() => {
    function refresh(event: Event) {
      const detail = (event as CustomEvent).detail;
      if (detail.runId !== runId) return;
      setMessage(detail.applied
        ? t("Viewer corrections saved", "已自動回讀 Viewer 修正") + " · V" + detail.number
        : t("Viewer progress saved", "已記錄 Viewer 進度，仍有待覆核項目"));
      setRefreshBase(base);
      if (detail.applied) onRestore();
    }
    window.addEventListener("lv-viewer-reviewed", refresh);
    return () => window.removeEventListener("lv-viewer-reviewed", refresh);
  }, [runId, base, onRestore, t]);
  // Refresh after the parent invalidates its caches. Never discard an open
  // review draft, or let a response for a previous analysis replace this list.
  useEffect(() => {
    if (refreshBase !== base || draft || busy) return;
    const controller = new AbortController();
    void request<History>(base, {signal: controller.signal}).then(updated => {
      if (controller.signal.aborted) return;
      show(updated);
      right(updated.versions.length || 1);
      compare(undefined);
      ask(false);
      setRefreshBase("");
    }).catch(() => {
      if (!controller.signal.aborted) {
        fail(t("Reload versions", "請重新讀取版本"));
        setRefreshBase("");
      }
    });
    return () => controller.abort();
  }, [refreshBase, base, draft, busy, t]);
  const kinds: Record<string, string> = {
    added: t("Added", "新增"),
    removed: t("Removed", "移除"),
    geometry: t("Geometry", "移框"),
    label: t("Labels", "標籤"),
    split: t("Split", "分割"),
    box_added: t("Added boxes", "新增框"),
    box_removed: t("Removed boxes", "移除框"),
  };
  const statuses = {
    accepted: t("Accepted", "已接受"),
    cancelled: t("Cancelled", "已取消"),
    pending: t("Pending", "待確認"),
    rejected: t("Rejected", "已退回"),
  };
  function describe(box?: Box | null) {
    return box ? `${draft?.selection.classes[box.class_id]} [${box.xyxy.join(", ")}]` : "—";
  }
  async function run(action: "load" | "save" | "compare" | "restore" | "download" | "preview" | "import", input?: File) {
    if (busy) return;
    const controller = new AbortController();
    active.current = controller;
    const signal = controller.signal;
    setBusy(true);
    ask(false);
    fail("");
    setMessage("");
    compare(undefined);
    try {
      if (action === "download" || action === "preview") {
        const selection = await request<Selection>(base + "/" + a + "/selection", { signal });
        if (signal.aborted) return;
        if (selection.format !== "lv.selection.v1" || selection.number !== a) {
          throw new Error(t("Unsupported selection version.", "不支援此選取清單版本。"));
        }
        if (action === "download") return downloadSelection(selection);
        if (!input) return;
        const invalid = t("Choose a valid lv.review.v1 JSON file.", "請選擇有效的 lv.review.v1 JSON 檔。");
        const raw = await input.text();
        if (signal.aborted) return;
        let review: Review;
        try { review = JSON.parse(raw); } catch { throw new Error(invalid); }
        setDraft(preview(selection, review, invalid, t(
          "The dataset, revision, image or object does not match the selected version.",
          "資料集、修訂、影像或物件與基準版本不符。",
        )));
        return;
      }
      if (action === "import") {
        if (!draft) return;
        const result = await request<{ number: number; applied: boolean }>(base + "/selection", {
          method: "POST", signal, body: JSON.stringify(draft.review),
        });
        if (signal.aborted) return;
        setDraft(undefined);
        setMessage(result.applied
          ? t(`Accepted results are in V${result.number}.`, `已接受的結果可在 V${result.number} 查閱。`)
          : t("Review progress saved. No version created.", "已記錄覆核進度，未建立新版本。"));
        if (result.applied) onRestore();
      }
      if (action === "compare") {
        const result = await request<Diff>(base + "/" + a + "/" + b, { signal });
        if (!signal.aborted) compare(result);
        return;
      }
      const save = action === "save";
      const data = await request<History>(
        base + (action === "restore" ? "/" + a + "/restore" : ""),
        action === "load" || action === "import"
          ? { signal }
          : {
              method: "POST",
              signal,
              body: JSON.stringify({ token: history?.token, ...(save ? { name, model_id: modelId } : {}) }),
            },
      );
      if (signal.aborted) return;
      show(data);
      left(Math.max(1, data.versions.length - 1));
      right(data.versions.length || 1);
      if (save) setName("");
      if (action === "restore") onRestore();
    } catch (e) {
      if (!signal.aborted) fail(e instanceof Error ? e.message : String(e));
    } finally {
      if (!signal.aborted) setBusy(false);
    }
  }
  const choices = history?.versions.map((v) => (
    <option key={v.id} value={v.id}>
      V{v.id} · {v.name}
    </option>
  ));
  return (
    <details
      className="cl-overview"
      data-testid="cl-versions"
      onToggle={(e) => {
        if (e.currentTarget.open && !draft) void run("load");
      }}
    >
      <summary>{t("Dataset versions & held-out evaluation", "資料集版本與獨立評估")}</summary>
      <div className="cl-actions">
        <input
          aria-label={t("Version name", "版本名稱")}
          placeholder={t("Version name", "版本名稱")}
          value={name}
          maxLength={80}
          onChange={(e) => setName(e.target.value)}
        />
        <button type="button" disabled={busy || !!draft || !name.trim() || !history} onClick={() => void run("save")}>
          {t("Save version", "建立版本")}
        </button>
        <button type="button" disabled={busy || !!draft} onClick={() => void run("load")}>
          {t("Reload versions", "重新讀取版本")}
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
      {message && <p role="status">{message}</p>}
      {busy && <p role="status">{t("Verifying snapshot…", "正在核對快照…")}</p>}
      {history && !history.versions.length && (
        <p>{t("No versions yet. Save one before editing.", "尚無版本，建議先儲存再編輯。")}</p>
      )}
      {history && history.versions.length > 0 && (
        <>
          <ol>
            {history.versions.map((v) => (
              <li key={v.id}>
                V{v.id} · {v.name} · {new Date(v.created).toLocaleString()}
              </li>
            ))}
          </ol>
          <div className="cl-actions">
            <label>
              {t("From", "基準")}{" "}
              <select
                value={a}
                disabled={busy || !!draft}
                onChange={(e) => {
                  left(+e.target.value);
                  compare(undefined);
                  ask(false);
                }}
              >
                {choices}
              </select>
            </label>
            <label>
              {t("To", "對照")}{" "}
              <select
                value={b}
                disabled={busy || !!draft}
                onChange={(e) => {
                  right(+e.target.value);
                  compare(undefined);
                  ask(false);
                }}
              >
                {choices}
              </select>
            </label>
            <button type="button" disabled={busy || !!draft || a === b} onClick={() => void run("compare")}>
              {t("Compare versions", "比較版本")}
            </button>
            <button type="button" disabled={busy || !!draft} onClick={() => ask(true)}>
              {t("Restore", "復原")} V{a}
            </button>
          </div>
          {history.detector && (
            <div data-testid="cl-revision-exchange">
              <div className="cl-actions">
                <button type="button" disabled={busy || !!draft} onClick={() => void run("download")}>
                  {t("Download selection", "下載選取清單")} V{a}
                </button>
                <input hidden type="file" ref={file} accept=".json,application/json"
                  aria-label={t("Review JSON file", "覆核 JSON 檔")}
                  onChange={(event) => {
                    const selected = event.currentTarget.files?.[0];
                    event.currentTarget.value = "";
                    if (selected) void run("preview", selected);
                  }} />
                <button type="button" disabled={busy || !!draft} onClick={() => file.current?.click()}>
                  {t("Preview review JSON", "預覽覆核 JSON")} V{a}
                </button>
              </div>
              <small>{t("Use the matching LV review file (lv.review.v1). Source files stay unchanged.",
                "請選擇對應基準版本的 LV 覆核檔（lv.review.v1）。原始檔案不會被改寫。")}</small>
              {draft && (
                <section data-testid="cl-review-preview">
                  <p>
                    <strong>V{draft.selection.number} · {draft.review.task_id}</strong>
                    {" · "}{t("Accepted", "已接受")} {draft.rows.filter(({ item }) => item.status === "accepted").length} / {draft.rows.length}
                    {" · "}{t("Original image coordinates (px)", "原圖像素座標")}
                  </p>
                  <div style={{ maxHeight: "18rem", overflow: "auto" }}>
                    {draft.rows.map(({ item, relative, before }, i) => (
                      <p key={i}>
                        <strong>{relative}</strong> · {statuses[item.status]} · {item.reviewer} · {item.reason}
                        <br />{describe(before)} → {describe(item.box)}
                      </p>
                    ))}
                  </div>
                  <p>{t("Only a fully accepted batch creates a version. Otherwise only progress is saved.",
                    "整批接受後才建立新版本，其餘情況只記錄進度。")}</p>
                  <div className="cl-actions">
                    <button type="button" className="primary-action" disabled={busy} onClick={() => void run("import")}>
                      {t("Confirm import", "確認匯入")}
                    </button>
                    <button type="button" disabled={busy} onClick={() => { setDraft(undefined); fail(""); }}>
                      {t("Cancel import", "取消匯入")}
                    </button>
                  </div>
                </section>
              )}
            </div>
          )}
          {confirm && (
            <div className="cl-actions">
              <p>
                {t("Replace current decisions with a new copy of", "將目前決定還原並建立新版本，來源為")} V{a}?
              </p>
              <button type="button" onClick={() => void run("restore")}>
                {t("Confirm restore", "確認復原")}
              </button>
              <button type="button" onClick={() => ask(false)}>
                {t("Cancel", "取消")}
              </button>
            </div>
          )}
        </>
      )}
      {diff && (
        <>
          <p>
            {t("Changes", "差異")} · {diff.changes.length}
          </p>
          <div style={{ maxHeight: "16rem", overflow: "auto" }}>
            {diff.changes.map((v, i) => (
              <details key={i}>
                <summary>
                  {v.relative} · {v.kinds.map((k) => kinds[k]).join(", ")}
                </summary>
                <code>
                  {JSON.stringify(v.before)} → {JSON.stringify(v.after)}
                </code>
              </details>
            ))}
          </div>
          {!diff.comparable && (
            <p>
              {t("Accuracy cannot be compared", "準確率無法比較")} · {diff.reason}
            </p>
          )}
          <p>
            {t(
              "Training separation and candidates use the nearest other image. Accuracy uses the fixed test set.",
              "分離度與候選數以訓練集中不同原圖的最近鄰計算。準確率使用固定測試集。",
            )}
          </p>
          <div className="cl-image-grid">
            {diff.metrics.map((m, i) => (
              <div key={i}>
                <strong>
                  V{[a, b][i]} · {diff.conditions[i].model}
                </strong>
                <p>
                  {diff.conditions[i].method} · {diff.conditions[i].features?.slice(0, 12)}
                </p>
                <p>
                  {t("Samples / train / test", "樣本 / 訓練 / 測試")} · {m.samples} / {m.train ?? "—"} /{" "}
                  {m.test ?? "—"}
                </p>
                <p>
                  {t("Separation / candidates", "分離度 / 候選")} · {percent(m.separation)} / {m.candidates ?? "—"}
                </p>
                <p>
                  {t("Test accuracy", "測試準確率")} · {diff.comparable ? percent(m.accuracy) : "—"}
                </p>
                <p>
                  mAP50 · {diff.map_comparable ? percent(m.map50) : "—"} {m.prediction_id?.slice(0, 12)}
                </p>
              </div>
            ))}
          </div>
          <small>
            {t(
              "mAP50 requires a complete prediction audit for both versions. It measures supplied detections only.",
              "mAP50 需要兩版都先掃描完整測試集預測，僅評估提供的偵測結果。",
            )}
          </small>
        </>
      )}
    </details>
  );
}

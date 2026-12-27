import { useEffect, useRef, useState } from "react";
import { api, type CleanLabExport, type CleanLabExportFormat } from "./api";
import { useUiLanguage } from "./UiLanguage";
import { decisionText } from "./cleanlabDecision";
import "./cleanlabExport.css";

const blockers: Record<string, string> = {
  YOLO_ONLY: "請分析 YOLO 偵測資料集。", MULTIPLE_ROOTS: "請一次分析一個 YOLO 根目錄。",
  UNSAFE_PATH: "封存路徑不安全，或檔名正規化後重複。", UNSAFE_SOURCE: "請移除符號連結並修復無法讀取的檔案。",
  MIXED_FORMAT: "只支援 YOLO TXT 標註，請先分開其他格式。", CLASS_MAPPING: "請核對類別名稱、編號與類別表。",
  LAYOUT: "請使用 images 和 labels 下對應的 train、val 或 test 子目錄。",
  AMBIGUOUS_PAIR: "每張圖都需要獨立的標註檔。", MISSING_LABEL: "請補齊同名 TXT，負樣本也需要空 TXT。",
  UNPAIRED_SOURCE: "有未配對的影像或標註。", OBJECT_REQUIRED: "多框影像請改用物件級覆核。",
  DETECTION_ONLY: "僅支援每列五欄的 YOLO 偵測框。", INVALID_BOX: "請核對類別編號及框線座標。",
  LABEL_MISMATCH: "分析標籤或框線與原檔不同，請檢查回讀結果。", INVALID_FORMAT: "請核對標註和類別檔格式。",
};

type Props = { runId: string; draft?: boolean; disabled?: boolean };
type Job = {view: CleanLabExport["view"]; offset: number; version?: string} | {format: CleanLabExportFormat};
const start: Job = { view: "all", offset: 0 };

export default function CleanLabExportPanel({ runId, draft, disabled }: Props) {
  const { t } = useUiLanguage();
  const dialog = useRef<HTMLDialogElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const active = useRef<AbortController | null>(null);
  const [page, setPage] = useState<CleanLabExport | null>(null);
  const [busy, setBusy] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState<Job | null>(null);
  const [notice, setNotice] = useState("");
  const list = useRef<HTMLDivElement>(null);

  useEffect(() => () => { active.current?.abort(); }, [runId]);

  function close() {
    active.current?.abort();
    active.current = null;
    setBusy(false);
    setPage(null);
    dialog.current?.close();
    trigger.current?.focus();
  }

  async function execute(job: Job) {
    if (active.current) return;
    const task = new AbortController();
    active.current = task;
    setBusy(true);
    setError("");
    setRetry(null);
    setNotice("");
    setConfirm(false);
    try {
      if ("view" in job) {
        const result = await api.cleanlabExportPreview(runId, job.view, job.offset, job.version, task.signal);
        if (task.signal.aborted) return;
        setPage(result);
        list.current?.scrollTo(0, 0);
      } else if (page) {
        const blob = await api.cleanlabDownload(runId, page, job.format, task.signal);
        if (task.signal.aborted) return;
        const extension = job.format === "yolo_zip" ? "zip" : job.format;
        const link = document.createElement("a");
        link.download = `cleanlab-${page.export_version.slice(0, 12)}.${extension}`;
        link.href = URL.createObjectURL(blob);
        document.body.append(link);
        link.click();
        link.remove();
        window.setTimeout(() => URL.revokeObjectURL(link.href), 60000);
        setNotice(t(`Download requested for ${link.download}`, `已送出下載請求，檔名為 ${link.download}`));
      }
    } catch (reason) {
      if (task.signal.aborted) return;
      const failure = reason as {status?: number; payload?: {code?: string}};
      if (failure.status === 409 || failure.status === 403 || failure.status === 404) {
        setPage(null);
        if (failure.payload?.code === "CLEANLAB_EXPORT_CHANGED") {
          setError(t("Saved decisions changed. Preview again.", "已儲存的決定有變動，請重新預覽。"));
          setRetry(start);
        } else {
          setError(failure.status === 403
            ? t("Select the source folder again and rerun analysis.", "請重新授權來源資料夾並再次分析。")
            : t("The source or run changed. Rerun analysis.", "來源或分析已變更，請重新分析。"));
        }
      } else {
        setError(t("Export request failed. Check the connection and try again.", "匯出請求失敗，請檢查連線後重試。"));
        setRetry(job);
      }
    } finally {
      if (active.current === task) { active.current = null; setBusy(false); }
    }
  }

  const counts = page?.counts;
  const title = t("Preview and export", "預覽與匯出");
  return <>
    <button type="button" className="workspace-secondary cleanlab-entry-button" ref={trigger}
      disabled={disabled} aria-haspopup="dialog" onClick={() => { dialog.current?.showModal(); void execute({ ...start }); }}>
      {title}
    </button>
    <dialog ref={dialog} aria-label={title} className="cl-export" onCancel={event => { event.preventDefault(); close(); }}>
      <div className="cl-export-shell">
        <header>
          <div>
            <div className="eyebrow">CleanLab {page && <code>· {page.export_version.slice(0, 12)}</code>}</div>
            <h2>{title}</h2>
          </div>
          <button type="button" className="workspace-secondary" onClick={close}>{t("Close preview", "關閉預覽")}</button>
        </header>
        {draft && <div className="cl-export-note">{t("Only saved decisions are exported. Your draft is kept when you return.",
          "只匯出已儲存結果。關閉預覽後可以繼續編輯草稿。")}</div>}
        {error && <div role="alert" className="cl-export-note">{error} {retry &&
          <button type="button" className="workspace-secondary" onClick={() => void execute(retry)}>
            {retry === start ? t("Refresh preview", "重新預覽") : t("Retry", "重試")}
          </button>}</div>}
        {(busy || notice) && <div role="status">{busy ? t("Preparing export…", "正在準備匯出…") : notice}</div>}
        {page && counts && <>
          <div className="cl-export-summary">
            <strong>{counts.records} {t("records", "筆紀錄")}</strong>
            <span>{t("Decided", "已定案")} {counts.reviewed}</span>
            <span>{t("Deferred", "留待覆核")} {counts.deferred}</span>
            <span>{t("Unreviewed", "未覆核")} {counts.unreviewed}</span>
          </div>
          <div className="cl-export-stats">
            {[[t("Kept", "保留"), counts.keep], [t("Relabeled", "改標"), counts.relabel],
              [t("Boxes removed", "排除物件"), counts.exclude_object], [t("Images removed", "排除影像"), counts.exclude_image]]
              .map(([name, value]) => <div key={name}><span>{name}</span><strong>{value}</strong></div>)}
          </div>
          <div className="cl-export-bar">
            {(["all", "changed"] as const).map(view => <button type="button" className="workspace-secondary"
              key={view} aria-pressed={page.view === view} disabled={busy || confirm}
              onClick={() => void execute({view, offset: 0, version: page.export_version})}>
              {view === "all" ? t("All records", "全部紀錄") : t("Changes only", "僅看改動")}
            </button>)}
            <span>{t("Downloads always include the full snapshot.", "下載範圍為完整快照。")}</span>
          </div>
          <div className="cl-export-list" ref={list} tabIndex={0} role="region" aria-label={t("Saved results", "已儲存結果")}>
            {!page.total && <p>{t("No changes to show.", "目前沒有改動。")}</p>}
            {page.rows.map(row => <div key={row.record_id} data-testid="export-row" className="cl-export-row">
              <div><strong>{row.filename}</strong>
                <small>{row.split} · {row.obj_index === null ? t("Image", "整圖") : t(`Object ${row.obj_index + 1}`, `物件 ${row.obj_index + 1}`)} · {row.source_key.slice(0, 8)}</small></div>
              <div><strong data-action={row.action}>{row.original_label} → {row.output_label ?? t("Excluded", "已排除")}</strong>
                <small>{t("Suggested", "當時建議")} {row.suggested_label ?? "—"}</small></div>
              <div>{decisionText(row.decision, t)}<small>{row.model_id ?? "—"} · v{row.record_revision}</small></div>
            </div>)}
          </div>
          <div className="cl-export-bar">
            <button type="button" className="workspace-secondary" disabled={busy || confirm || page.offset === 0}
              onClick={() => void execute({view: page.view, offset: page.offset - page.limit, version: page.export_version})}>
              {t("Previous page", "上一頁")}</button>
            <span aria-live="polite">{page.total ? page.offset + 1 : 0}–{page.offset + page.rows.length} / {page.total}</span>
            <button type="button" className="workspace-secondary" disabled={busy || confirm || page.offset + page.limit >= page.total}
              onClick={() => void execute({view: page.view, offset: page.offset + page.limit, version: page.export_version})}>
              {t("Next page", "下一頁")}</button>
          </div>
          {page.zip_blockers.map(reason => <div key={reason.code} className="cl-export-note">
            {t("ZIP unavailable. ", "無法下載 ZIP。")}{t(reason.message, blockers[reason.code] ?? reason.message)}
          </div>)}
          {confirm ? <div className="cl-export-confirm">
            <strong>{t("Confirm a separate YOLO copy", "確認另存 YOLO 副本")}</strong>
            <div>{t("Images", "影像")} {counts.images_before} → {counts.images_after} · {t("Boxes", "物件框")} {counts.boxes_before} → {counts.boxes_after}</div>
            <p>{t(`Remove ${counts.exclude_object} boxes only and omit ${counts.exclude_image} whole image/TXT pairs. Includes original images, updated labels, class files and a manifest.`,
              `移除 ${counts.exclude_object} 個物件框並保留圖片，另略過 ${counts.exclude_image} 組整張影像及其 TXT。副本含原圖、修正標註、類別檔和版本清單。`)}</p>
            <div className="cl-export-bar">
              <button type="button" className="workspace-secondary" onClick={() => setConfirm(false)}>{t("Cancel ZIP", "取消 ZIP")}</button>
              <button type="button" className="primary-action" onClick={() => void execute({format: "yolo_zip"})}>{t("Confirm ZIP download", "確認下載 ZIP")}</button>
            </div>
          </div> : <footer className="cl-export-bar">
            {(["csv", "json", "yolo_zip"] as const).map(format => {
              const name = format === "yolo_zip" ? "YOLO ZIP" : format.toUpperCase();
              return <button key={format} type="button" className={format === "yolo_zip" ? "primary-action" : "workspace-secondary"}
                disabled={busy || (format === "yolo_zip" && !page.zip_available)}
                onClick={() => format === "yolo_zip" ? setConfirm(true) : void execute({format})}>
                {t(`Download ${name}`, `下載 ${name}`)}</button>;
            })}
          </footer>}
        </>}
      </div>
    </dialog>
  </>;
}

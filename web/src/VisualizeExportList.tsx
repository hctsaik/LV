import { useCallback, useEffect, useMemo, useState } from "react";
import { api, type CurationHandoffPreview, type CurationItem } from "./api";
import { useUiLanguage } from "./UiLanguage";

const sourceLabels: Record<string, string> = {
  manual: "手選", search: "以文搜圖", text: "以文搜圖", similar: "以圖搜圖",
  duplicate: "重複／洩漏", sampling: "多樣性選樣", outlier: "離群", disagreement: "標籤分歧",
  sparse: "稀疏盲區", gap_filler: "補洞候選", gray: "灰帶", quiz: "考卷爭議",
  quiz_disputed: "考卷低一致", coverage: "完整度熱力圖", compare: "分布比較",
  groupdiff: "差異探索", fewshot: "以樣搜樣", anomaly: "瑕疵偵測", class_similarity: "類別相似度",
};

type Props = {
  total: number | null;
  onCountChange: (count: number) => void;
  onOpenCuration: () => void;
};

function download(blob: Blob, filename: string) {
  const href = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = href;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(href), 1000);
}

export default function VisualizeExportList({ total, onCountChange, onOpenCuration }: Props) {
  const { t } = useUiLanguage();
  const [items, setItems] = useState<CurationItem[]>([]);
  const [sourceFilter, setSourceFilter] = useState("all");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [includeHandled, setIncludeHandled] = useState(false);
  const [newRound, setNewRound] = useState(true);
  const [handoffPreview, setHandoffPreview] = useState<CurationHandoffPreview | null>(null);
  const [reason, setReason] = useState("");
  const [confirmClear, setConfirmClear] = useState(false);

  const refresh = useCallback(async () => {
    setError("");
    try {
      const response = await api.curationItems();
      setItems(response.items);
      onCountChange(response.total);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("Could not load the curation list.", "無法載入策展清單。"));
    }
  }, [onCountChange, t]);

  useEffect(() => { void refresh(); }, [refresh, total]);

  const sources = useMemo(() => [...new Set(items.map((item) => item.source || "manual"))], [items]);
  const visibleItems = useMemo(
    () => items.filter((item) => sourceFilter === "all" || (item.source || "manual") === sourceFilter),
    [items, sourceFilter],
  );
  const visibleIds = useMemo(() => visibleItems.map((item) => item.id), [visibleItems]);
  const sourceBreakdown = useMemo(() => sources.map((source) => ({
    source,
    count: items.filter((item) => (item.source || "manual") === source).length,
  })), [items, sources]);

  useEffect(() => {
    if (!visibleIds.length) return;
    let active = true;
    setHandoffPreview(null);
    api.previewCurationHandoff(visibleIds, includeHandled).then((preview) => {
      if (active) setHandoffPreview(preview);
    }).catch((failure: unknown) => {
      if (active) setError(failure instanceof Error ? failure.message : t("Could not check the Labeling send set.", "無法檢查送標批次。"));
    });
    return () => { active = false; };
  }, [includeHandled, visibleIds, t]);

  async function removeItem(itemId: string) {
    setBusy(true);
    setError("");
    try {
      const response = await api.removeCurationItem(itemId);
      setItems(response.items);
      onCountChange(response.total);
      setNotice(t("Removed 1 item from the curation list.", "已從策展清單移除 1 筆。"));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("Could not remove the curation item.", "無法移除策展項目。"));
    } finally {
      setBusy(false);
    }
  }

  async function exportItems(format: "csv" | "zip") {
    if (!visibleItems.length) return;
    setBusy(true);
    setError("");
    try {
      download(await api.curationExport(format, sourceFilter), format === "csv" ? "curation_cart.csv" : "curation_cart_images.zip");
      setNotice(format === "csv" ? t("Exported the curation CSV.", "已匯出策展清單 CSV。") : t("Exported the curation image ZIP.", "已匯出策展影像 ZIP。"));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("Could not export the curation list.", "無法匯出策展清單。"));
    } finally {
      setBusy(false);
    }
  }

  async function applyReason() {
    if (!reason.trim() || !visibleIds.length) return;
    setBusy(true);
    setError("");
    try {
      const response = await api.setCurationReason(visibleIds, reason.trim());
      setItems(response.items);
      onCountChange(response.total);
      setNotice(t(`Added the reason to ${response.updated} item(s).`, `已為 ${response.updated} 筆項目套用理由。`));
      setReason("");
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("Could not update the curation reasons.", "無法更新策展理由。"));
    } finally {
      setBusy(false);
    }
  }

  async function sendToLabeling() {
    if (!visibleIds.length || !handoffPreview?.sendable_images) return;
    setBusy(true);
    setError("");
    try {
      const result = await api.sendCurationToLabeling({ item_ids: visibleIds, include_handled: includeHandled, new_round: newRound });
      setHandoffPreview(await api.previewCurationHandoff(visibleIds, includeHandled));
      setNotice(t(
        `Saved ${result.sent} image(s) to the local Labeling inbox · round ${result.round_id}`,
        `已將 ${result.sent} 張影像送到本機 Labeling 收件匣 · 回合 ${result.round_id}`,
      ));
      setIncludeHandled(false);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("Could not send the curation items to Labeling.", "無法將清單內的影像送到 Labeling。"));
    } finally {
      setBusy(false);
    }
  }

  async function clearItems() {
    if (!confirmClear) return;
    setBusy(true);
    setError("");
    try {
      const response = await api.clearCuration();
      setItems(response.items);
      onCountChange(response.total);
      setSourceFilter("all");
      setConfirmClear(false);
      setNotice(t(`Cleared ${response.cleared} item(s) from the curation list.`, `已清除策展清單中的 ${response.cleared} 筆項目。`));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("Could not clear the curation list.", "無法清空策展清單。"));
    } finally {
      setBusy(false);
    }
  }

  return <section className="visualize-export-list" data-testid="visualize-export-list-panel" aria-label={t("Export list", "匯出清單")}>
    <p className="visualize-export-summary">{t(`Curation cart · ${items.length} image(s)`, `策展購物車 · 共 ${items.length} 張`)} · {t("collected across tools and runs", "跨工具與分析累積")}</p>
    {sourceBreakdown.length > 0 && <p className="visualize-export-breakdown">{t("Source mix", "來源組成")}：{sourceBreakdown.map(({ source, count }) => `${sourceLabels[source] ?? source} ${count}`).join(" · ")}</p>}
    {error && <p className="alert alert-error" role="alert">{error}<button type="button" onClick={() => void refresh()}>{t("Retry", "重試")}</button></p>}
    {notice && <p className="visualize-export-notice" role="status">{notice}</p>}
    <label className="visualize-export-filter"><span>{t("Source filter", "來源篩選")}</span>
      <select aria-label={t("Curation source filter", "策展來源篩選")} value={sourceFilter} onChange={(event) => setSourceFilter(event.target.value)}>
        <option value="all">{t(`All sources (${items.length})`, `所有來源（${items.length}）`)}</option>
        {sourceBreakdown.map(({ source, count }) => <option key={source} value={source}>{sourceLabels[source] ?? source}（{count}）</option>)}
      </select>
    </label>
    {visibleItems.length ? <div className="visualize-export-grid-scroll"><div className="visualize-export-grid">
      {visibleItems.map((item) => <article key={item.id} className="visualize-export-item">
        <img src={api.curationThumbnailUrl(item.id)} alt={item.filename} loading="lazy" />
        <strong title={item.filename}>{item.filename}</strong>
        <small>{item.label || t("Unlabelled", "未標註")} · {sourceLabels[item.source] ?? item.source}{item.score !== null ? ` · ${item.score.toFixed(2)}` : ""}</small>
        <button type="button" disabled={busy} onClick={() => void removeItem(item.id)}>{t("Remove", "移除")}</button>
      </article>)}
    </div></div> : <div className="visualize-export-empty">{t("The curation cart is empty. Add images from Selection, Similar, Duplicates, or Sampling.", "策展購物車是空的。可從選取、相似、重複或選樣加入影像。")}</div>}
    <div className="visualize-export-actions">
      <button type="button" disabled={busy || !visibleItems.length} onClick={() => void exportItems("csv")}>{t("Export CSV", "匯出 CSV")}</button>
      <button type="button" disabled={busy || !visibleItems.length} onClick={() => void exportItems("zip")}>{t("Export ZIP", "匯出 ZIP")}</button>
    </div>
    <details className="visualize-export-reason"><summary>{t("Add a reason to this group", "為這批加註理由")}</summary>
      <textarea aria-label={t("Reason for visible curation items", "目前篩選項目的理由")} value={reason} onChange={(event) => setReason(event.target.value)} />
      <button type="button" disabled={busy || !visibleItems.length || !reason.trim()} onClick={() => void applyReason()}>{t("Apply to visible items", "套用到目前篩選的這批")}</button>
    </details>
    {!!handoffPreview?.handled_images && <label className="visualize-export-check"><input type="checkbox" checked={includeHandled} onChange={(event) => setIncludeHandled(event.target.checked)} />{t("Include previously sent or labeled samples", "仍包含已送標／已標的樣本")}</label>}
    <label className="visualize-export-check"><input type="checkbox" checked={newRound} onChange={(event) => setNewRound(event.target.checked)} />{t("Record as a new active-learning round", "記為新回合")}</label>
    <p className="visualize-export-handoff-status">{handoffPreview && t(`Sendable ${handoffPreview.sendable_images} · already handled ${handoffPreview.handled_images} · unavailable ${handoffPreview.unavailable}`, `可送標 ${handoffPreview.sendable_images} 張 · 已處理 ${handoffPreview.handled_images} 張 · 無法取得 ${handoffPreview.unavailable} 張`)}</p>
    <button type="button" className="visualize-export-send" disabled={busy || !handoffPreview?.sendable_images} onClick={() => void sendToLabeling()}>
      {t(`Send (${handoffPreview?.sendable_images ?? 0}) to Labeling`, `送 ${handoffPreview?.sendable_images ?? 0} 張影像到 Labeling`)}
    </button>
    <label className="visualize-export-check"><input type="checkbox" checked={confirmClear} disabled={busy || !items.length} onChange={(event) => setConfirmClear(event.target.checked)} />{t("Confirm clearing the list", "確認清空清單")}</label>
    <button type="button" className="visualize-export-clear" disabled={busy || !items.length || !confirmClear} onClick={() => void clearItems()}>{t("Clear list", "清空清單")}</button>
    <button type="button" className="visualize-export-open" onClick={onOpenCuration}>{t("Open full export workspace", "開啟完整匯出工作區")}</button>
  </section>;
}

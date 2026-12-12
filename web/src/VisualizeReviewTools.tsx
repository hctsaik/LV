import { useCallback, useEffect, useRef, useState } from "react";
import {
  api, type VisualizationRun, type VisualizeBucketOne, type VisualizeHealthCard,
  type VisualizePredictionMining, type VisualizePredictionQueue, type VisualizeSamplingInput,
  type VisualizeSamplingResult, type VisualizeSignal,
} from "./api";
import { useUiLanguage } from "./UiLanguage";
import "./visualizeReview.css";

type ReviewProps = {
  activeTool: ReviewTool;
  runId: string;
  run: VisualizationRun;
  modelId: string;
  selectedIndex: number | null;
  predictionFolder: string;
  addingToCuration: boolean;
  onSelect: (indices: number[]) => void;
  onInspect: (index: number, context?: number[]) => void;
  onCurate: (indices: number[], source: string, scores?: Record<number, number>) => void;
};

const signals: VisualizeSignal[] = ["確無", "疑似", "明顯", "未知"];
const predictionLabels: Record<VisualizePredictionQueue, string> = {
  fn: "漏抓", fp: "誤抓", confused: "類別混淆", low_conf: "低信心",
};
const reviewLabels = { sampling: "多樣性選樣", health: "體檢卡", bucket: "桶①佔比（物理可偵測性）", prediction: "挖錯" };
export type ReviewTool = keyof typeof reviewLabels;

function download(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function useReviewRequest<T>() {
  const version = useRef(0);
  const [result, setResult] = useState<T>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const invalidate = useCallback(() => { version.current += 1; }, []);
  useEffect(() => invalidate, [invalidate]);

  const reset = useCallback(() => {
    invalidate();
    setResult(undefined);
    setBusy(false);
    setError("");
  }, [invalidate]);

  const perform = useCallback(async (operation: () => Promise<T>) => {
    const request = ++version.current;
    setError("");
    setBusy(true);
    setResult(undefined);
    try {
      const value = await operation();
      if (request === version.current) setResult(value);
    } catch (reason) {
      if (request === version.current) setError(reason instanceof Error ? reason.message : "目前無法完成，請重試。");
    } finally {
      if (request === version.current) setBusy(false);
    }
  }, []);

  return { result, busy, error, perform, reset, invalidate };
}

function ReviewStatus({ busy, error }: { busy: boolean; error: string }) {
  return <>{busy && <p role="status">處理中…</p>}{error && <p className="alert alert-error" role="alert">{error}</p>}</>;
}

export function VisualizeViewsHtmlExport({ runId }: { runId: string }) {
  const { t } = useUiLanguage();
  const html = useReviewRequest<void>();
  return <div className="visualize-review-actions" aria-label={t("View export", "視圖匯出")}>
    <button type="button" disabled={html.busy} onClick={() => void html.perform(async () =>
      download(await api.visualizeViewsHtml(runId), "embedding_visualization.html"))}>
      {t("Download HTML (all views)", "下載所有視圖 HTML")}
    </button>
    <ReviewStatus {...html} />
  </div>;
}

function ReviewHandoff({ send, useCrops = false, predictionFolder }: {
  send: (includeHandled: boolean, newRound: boolean, seedSource: "gt" | "pred") => ReturnType<typeof api.visualizeReviewHandoff>;
  useCrops?: boolean;
  predictionFolder?: string;
}) {
  const [includeHandled, setIncludeHandled] = useState(false);
  const [newRound, setNewRound] = useState(true);
  const [seedSource, setSeedSource] = useState<"gt" | "pred">("gt");
  const request = useReviewRequest<Awaited<ReturnType<typeof api.visualizeReviewHandoff>>>();
  return <>
    <div className="visualize-review-fields">
      <label className="visualize-review-checkbox"><input type="checkbox" checked={includeHandled}
        onChange={(event) => { setIncludeHandled(event.target.checked); request.reset(); }} />包含已處理樣本</label>
      <label className="visualize-review-checkbox"><input type="checkbox" checked={newRound}
        onChange={(event) => { setNewRound(event.target.checked); request.reset(); }} />記為新回合</label>
      {predictionFolder && <label>預標來源<select aria-label="預標來源" value={seedSource}
        onChange={(event) => { setSeedSource(event.target.value === "pred" ? "pred" : "gt"); request.reset(); }}>
        <option value="gt">現有標註（GT）</option><option value="pred">模型預測框</option>
      </select></label>}
      <button type="button" className="workspace-secondary" disabled={request.busy}
        onClick={() => void request.perform(() => send(includeHandled, newRound, seedSource))}>送至本機 Labeling</button>
    </div>
    <ReviewStatus {...request} />
    {request.result && <p role="status">已送出 {request.result.sent} {useCrops ? "個物件裁切" : "張原圖"} · 回合 {request.result.round_id}
      {request.result.skipped_handled > 0 && " · 略過 " + request.result.skipped_handled + " 筆已處理樣本"}</p>}
  </>;
}

function ThumbnailList({ run, runId, items, onInspect }: Pick<ReviewProps, "run" | "runId" | "onInspect"> & {
  items: { index: number; note?: string }[];
}) {
  return <ul className="visualize-review-thumbnails">{items.map(({ index, note }) => {
    const record = run.records[index];
    if (!record) return null;
    const imageType = run.unit === "object" ? "crop" : "thumbnail";
    const source = (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/runs/" + encodeURIComponent(runId) + "/images/" + index + "/" + imageType;
    return <li key={index}><button type="button" onClick={() => onInspect(index, items.map((item) => item.index))}>
      <img src={source} alt="" loading="lazy" /><strong>{record.filename}</strong>
      <small>{record.label} · {record.split}{note && " · " + note}</small>
    </button></li>;
  })}</ul>;
}

function SampleReview(props: ReviewProps) {
  const { runId, modelId, run, predictionFolder, onSelect, onCurate, addingToCuration } = props;
  const [strategy, setStrategy] = useState<VisualizeSamplingInput["strategy"]>("fps");
  const [uncertainty, setUncertainty] = useState<VisualizeSamplingInput["uncertainty"]>("outlier");
  const [count, setCount] = useState(Math.min(12, run.records.length));
  const [seedFromCuration, setSeedFromCuration] = useState(false);
  const [oversample, setOversample] = useState(3);
  const [weakQuota, setWeakQuota] = useState(false);
  const [skipHandled, setSkipHandled] = useState(true);
  const request = useReviewRequest<VisualizeSamplingResult>();
  const csv = useReviewRequest<void>();
  const effectiveUncertainty = uncertainty === "low_conf" && !predictionFolder ? "outlier" : uncertainty;
  const items = request.result?.indices ?? [];
  return <>
    <p>{strategy === "fps" ? "依原始特徵挑出彼此最不相似的樣本。" : "先挑出最不確定的一批，再從中挑選彼此較不相似的樣本。"}</p>
    <form className="visualize-review-fields" onSubmit={(event) => {
      event.preventDefault();
      void request.perform(() => api.visualizeSampling(runId, {
        model_id: modelId, count, strategy, uncertainty: effectiveUncertainty, oversample,
        seed_from_curation: seedFromCuration, weak_quota: weakQuota, skip_handled: skipHandled,
        prediction_folder: predictionFolder, prediction_folder_grant_id: api.folderGrantIds([predictionFolder])[0],
      }));
    }}>
      <label>策略<select aria-label="策略" value={strategy} onChange={(event) => { setStrategy(event.target.value as typeof strategy); request.reset(); }}>
        <option value="fps">多樣性（FPS）</option><option value="hybrid">混合（不確定 × 多樣）</option>
      </select></label>
      <label>樣本數<input type="number" min={1} max={Math.min(200, run.records.length)} required value={count}
        onChange={(event) => { setCount(Number(event.target.value)); request.reset(); }} /></label>
      <label className="visualize-review-checkbox"><input type="checkbox" checked={seedFromCuration}
        onChange={(event) => { setSeedFromCuration(event.target.checked); request.reset(); }} />避開匯出清單中的影像</label>
      {strategy === "hybrid" && <>
        <label>不確定訊號<select aria-label="不確定訊號" value={effectiveUncertainty} onChange={(event) => { setUncertainty(event.target.value as typeof uncertainty); request.reset(); }}>
          <option value="outlier">離群度</option><option value="disagreement">標籤分歧</option>
          {run.mode === "detector" && predictionFolder && <option value="low_conf">預測低信心</option>}
        </select></label>
        <label>候選倍率<input type="number" min={2} max={10} required value={oversample}
          onChange={(event) => { setOversample(Number(event.target.value)); request.reset(); }} /></label>
        <label className="visualize-review-checkbox"><input type="checkbox" checked={weakQuota}
          onChange={(event) => { setWeakQuota(event.target.checked); request.reset(); }} />保留弱類名額</label>
        <label className="visualize-review-checkbox"><input type="checkbox" checked={skipHandled}
          onChange={(event) => { setSkipHandled(event.target.checked); request.reset(); }} />排除已送標或已標樣本</label>
      </>}
      <button type="submit" className="workspace-primary" disabled={request.busy}>挑選樣本</button>
    </form>
    <ReviewStatus {...request} /><ReviewStatus {...csv} />
    {request.result && <>
      <p role="status">選出 {items.length} 筆{request.result.seeded && " · 已避開匯出清單"}
        {request.result.excluded > 0 && " · 排除 " + request.result.excluded + " 筆已處理樣本"}</p>
      {request.result.duplicates !== null && <p>近重複對 {request.result.duplicates}；僅依不確定度選前 {count} 筆為 {request.result.top_k_duplicates} 對。
        {request.result.quota && " 弱類保底 " + Object.entries(request.result.quota).map(([label, value]) => label + " " + value + " 筆").join("、")}</p>}
      {items.length > 0 && <>
        <div className="visualize-review-actions">
          <button type="button" onClick={() => onSelect(items)}>在圖上選取</button>
          <button type="button" disabled={addingToCuration} onClick={() => onCurate(items, "sampling")}>全部加入匯出清單</button>
          <button type="button" disabled={csv.busy} onClick={() => void csv.perform(async () => download(await api.visualizeSampleCsv(runId, items), "active_learning_picks.csv"))}>下載選樣 CSV</button>
        </div>
        <ReviewHandoff useCrops={run.unit === "object"} predictionFolder={predictionFolder} send={(includeHandled, newRound, seedSource) => api.visualizeReviewHandoff(runId, {
          kind: "sampling", indices: items, sampling_strategy: strategy, uncertainty: effectiveUncertainty,
          oversample, count, include_handled: includeHandled, new_round: newRound,
          seed_source: seedSource, prediction_folder: seedSource === "pred" ? predictionFolder : undefined,
          prediction_folder_grant_id: seedSource === "pred" && predictionFolder ? api.folderGrantIds([predictionFolder])[0] : undefined,
        })} />
        <ThumbnailList {...props} items={items.map((index, position) => ({ index, note: "#" + (position + 1) }))} />
      </>}
    </>}
  </>;
}

function HealthReview({ active, ...props }: ReviewProps & { active: boolean }) {
  const { run, runId, modelId, selectedIndex } = props;
  const [consistency, setConsistency] = useState("90");
  const [retryCount, setRetryCount] = useState(0);
  const { result, busy, error, perform, reset, invalidate } = useReviewRequest<{ context: string; card: VisualizeHealthCard }>();
  const html = useReviewRequest<void>();
  const percentage = Number(consistency);
  const validPercentage = consistency !== "" && Number.isInteger(percentage) && percentage >= 0 && percentage <= 100;
  const consistencyScore = validPercentage ? percentage / 100 : null;
  const canAnalyze = run.records.length >= 2;
  const context = JSON.stringify([runId, modelId, selectedIndex, consistencyScore]);
  const card = result?.context === context && result.card.index === selectedIndex ? result.card : undefined;
  const gateScope = card?.gate.source === "config:type" && card.image_type ? `此類型「${card.image_type}」`
    : card?.gate.source === "config:global" ? "全域" : "預設";
  useEffect(() => {
    if (!active || selectedIndex === null || !canAnalyze || consistencyScore === null) {
      reset();
      return;
    }
    void perform(async () => ({
      context,
      card: await api.visualizeHealthCard(runId, selectedIndex, modelId, consistencyScore),
    }));
    return invalidate;
  }, [active, canAnalyze, consistencyScore, context, invalidate, modelId, perform, reset, retryCount, runId, selectedIndex]);

  if (selectedIndex === null) return <p>先在散點圖選取一個點，或打開任一結果縮圖。</p>;
  if (!canAnalyze) return <p>體檢卡需要至少兩筆原始特徵。</p>;
  return <>
    <h4>{run.records[selectedIndex]?.filename}</h4>
    <div className="visualize-review-fields">
      <label>人類一致性（%）<input type="number" value={consistency} min={0} max={100} required
        onChange={(event) => setConsistency(event.target.value)} /></label>
    </div>
    {!validPercentage && <p>請輸入 0 到 100 的整數百分比。</p>}
    <ReviewStatus busy={busy} error={error} /><ReviewStatus {...html} />
    {error && !busy && validPercentage && <button type="button" className="workspace-secondary"
      onClick={() => setRetryCount((count) => count + 1)}>重試計算體檢卡</button>}
    {card && <>
      <article className="visualize-health-summary">
        <h4>{card.cause}</h4><p><strong>{card.add_data}</strong> · {card.action}</p>
        {card.caveat && <p className="alert alert-info">{card.caveat}</p>}
        <dl>
          <div><dt>S0 訊號強度</dt><dd>{card.signal_level} · {card.signal_source}</dd></div>
          <div><dt>S1 人類一致性</dt><dd>{Math.round(card.consistency * 100)}%</dd></div>
          <div><dt>S2 命中密度</dt><dd>{card.density} · 半徑 {card.radius.toFixed(4)}</dd></div>
          <div><dt>S3 模型不確定度</dt><dd>{card.uncertainty.toFixed(2)} · {card.uncertainty_source}</dd></div>
        </dl>
        <p>桶①閘門檻 · {card.gate.calibrated ? "已校準" : "未校準"}（{gateScope}） · 確無 {card.gate.snr_none} · 明顯 {card.gate.snr_obvious}
          {card.gate.n !== null && ` · 校準樣本 ${card.gate.n} 筆`}</p>
        {card.score !== null && <p>模型分數 {card.score.toFixed(3)}{card.score_threshold !== null ? " · 閾值 " + card.score_threshold.toFixed(3) : "（未提供閾值）"}</p>}
      </article>
      <div className="visualize-review-actions"><button type="button" disabled={html.busy} onClick={() => void html.perform(async () =>
        download(await api.visualizeHealthHtml(runId, card.index, modelId, card.consistency, card.radius), "healthcard.html"))}>下載體檢卡 HTML</button></div>
      <h4>最近鄰</h4>
      <ThumbnailList {...props} items={card.neighbors.map(({ index, distance }) => ({ index, note: "距離 " + distance.toFixed(4) }))} />
    </>}
  </>;
}

function BucketReview(props: ReviewProps) {
  const { runId, onSelect, onCurate, addingToCuration } = props;
  const [group, setGroup] = useState("");
  const [signal, setSignal] = useState<VisualizeSignal>("確無");
  const [calibrated, setCalibrated] = useState("");
  const request = useReviewRequest<VisualizeBucketOne>();
  const active = request.result?.rows.find((row) => row.image_type === group) ?? request.result?.rows[0];
  const indices = active?.indices[signal] ?? [];
  const totals = request.result?.rows.reduce((sum, row) => ({
    measured: sum.measured + row.measured, none: sum.none + row.indices["確無"].length,
  }), { measured: 0, none: 0 });
  return <>
    <p>檢查缺陷框內的物理訊號。佔比只計入可量測的框；無法定位的框列為未知。</p>
    <div className="visualize-review-actions">
      <button type="button" className="workspace-primary" disabled={request.busy} onClick={() => void request.perform(() => api.visualizeBucketOne(runId))}>計算桶①佔比</button>
      <button type="button" disabled={request.busy} onClick={() => void request.perform(async () => {
        const result = await api.visualizeCalibrateBucketOne(runId);
        setCalibrated("已用 " + result.n + " 個框更新本機校準；分型 " + result.type_count + " 組。");
        return api.visualizeBucketOne(runId);
      })}>以目前資料校準門檻</button>
    </div>
    <ReviewStatus {...request} />
    {calibrated && <p role="status">{calibrated}</p>}
    {request.result && <>
      <p>{request.result.calibrated ? "已使用本機校準" : "未校準，使用預設門檻"}
        {totals && " · 可量測 " + totals.measured + " 個框，其中 " + totals.none + " 個判定為確無"}</p>
      <div className="visualize-review-table"><table>
        <thead><tr><th scope="col">影像類型</th><th scope="col">可量測</th>
          {signals.map((level) => <th scope="col" key={level}>{level}</th>)}<th scope="col">桶①佔比</th></tr></thead>
        <tbody>{request.result.rows.map((row) => <tr key={row.image_type}><th scope="row">{row.image_type}</th><td>{row.measured}</td>
          {signals.map((level) => <td key={level}>{row.indices[level].length}</td>)}
          <td>{row.proportion === null ? "—" : Math.round(row.proportion * 100) + "%"}</td>
        </tr>)}</tbody>
      </table></div>
      <div className="visualize-review-fields">
        <label>影像類型<select aria-label="影像類型" value={active?.image_type ?? ""} onChange={(event) => setGroup(event.target.value)}>
          {request.result.rows.map((row) => <option key={row.image_type}>{row.image_type}</option>)}
        </select></label>
        <label>訊號等級<select aria-label="訊號等級" value={signal} onChange={(event) => setSignal(event.target.value as VisualizeSignal)}>
          {signals.map((level) => <option key={level}>{level}</option>)}
        </select></label>
      </div>
      {indices.length > 0 ? <>
        <div className="visualize-review-actions">
          <button type="button" onClick={() => onSelect(indices)}>選取這 {indices.length} 筆</button>
          <button type="button" disabled={addingToCuration} onClick={() => onCurate(indices, "bucket_one")}>加入匯出清單</button>
        </div>
        <ThumbnailList {...props} items={indices.slice(0, 60).map((index) => ({ index }))} />
      </> : <p>目前分組沒有此等級的樣本。</p>}
    </>}
  </>;
}

function PredictionOverlayThumbnail({ runId, index, filename, folder, onClick }: {
  runId: string; index: number; filename: string; folder: string; onClick: () => void;
}) {
  const [url, setUrl] = useState("");
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    let objectUrl = "";
    setUrl("");
    setError("");
    api.visualizePredictionOverlay(runId, index, folder).then((blob) => {
      if (active) {
        objectUrl = URL.createObjectURL(blob);
        setUrl(objectUrl);
      }
    }).catch((reason: unknown) => {
      if (active) setError(reason instanceof Error ? reason.message : "無法載入標註與預測框疊圖。");
    });
    return () => { active = false; if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [runId, index, folder, attempt]);
  return <div>
    <button type="button" onClick={onClick}>
      {url ? <img src={url} alt={`${filename} 標註及預測框`} loading="lazy" /> : <span>{error ? "疊圖載入失敗" : "載入疊圖…"}</span>}
      <strong>{filename}</strong>
    </button>
    {error && <div role="alert"><p>{error}</p><button type="button" onClick={() => setAttempt((current) => current + 1)}>重試疊圖</button></div>}
  </div>;
}

function PredictionReview(props: ReviewProps) {
  const { run, runId, predictionFolder, onInspect, onCurate, addingToCuration } = props;
  const [iou, setIou] = useState(0.5);
  const [lowConf, setLowConf] = useState(0.5);
  const [queue, setQueue] = useState<VisualizePredictionQueue>("fn");
  const [seedSource, setSeedSource] = useState<"gt" | "pred">("gt");
  const [preview, setPreview] = useState<number>();
  const [imageUrl, setImageUrl] = useState("");
  const [columns, setColumns] = useState(3);
  const [galleryHeight, setGalleryHeight] = useState(520);
  const request = useReviewRequest<VisualizePredictionMining>();
  const overlay = useReviewRequest<Blob>();
  const thresholdTimer = useRef<number | undefined>(undefined);
  const refreshPredictionQueue = useCallback(() => {
    if (!predictionFolder) return;
    overlay.reset();
    setPreview(undefined);
    void request.perform(() => api.visualizePredictionMining(runId, predictionFolder, iou, lowConf));
  }, [iou, lowConf, overlay.reset, predictionFolder, request.perform, runId]);
  useEffect(() => {
    if (!predictionFolder) return;
    window.clearTimeout(thresholdTimer.current);
    thresholdTimer.current = window.setTimeout(refreshPredictionQueue, 250);
    return () => window.clearTimeout(thresholdTimer.current);
  }, [refreshPredictionQueue, predictionFolder]);
  useEffect(() => {
    if (!overlay.result) { setImageUrl(""); return; }
    const url = URL.createObjectURL(overlay.result);
    setImageUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [overlay.result]);
  const hits = request.result?.rows.filter((row) => row[queue] > 0) ?? [];
  if (!predictionFolder) return <p>請在分析設定先選擇模型的 YOLO 預測資料夾。</p>;
  return <>
    <p>以原圖為單位比對標註與預測。檢視時，紅框為標註，藍框為模型預測。</p>
    <div className="visualize-review-fields">
      <label>IoU 門檻 <output>{iou.toFixed(2)}</output><input type="range" min={0.1} max={0.9} step={0.05} value={iou}
        onChange={(event) => { setIou(Number(event.target.value)); request.reset(); }} /></label>
      <label>低信心門檻 <output>{lowConf.toFixed(2)}</output><input type="range" min={0.05} max={0.95} step={0.05} value={lowConf}
        onChange={(event) => { setLowConf(Number(event.target.value)); request.reset(); }} /></label>
      <span role="status">{request.busy ? "正在比對標註與預測…" : request.result ? "設定已套用" : "調整門檻後自動比對"}</span>
    </div>
    <ReviewStatus {...request} />
    {request.result && <>
      <p>可比對 {request.result.compared} / {request.result.scanned} 張原圖。</p>
      <div className="visualize-review-actions" aria-label="預測錯誤佇列">
        {(Object.keys(predictionLabels) as VisualizePredictionQueue[]).map((key) =>
          <button type="button" key={key} aria-pressed={queue === key} onClick={() => { setQueue(key); setPreview(undefined); overlay.reset(); }}>
            {predictionLabels[key]}（{request.result?.totals[key]}）
          </button>,
        )}
      </div>
      {hits.length > 0 ? <>
        <div className="visualize-review-actions"><button type="button" disabled={addingToCuration}
          onClick={() => onCurate(hits.map((row) => row.index), "pred_diff_" + queue, Object.fromEntries(hits.map((row) => [row.index, row.score])))}>將此佇列加入匯出清單</button></div>
        <div className="visualize-review-fields"><label>預標來源
          <select aria-label="預標來源" value={seedSource} onChange={(event) => setSeedSource(event.target.value === "pred" ? "pred" : "gt")}>
            <option value="gt">現有標註（GT）</option><option value="pred">模型預測框</option>
          </select>
        </label></div>
        <ReviewHandoff key={queue + ":" + seedSource} send={(includeHandled, newRound) => api.visualizeReviewHandoff(runId, {
          kind: "prediction", queue, prediction_folder: predictionFolder,
          prediction_folder_grant_id: api.folderGrantIds([predictionFolder])[0],
          indices: hits.map((row) => row.index), iou, low_conf: lowConf,
          include_handled: includeHandled, new_round: newRound, seed_source: seedSource,
        })} />
        <div className="visualize-review-fields">
          <label>每列幾張 <input type="range" min={1} max={5} value={columns} onChange={(event) => setColumns(Number(event.target.value))} />{columns}</label>
          <label>圖片牆高度 <input type="range" min={200} max={1000} step={20} value={galleryHeight} onChange={(event) => setGalleryHeight(Number(event.target.value))} />{galleryHeight}px</label>
        </div>
        <ul className="visualize-review-thumbnails" style={{ display: "grid", gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`, maxHeight: galleryHeight, overflowY: "auto" }}>
          {hits.slice(0, 60).map((row) => <li key={row.index}>
            <PredictionOverlayThumbnail runId={runId} index={row.index} filename={run.records[row.index]?.filename ?? ""} folder={predictionFolder}
              onClick={() => { props.onInspect(row.index, hits.map((item) => item.index)); setPreview(row.index); void overlay.perform(() => api.visualizePredictionOverlay(runId, row.index, predictionFolder)); }} />
            <small>錯誤分 {row.score.toFixed(1)} · 漏 {row.fn} / 誤 {row.fp} / 混 {row.confused} / 低 {row.low_conf}</small>
          </li>)}
        </ul>
        {hits.length > 60 && <p>顯示前 60 張，共 {hits.length} 張。</p>}
      </> : <p>此佇列目前沒有符合條件的影像。</p>}
      <ReviewStatus {...overlay} />
      {preview !== undefined && imageUrl && <figure className="visualize-prediction-overlay">
        <img src={imageUrl} alt="原圖與標註、預測框" /><figcaption>{run.records[preview]?.filename}
          <button type="button" onClick={() => onInspect(preview, hits.map((row) => row.index))}>開啟原圖詳情</button>
        </figcaption>
      </figure>}
    </>}
  </>;
}

export default function VisualizeReviewTools(props: ReviewProps) {
  const [visited, setVisited] = useState<Set<keyof typeof reviewLabels>>(() => new Set(["sampling"]));
  useEffect(() => {
    setVisited((current) => current.has(props.activeTool) ? current : new Set(current).add(props.activeTool));
  }, [props.activeTool]);
  return <section className="visualize-review-tools" aria-labelledby="visualize-review-title">
    <h3 id="visualize-review-title">{reviewLabels[props.activeTool]}</h3>
    <section id="visualize-review-panel" role="region" aria-label={reviewLabels[props.activeTool]}>
      {visited.has("sampling") && <div hidden={props.activeTool !== "sampling"}><SampleReview key={props.predictionFolder} {...props} /></div>}
      {visited.has("health") && <div hidden={props.activeTool !== "health"}><HealthReview {...props} active={props.activeTool === "health"} /></div>}
      {visited.has("bucket") && <div hidden={props.activeTool !== "bucket"}><BucketReview {...props} /></div>}
      {visited.has("prediction") && <div hidden={props.activeTool !== "prediction"}><PredictionReview key={props.predictionFolder} {...props} /></div>}
    </section>
  </section>;
}

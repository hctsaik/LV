import { useEffect, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";
import type { Data, Layout, PlotMouseEvent, PlotSelectionEvent } from "plotly.js";
import { api, type AnomalyCostCurve, type AnomalyMethodComparison, type AnomalyMethodMetadata, type AnomalyMethodSlot, type AnomalyMethodSlots, type AnomalyObjectFilters, type AnomalyProjection, type AnomalyProjectionPoint, type AnomalyRun } from "./api";
import { useUiLanguage } from "./UiLanguage";
import AvailableImage from "./AvailableImage";
import { plotlyToolbar } from "./plotlyToolbar";
import { streamlitTurboColorscale } from "./visualizeChartPresentation";
import "./anomalyScoreCharts.css";

const Plot = createPlotlyComponent(Plotly);

function escapePlotText(text: string) {
  return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function verdictLabel(verdict: AnomalyProjectionPoint["verdict"]) {
  return verdict === "bad" ? "異常候選" : "正常候選";
}

function projectionTrace(type: "scatter" | "scattergl", points: AnomalyProjectionPoint[], scoreLabel: string): Data {
  return {
    type, mode: "markers", x: points.map(({ x }) => x), y: points.map(({ y }) => y),
    customdata: points.map(({ index }) => index),
    text: points.map(({ filename, label, score, verdict }) =>
      `${escapePlotText(filename)}<br>${escapePlotText(label)} · ${scoreLabel} ${score.toFixed(3)} · ${verdictLabel(verdict)}`),
    hovertemplate: "%{text}<extra></extra>", showlegend: false,
  };
}

type AnomalyMarkSelection = (indices: number[], verdict: "good" | "bad") => void;

function ScoreScatter({ run, filters, onQueueCandidates, onAddToCuration, onMarkSelection, training = false, disabled = false }: {
  run: Pick<AnomalyRun, "run_id" | "revision"> & Partial<Pick<AnomalyRun, "score_mode">>;
  filters: AnomalyObjectFilters;
  onQueueCandidates?: (indices: number[]) => void;
  onAddToCuration?: (indices: number[]) => void;
  onMarkSelection: AnomalyMarkSelection;
  training?: boolean;
  disabled?: boolean;
}) {
  const { language, t } = useUiLanguage();
  const scoreLabel = t("Score", "異常分數");
  const [result, setResult] = useState<AnomalyProjection | null>(null);
  const [error, setError] = useState("");
  const [inspectedIndex, setInspectedIndex] = useState<number | null>(null);
  const [heatmapFailedIndex, setHeatmapFailedIndex] = useState<number | null>(null);
  const [selection, setSelection] = useState<number[]>([]);
  const [selectionRevision, setSelectionRevision] = useState(1);
  const [selectionNotice, setSelectionNotice] = useState("");
  const [galleryHeight, setGalleryHeight] = useState(400);
  const { run_id: runId, revision } = run;
  useEffect(() => {
    const controller = new AbortController();
    setResult(null);
    setError("");
    setSelection([]);
    setSelectionNotice("");
    const request = training ? api.anomalyTrainingProjection(runId, controller.signal)
      : api.anomalyRunProjection(runId, revision, filters, controller.signal);
    void request.then((value) => {
      if (!controller.signal.aborted) {
        setResult(value);
        const matching = value.points.filter((point) => point.matches_filter);
        setInspectedIndex(matching.reduce<AnomalyProjectionPoint | undefined>((best, point) =>
          !best || point.score > best.score ? point : best, undefined)?.index ?? null);
      }
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "無法載入異常分數散點圖。");
    });
    return () => controller.abort();
  }, [runId, revision, filters, training]);

  const plotted = result?.revision === revision ? result : null;
  const matches = plotted?.points.filter((point) => point.matches_filter) ?? [];
  const dimmed = plotted?.points.filter((point) => !point.matches_filter) ?? [];
  const byId = new Map(matches.map((point) => [point.index, point]));
  const inspected = inspectedIndex == null ? undefined : byId.get(inspectedIndex);
  const selectedIndices = new Set(selection);
  const traces: Data[] = [];
  if (plotted?.method) {
    const type = plotted.points.length > 2000 ? "scattergl" : "scatter";
    if (plotted.reference.length) traces.push({
      type, mode: "markers", name: "參考分佈",
      x: plotted.reference.map(([x]) => x), y: plotted.reference.map(([, y]) => y),
      marker: { size: 5, color: "rgba(140,140,140,0.28)" }, hoverinfo: "skip", showlegend: false,
    });
    if (dimmed.length) traces.push({
      ...projectionTrace(type, dimmed, scoreLabel), marker: { size: 6, color: "rgba(150,150,150,0.25)" }, hoverinfo: "skip",
    } as Data);
    if (matches.length) traces.push({
      ...projectionTrace(type, matches, scoreLabel),
      marker: {
        size: matches.map(({ index }) => index === inspectedIndex ? 11 : 7), color: matches.map(({ score }) => score),
        colorscale: streamlitTurboColorscale, showscale: true, colorbar: { title: { text: "異常" }, thickness: 12 },
        ...(plotted.score_min != null && plotted.score_max != null && plotted.score_min < plotted.score_max
          ? { cmin: plotted.score_min, cmax: plotted.score_max } : {}),
      },
      ...(selectedIndices.size ? { selectedpoints: matches.flatMap((point, index) => selectedIndices.has(point.index) ? [index] : []) } : {}),
      unselected: { marker: { opacity: 0.45 } },
    } as Data);
  }
  const layout: Partial<Layout> = {
    height: 420, autosize: true, dragmode: "lasso", uirevision: runId, selectionrevision: selectionRevision,
    margin: { l: 58, r: 10, t: 30, b: 46 }, showlegend: false,
    xaxis: { title: { text: t("Component 1", "投影分量 1") }, gridcolor: "#e5eaf1" },
    yaxis: { title: { text: t("Component 2", "投影分量 2") }, gridcolor: "#e5eaf1" },
  };

  function inspect(event: Readonly<PlotMouseEvent>) {
    const index = event.points[0]?.customdata;
    if (typeof index === "number" && byId.has(index)) setInspectedIndex(index);
  }

  function clearSelection() {
    setSelection([]);
    setSelectionNotice("");
    // Plotly stores selection outlines independently of the current zoom and drag mode.
    setSelectionRevision((current) => current + 1);
  }

  function select(event: Readonly<PlotSelectionEvent> | null) {
    const ids = (event?.points ?? []).flatMap(({ customdata }) =>
      typeof customdata === "number" && byId.has(customdata) ? [customdata] : []);
    if (!ids.length) {
      clearSelection();
      return;
    }
    setSelection([...new Set(ids)]);
    setSelectionNotice("");
  }

  const titleId = training ? "anomaly-training-projection-title" : "anomaly-projection-title";
  return (
    <section className="anomaly-chart-card" aria-labelledby={titleId}>
      <h3 id={titleId}>{training ? t("Training score scatter plot", "訓練分數散點圖") : "異常分數散點圖"}</h3>
      <p>顏色是異常分數。用框選或套索找候選，點一下可檢視對應的物件裁切。</p>
      {error && <div role="alert">{error}</div>}
      {!error && !plotted && <p role="status">正在載入物件投影…</p>}
      {plotted && !plotted.method && <p role="status">此結果的物件特徵不足以繪製散點圖；可在下方檢查分數清單。</p>}
      {plotted?.method && <>
        <div className="anomaly-plot-state" aria-label="圖例與顯示範圍">
          {plotted.reference.length > 0 && <span>灰色背景：建模時的參考分佈</span>}
          {dimmed.length > 0 && <span>淡灰物件：目前篩選範圍外</span>}
          <span>目前篩選符合 {plotted.matching.toLocaleString()}／{plotted.total.toLocaleString()} 筆</span>
        </div>
        {(plotted.points.length < plotted.total || plotted.reference.length < plotted.reference_total) &&
          <p>圖上顯示 {plotted.points.length.toLocaleString()}／{plotted.total.toLocaleString()} 個目標物件、{plotted.reference.length.toLocaleString()}／{plotted.reference_total.toLocaleString()} 個參考點。目標點優先顯示符合篩選且分數較高的物件；下方清單仍可逐頁查看。</p>}
        <div className="anomaly-plot" data-testid={training ? "anomaly-training-score-plot" : "anomaly-score-plot"}>
          <Plot data={traces} layout={layout} config={plotlyToolbar[language]} useResizeHandler style={{ width: "100%", height: 420 }}
            onClick={inspect} onSelected={select} onDeselect={clearSelection} />
        </div>
        <div className="anomaly-plot-tools">
          <label>瀏覽圖上物件
            <select value={inspected?.index ?? ""} onChange={(event) => setInspectedIndex(event.target.value === "" ? null : Number(event.target.value))}
              data-testid={training ? "anomaly-training-projected-point" : "anomaly-projected-point"} disabled={!matches.length}>
              <option value="">{matches.length ? "選擇一個物件" : "沒有符合篩選的物件"}</option>
              {matches.map((point) => <option value={point.index} key={point.index}>{point.score.toFixed(3)} · {point.filename} #{point.obj_index + 1}</option>)}
            </select>
          </label>
          {selection.length > 0 && <div className="anomaly-plot-selection" role="group" aria-label="散點選取">
            <span>{selection.length} 點已選取</span>
            {onQueueCandidates && <button type="button" className="secondary-action" disabled={disabled} onClick={() => {
              onQueueCandidates(selection);
              setSelectionNotice(`已選取 ${selection.length} 個物件。`);
            }}>{training ? "加入策展清單" : "選取這些物件"}</button>}
            {onAddToCuration && <button type="button" className="secondary-action" disabled={disabled}
              onClick={() => onAddToCuration(selection)}>將選取物件加入策展</button>}
            {(["good", "bad"] as const).map((verdict) => <button type="button" className="secondary-action" key={verdict}
              data-testid={`${training ? "anomaly-training" : "anomaly-score"}-mark-${verdict}`} disabled={disabled}
              onClick={() => {
                onMarkSelection(selection, verdict);
                setSelectionNotice(t(`Marked ${selection.length} selected objects.`, `已標記框選的 ${selection.length} 個物件。`));
              }}>{verdict === "good" ? t("Mark selected as normal", "框選標為正常範例") : t("Mark selected as defective", "框選標為瑕疵範例")}</button>)}
            <button type="button" className="secondary-action" onClick={clearSelection}>清除框選</button>
          </div>}
        </div>
        {selectionNotice && <p role="status">{selectionNotice}</p>}
        {selection.length > 0 && <><label>選取物件預覽高度 {galleryHeight}px<input type="range" min="200" max="1000" step="50" value={galleryHeight} onChange={(event) => setGalleryHeight(Number(event.target.value))} /></label>
        <div className="anomaly-gallery" aria-label="選取物件預覽" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(110px, 1fr))", gap: 8, maxHeight: galleryHeight, overflowY: "auto" }}>
          {selection.map((index) => <figure key={index}>
            <AvailableImage loading="lazy" style={{ width: "100%", maxHeight: 120, objectFit: "contain" }} src={training ? api.anomalyTrainingObjectImageUrl(runId, index) : api.anomalyObjectImageUrl(runId, index, "preview")} alt={byId.get(index)?.filename ?? "物件"} />
            <figcaption>{byId.get(index)?.filename}</figcaption>
          </figure>)}
        </div></>}
        {inspected && <figure className="anomaly-projected-preview" data-testid={training ? "anomaly-training-projected-preview" : "anomaly-projected-preview"}>
          <AvailableImage src={training ? api.anomalyTrainingObjectImageUrl(runId, inspected.index) : api.anomalyObjectImageUrl(runId, inspected.index, run.score_mode === "patch" && heatmapFailedIndex !== inspected.index ? "heatmap" : "preview")} alt={`${inspected.filename} 物件預覽`} onError={() => {
            if (!training && run.score_mode === "patch" && heatmapFailedIndex !== inspected.index) setHeatmapFailedIndex(inspected.index);
          }} />
          {heatmapFailedIndex === inspected.index && <p role="status">無法產生此物件的異常熱圖，顯示裁切影像。</p>}
          <figcaption><strong>{inspected.filename}</strong><span>{inspected.label || "未命名類別"} · 物件 {inspected.obj_index + 1} · {verdictLabel(inspected.verdict)} · 異常分數 {inspected.score.toFixed(3)}</span></figcaption>
        </figure>}
      </>}
    </section>
  );
}

const trainingFilters: AnomalyObjectFilters = {};

export function AnomalyTrainingScatter({ modelId, onMarkSelection, onQueueCandidates, disabled }: {
  modelId: string; onMarkSelection: AnomalyMarkSelection; onQueueCandidates: (indices: number[]) => void; disabled: boolean;
}) {
  return <ScoreScatter training run={{ run_id: modelId, revision: 1 }} filters={trainingFilters} onMarkSelection={onMarkSelection} onQueueCandidates={onQueueCandidates} disabled={disabled} />;
}

function ThresholdCost({ run, draftConfirmed }: { run: AnomalyRun; draftConfirmed: Record<string, "good" | "bad" | ""> }) {
  const { language } = useUiLanguage();
  const [ratio, setRatio] = useState(50);
  const [draft, setDraft] = useState("50");
  const [result, setResult] = useState<AnomalyCostCurve | null>(null);
  const [error, setError] = useState("");
  const { run_id: runId, revision } = run;
  useEffect(() => {
    const controller = new AbortController();
    setResult(null);
    setError("");
    void api.anomalyDraftCostCurve(runId, revision, ratio, draftConfirmed, controller.signal).then((value) => {
      if (!controller.signal.aborted) setResult(value);
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "無法載入門檻成本試算。");
    });
    return () => controller.abort();
  }, [runId, revision, ratio, draftConfirmed]);

  const currentResult = result?.revision === revision && result.cost_ratio === ratio ? result : null;
  const curve = currentResult?.curve;
  const draftRatio = Number(draft);
  const validDraft = Number.isInteger(draftRatio) && draftRatio >= 1 && draftRatio <= 1000;
  const best = curve?.best_idx ?? 0;
  const marker: Data[] = curve ? [{
    type: "scatter", mode: "lines+markers", name: "預期相對代價", x: curve.thresholds, y: curve.cost,
    customdata: curve.thresholds.map((_, index) => [curve.fn[index], curve.fp[index], curve.flagged[index]]),
    hovertemplate: "門檻 %{x:.3f}<br>成本 %{y}<br>漏檢 %{customdata[0]} · 誤報 %{customdata[1]}<br>標記 %{customdata[2]}<extra></extra>",
  }, {
    type: "scatter", mode: "markers", name: "最低代價", x: [curve.thresholds[best]], y: [curve.cost[best]],
    marker: { size: 13, symbol: "star", color: "#e45756" },
  }] : [];
  const layout: Partial<Layout> = {
    height: 330, autosize: true, margin: { l: 64, r: 14, t: 24, b: 73 },
    xaxis: { title: { text: "鬆緊（判異常門檻）" } }, yaxis: { title: { text: "預期相對代價" } },
    legend: { orientation: "h", y: -0.23 },
    ...(curve?.current ? {
      shapes: [{ type: "line", x0: curve.current.threshold, x1: curve.current.threshold, y0: 0, y1: 1, yref: "paper", line: { dash: "dash", color: "#64748b" } }],
      annotations: [{ x: curve.current.threshold, y: 1, yref: "paper", text: "目前門檻", showarrow: false, yshift: 8 }],
    } : {}),
  };
  return (
    <details className="anomaly-chart-card anomaly-cost-details" data-testid="anomaly-cost-curve">
      <summary>門檻成本試算{currentResult && !curve ? " · 已確認樣本不足" : ""}</summary>
      <p>用人工確認標籤及目前草稿試算漏檢與誤報的相對代價。試算僅供參考，不會套用門檻。</p>
      {error && <div role="alert">{error}</div>}
      {!error && !currentResult && <p role="status">正在讀取確認標籤…</p>}
      {currentResult && !curve && <p role="status" data-testid="anomaly-cost-insufficient">
        已確認瑕疵 {currentResult.n_bad}／{currentResult.minimum_per_class}、正常 {currentResult.n_good}／{currentResult.minimum_per_class}。兩類各至少 {currentResult.minimum_per_class} 筆才可試算。
      </p>}
      <form className="anomaly-plot-tools" onSubmit={(event) => { event.preventDefault(); if (validDraft && curve) setRatio(draftRatio); }}>
        <label>漏檢：誤報相對成本比
          <input type="number" value={draft} min={1} max={1000} step={1} onChange={(event) => setDraft(event.target.value)} disabled={!curve} />
        </label>
        <button type="submit" className="secondary-action" disabled={!curve || !validDraft || draftRatio === ratio}>更新試算</button>
      </form>
      {curve && <>
        <Plot data={marker} layout={layout} config={plotlyToolbar[language]} useResizeHandler style={{ width: "100%", height: 330 }} />
        <p data-testid="anomaly-cost-recommendation">建議工作點 {curve.thresholds[best].toFixed(3)} · 預期相對代價 {curve.cost[best]}，會標記 {curve.flagged[best]}／{curve.n} 筆確認樣本。</p>
      </>}
    </details>
  );
}

function MethodComparison({ run, draftConfirmed }: { run: AnomalyRun; draftConfirmed: Record<string, "good" | "bad" | ""> }) {
  const { t } = useUiLanguage();
  const [slots, setSlots] = useState<AnomalyMethodSlots>({});
  const [comparison, setComparison] = useState<{ revision: number; inputs: string; value: AnomalyMethodComparison } | null>(null);
  const [opened, setOpened] = useState(false);
  const [groupBy, setGroupBy] = useState("");
  const [metadata, setMetadata] = useState<AnomalyMethodMetadata | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const { run_id: runId, revision } = run;
  const comparisonInputs = JSON.stringify([groupBy, draftConfirmed]);

  useEffect(() => {
    const controller = new AbortController();
    void api.anomalyMethodSlots(controller.signal).then(({ slots }) => {
      if (!controller.signal.aborted) setSlots(slots);
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "無法載入比較結果。");
    });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!opened) return;
    const controller = new AbortController();
    void api.anomalyMethodMetadata(runId, revision, controller.signal).then((result) => {
      if (!controller.signal.aborted) setMetadata(result.metadata);
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : t("Could not load batch metadata.", "無法載入批次 metadata。"));
    });
    return () => controller.abort();
  }, [opened, runId, revision, t]);

  async function joinMetadata(file: File) {
    setBusy(true); setError(""); setComparison(null);
    try {
      if (file.size > 5_000_000) throw new Error(t("Choose a metadata CSV under 5 MB.", "請選擇小於 5 MB 的 metadata CSV。"));
      const { metadata } = await api.joinAnomalyMethodMetadata(runId, revision, await file.text());
      setMetadata(metadata);
      setGroupBy(`metadata:${metadata.fields[0]}`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not match metadata.", "無法比對 metadata。"));
    } finally { setBusy(false); }
  }

  async function update(slot?: AnomalyMethodSlot) {
    setBusy(true);
    setError("");
    setComparison(null);
    try {
      if (slot) {
        const { slots } = await api.pinAnomalyMethod(slot, runId, revision);
        setSlots(slots);
      } else {
        const value = await api.compareAnomalyMethods(runId, revision, groupBy === "folder", groupBy.startsWith("metadata:") ? groupBy.slice("metadata:".length) : undefined, draftConfirmed);
        setComparison({ revision, inputs: comparisonInputs, value });
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "無法比較兩種偵測做法。");
    } finally {
      setBusy(false);
    }
  }

  const current = comparison?.revision === revision && comparison.inputs === comparisonInputs ? comparison.value : null;
  const stats = current?.stats;
  return <details className="anomaly-chart-card" data-testid="anomaly-method-comparison" onToggle={(event) => setOpened(event.currentTarget.open)}>
    <summary>做法比較（A／B）</summary>
    <p>在同一組目標影像先保存 A，再換模型或設定套用偵測並保存 B。比較以目前人工確認的樣本為準。</p>
    <div className="anomaly-plot-tools">
      {(["A", "B"] as const).map((slot) => <button key={slot} type="button" className="secondary-action" disabled={busy} onClick={() => void update(slot)}>
        儲存目前結果為 {slot}
      </button>)}
    </div>
    <dl>{(["A", "B"] as const).map((slot) => {
      const snapshot = slots[slot];
      return <div key={slot}><dt>{slot}</dt><dd>{snapshot
        ? `${snapshot.model_id} · ${snapshot.score_mode} · 門檻 ${snapshot.threshold.toFixed(3)} · ${snapshot.n_objects} 項`
        : "尚未儲存"}</dd></div>;
    })}</dl>
    <div className="anomaly-plot-tools">
      <label>{t("Batch grouping", "批次分組")}<select value={groupBy} disabled={busy} onChange={(event) => { setGroupBy(event.target.value); setComparison(null); }}>
        <option value="">{t("No grouping", "不分組")}</option>
        <option value="folder">{t("Parent folder", "按上層資料夾分組")}</option>
        {metadata?.fields.map((field) => <option key={field} value={`metadata:${field}`}>{field}</option>)}
      </select></label>
      <label>{t("Join a metadata CSV", "匯入批次資料 CSV")}<input type="file" accept=".csv,text/csv" disabled={busy} onChange={(event) => {
        const file = event.target.files?.[0];
        event.target.value = "";
        if (file) void joinMetadata(file);
      }} /></label>
      <button type="button" className="secondary-action" disabled={busy || !slots.A || !slots.B} onClick={() => void update()}>開始比較</button>
    </div>
    {metadata && <div role="status">
      <p>{t(`${metadata.n_matched_images} images matched · ${metadata.n_unmatched_images} images and ${metadata.n_unmatched_rows} CSV rows unmatched.`,
        `已對應 ${metadata.n_matched_images} 張影像 · ${metadata.n_unmatched_images} 張影像及 ${metadata.n_unmatched_rows} 列 CSV 未對應。`)}</p>
      {metadata.warnings.length > 0 && <ul>{metadata.warnings.map((warning, index) => <li key={`${index}-${warning}`}>{warning}</li>)}</ul>}
    </div>}
    {error && <p role="alert">{error}</p>}
    {current && !stats && <p role="status">沒有共同的人工確認樣本可比較。</p>}
    {stats && <div role="status">
      <strong>{stats.verdict === "inconclusive" ? "看不出差異" : `${stats.verdict === "a_better" ? "A" : "B"} 的錯誤率較低`}</strong>
      <p>共同樣本 {stats.n} · 單位 {stats.n_units} · p = {stats.p.toPrecision(4)} · α = {stats.alpha} · 勝率 {(stats.win_rate * 100).toFixed(1)}% · 平手 {stats.n_ties} · 錯誤率差 {(Math.abs(stats.mean_diff) * 100).toFixed(1)} 個百分點</p>
      {stats.reasons.length > 0 && <p>{stats.reasons.join("、")}</p>}
      {current && (current.only_a + current.only_b + current.dropped > 0) && <p>已排除僅 A {current.only_a}、僅 B {current.only_b}、無效 {current.dropped} 項。</p>}
      <small>{t(stats.method, stats.method.replace(" permutation", "置換檢定").replace("Monte Carlo", "蒙地卡羅"))}</small>
    </div>}
  </details>;
}

export default function AnomalyScoreCharts({ run, filters, onQueueCandidates, onAddToCuration, onMarkSelection, disabled, draftConfirmed }: {
  run: AnomalyRun;
  filters: AnomalyObjectFilters;
  onQueueCandidates: (indices: number[]) => void;
  onAddToCuration: (indices: number[]) => void;
  onMarkSelection: AnomalyMarkSelection;
  disabled: boolean;
  draftConfirmed: Record<string, "good" | "bad" | "">;
}) {
  return <>
    <ScoreScatter run={run} filters={filters} onQueueCandidates={onQueueCandidates} onAddToCuration={onAddToCuration} onMarkSelection={onMarkSelection} disabled={disabled} />
    <MethodComparison run={run} draftConfirmed={draftConfirmed} />
    <ThresholdCost run={run} draftConfirmed={draftConfirmed} />
  </>;
}

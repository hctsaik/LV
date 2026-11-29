import { useEffect, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";
import type { Data, Layout, PlotMouseEvent, PlotSelectionEvent } from "plotly.js";
import { api, type AnomalyCostCurve, type AnomalyObjectFilters, type AnomalyProjection, type AnomalyProjectionPoint, type AnomalyRun } from "./api";
import { streamlitTurboColorscale } from "./visualizeChartPresentation";
import "./anomalyScoreCharts.css";

const Plot = createPlotlyComponent(Plotly);
const plotConfig = { responsive: true, displaylogo: false };

function escapePlotText(text: string) {
  return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function verdictLabel(verdict: AnomalyProjectionPoint["verdict"]) {
  return verdict === "bad" ? "異常候選" : "正常候選";
}

function projectionTrace(type: "scatter" | "scattergl", points: AnomalyProjectionPoint[]): Data {
  return {
    type, mode: "markers", x: points.map(({ x }) => x), y: points.map(({ y }) => y),
    customdata: points.map(({ index }) => index),
    text: points.map(({ filename, label, score, verdict }) =>
      `${escapePlotText(filename)}<br>${escapePlotText(label)} · score=${score.toFixed(3)} · ${verdictLabel(verdict)}`),
    hovertemplate: "%{text}<extra></extra>", showlegend: false,
  };
}

function ScoreScatter({ run, filters, onQueueCandidates }: {
  run: AnomalyRun;
  filters: AnomalyObjectFilters;
  onQueueCandidates: (indices: number[]) => void;
}) {
  const [result, setResult] = useState<AnomalyProjection | null>(null);
  const [error, setError] = useState("");
  const [inspectedIndex, setInspectedIndex] = useState<number | null>(null);
  const [selection, setSelection] = useState<number[]>([]);
  const [selectionRevision, setSelectionRevision] = useState(1);
  const [selectionNotice, setSelectionNotice] = useState("");
  const { run_id: runId, revision } = run;
  useEffect(() => {
    const controller = new AbortController();
    setResult(null);
    setError("");
    setSelection([]);
    setSelectionNotice("");
    void api.anomalyRunProjection(runId, revision, filters, controller.signal).then((value) => {
      if (!controller.signal.aborted) setResult(value);
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "無法載入異常分數散點圖。");
    });
    return () => controller.abort();
  }, [runId, revision, filters]);

  const plotted = result?.revision === revision ? result : null;
  const matches = plotted?.points.filter((point) => point.matches_filter) ?? [];
  const dimmed = plotted?.points.filter((point) => !point.matches_filter) ?? [];
  const byId = new Map(matches.map((point) => [point.index, point]));
  const inspected = inspectedIndex == null ? undefined : byId.get(inspectedIndex);
  const candidates = selection.filter((index) => byId.get(index)?.verdict === "bad");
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
      ...projectionTrace(type, dimmed), marker: { size: 6, color: "rgba(150,150,150,0.25)" }, hoverinfo: "skip",
    } as Data);
    if (matches.length) traces.push({
      ...projectionTrace(type, matches),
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
    xaxis: { title: { text: "Component 1" }, gridcolor: "#e5eaf1" },
    yaxis: { title: { text: "Component 2" }, gridcolor: "#e5eaf1" },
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

  return (
    <section className="anomaly-chart-card" aria-labelledby="anomaly-projection-title">
      <h3 id="anomaly-projection-title">異常分數散點圖</h3>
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
        <div className="anomaly-plot" data-testid="anomaly-score-plot">
          <Plot data={traces} layout={layout} config={plotConfig} useResizeHandler style={{ width: "100%", height: 420 }}
            onClick={inspect} onSelected={select} onDeselect={clearSelection} />
        </div>
        <div className="anomaly-plot-tools">
          <label>瀏覽圖上物件
            <select value={inspected?.index ?? ""} onChange={(event) => setInspectedIndex(event.target.value === "" ? null : Number(event.target.value))}
              data-testid="anomaly-projected-point" disabled={!matches.length}>
              <option value="">{matches.length ? "選擇一個物件" : "沒有符合篩選的物件"}</option>
              {matches.map((point) => <option value={point.index} key={point.index}>{point.score.toFixed(3)} · {point.filename} #{point.obj_index + 1}</option>)}
            </select>
          </label>
          {selection.length > 0 && <div className="anomaly-plot-selection" role="group" aria-label="散點選取">
            <span>{selection.length} 點已選取 · {candidates.length} 個異常候選</span>
            <button type="button" className="secondary-action" disabled={!candidates.length} onClick={() => {
              onQueueCandidates(candidates);
              setSelectionNotice(`已選取 ${candidates.length} 個候選。可用下方「加入策展清單」確認送出。`);
            }}>選取這些候選</button>
            <button type="button" className="secondary-action" onClick={clearSelection}>清除框選</button>
          </div>}
        </div>
        {selectionNotice && <p role="status">{selectionNotice}</p>}
        {inspected && <figure className="anomaly-projected-preview" data-testid="anomaly-projected-preview">
          <img src={api.anomalyObjectImageUrl(runId, inspected.index, "preview")} alt={`${inspected.filename} 物件裁切`} />
          <figcaption><strong>{inspected.filename}</strong><span>{inspected.label || "未命名類別"} · 物件 {inspected.obj_index + 1} · {verdictLabel(inspected.verdict)} · 異常分數 {inspected.score.toFixed(3)}</span></figcaption>
        </figure>}
      </>}
    </section>
  );
}

function ThresholdCost({ run }: { run: AnomalyRun }) {
  const [ratio, setRatio] = useState(50);
  const [draft, setDraft] = useState("50");
  const [result, setResult] = useState<AnomalyCostCurve | null>(null);
  const [error, setError] = useState("");
  const { run_id: runId, revision } = run;
  useEffect(() => {
    const controller = new AbortController();
    setResult(null);
    setError("");
    void api.anomalyRunCostCurve(runId, revision, ratio, controller.signal).then((value) => {
      if (!controller.signal.aborted) setResult(value);
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "無法載入門檻成本試算。");
    });
    return () => controller.abort();
  }, [runId, revision, ratio]);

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
      <p>用已保存的人工確認標籤試算漏檢與誤報的相對代價。試算僅供參考，不會套用門檻。</p>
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
        <Plot data={marker} layout={layout} config={plotConfig} useResizeHandler style={{ width: "100%", height: 330 }} />
        <p data-testid="anomaly-cost-recommendation">建議工作點 {curve.thresholds[best].toFixed(3)} · 預期相對代價 {curve.cost[best]}，會標記 {curve.flagged[best]}／{curve.n} 筆確認樣本。</p>
      </>}
    </details>
  );
}

export default function AnomalyScoreCharts({ run, filters, onQueueCandidates }: {
  run: AnomalyRun;
  filters: AnomalyObjectFilters;
  onQueueCandidates: (indices: number[]) => void;
}) {
  return <>
    <ScoreScatter run={run} filters={filters} onQueueCandidates={onQueueCandidates} />
    <ThresholdCost run={run} />
  </>;
}

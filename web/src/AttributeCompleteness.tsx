import { useEffect, useMemo, useRef, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";
import type { Data, Layout, PlotMouseEvent } from "plotly.js";
import {
  api,
  type CompletenessAxis,
  type CompletenessFrequency,
  type CoverageCompletenessCandidateResult,
  type CoverageCompletenessCell,
  type CoverageCompletenessInput,
  type CoverageCompletenessResult,
  type CoverageRun,
} from "./api";
import { useUiLanguage } from "./UiLanguage";
import { plotlyToolbar } from "./plotlyToolbar";

const Plot = createPlotlyComponent(Plotly);

const axisOptions: Array<{ value: CompletenessAxis; label: string }> = [
  { value: "label", label: "類別" },
  { value: "split", label: "資料集(split)" },
  { value: "brightness", label: "亮度" },
  { value: "contrast", label: "對比" },
  { value: "sharpness", label: "銳利度" },
  { value: "aspect", label: "長寬比" },
];

const frequencyOptions: CompletenessFrequency[] = ["高", "中", "低", "不適用"];
const stateColors: Record<CoverageCompletenessCell["state"], string> = {
  "空": "#c0392b",
  "缺": "#e74c3c",
  "偏缺": "#f39c12",
  "健康": "#2ecc71",
  "假完整": "#9b59b6",
  "過多": "#3498db",
  "不適用": "#cbd2dc",
};

function cellKey(x: number, y: number) {
  return `${x}:${y}`;
}

function makeInput(
  axisX: CompletenessAxis,
  axisY: CompletenessAxis,
  bins: number,
  tAbs: number,
  dStar: number,
  frequencies: Record<string, CompletenessFrequency>,
): CoverageCompletenessInput {
  return {
    axis_x: axisX,
    axis_y: axisY,
    bins,
    t_abs: tAbs,
    d_star: dStar,
    frequencies: Object.entries(frequencies).map(([key, frequency]) => {
      const [x, y] = key.split(":").map(Number);
      return { x, y, frequency };
    }),
  };
}

export default function AttributeCompleteness({ run }: { run: CoverageRun }) {
  const { t, language } = useUiLanguage();
  const [axisX, setAxisX] = useState<CompletenessAxis>("label");
  const [axisY, setAxisY] = useState<CompletenessAxis>("brightness");
  const [bins, setBins] = useState(3);
  const [target, setTarget] = useState(10);
  const [dStar, setDStar] = useState(0.6);
  const [grid, setGrid] = useState<CoverageCompletenessResult | null>(null);
  const [frequencies, setFrequencies] = useState<Record<string, CompletenessFrequency>>({});
  const [calibrationDirty, setCalibrationDirty] = useState(false);
  const [activeKey, setActiveKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [candidateFolders, setCandidateFolders] = useState<string[]>([]);
  const [candidateFolderDraft, setCandidateFolderDraft] = useState("");
  const [candidateBusy, setCandidateBusy] = useState(false);
  const [candidateResult, setCandidateResult] = useState<CoverageCompletenessCandidateResult | null>(null);
  const [exportBusy, setExportBusy] = useState(false);
  const requestSequence = useRef(0);
  const candidateSequence = useRef(0);
  const candidatePopover = useRef<HTMLDivElement>(null);
  const appliedFrequencies = useRef<Record<string, CompletenessFrequency>>({});
  const previousRunId = useRef(run.run_id);

  async function calculate(nextFrequencies: Record<string, CompletenessFrequency>) {
    const requestId = ++requestSequence.current;
    setBusy(true);
    setError("");
    try {
      const result = await api.coverageCompleteness(run.run_id, makeInput(
        axisX, axisY, bins, target, dStar, nextFrequencies,
      ));
      if (requestSequence.current !== requestId) return;
      setGrid(result);
      setFrequencies(Object.fromEntries(result.frequency_classes.map((item) => [
        cellKey(item.x, item.y), item.frequency,
      ])));
      appliedFrequencies.current = nextFrequencies;
      setCalibrationDirty(false);
      setActiveKey((current) => result.cells.some((cell) => cellKey(cell.x, cell.y) === current) ? current : "");
    } catch (reason) {
      if (requestSequence.current === requestId) {
        setError(reason instanceof Error ? reason.message : t("Could not calculate the attribute grid.", "無法計算屬性棋盤。"));
      }
    } finally {
      if (requestSequence.current === requestId) setBusy(false);
    }
  }

  useEffect(() => {
    const runChanged = previousRunId.current !== run.run_id;
    if (runChanged) {
      previousRunId.current = run.run_id;
      appliedFrequencies.current = {};
      setFrequencies({});
      setCalibrationDirty(false);
      setActiveKey("");
      setGrid(null);
      setCandidateResult(null);
      ++candidateSequence.current;
      setCandidateBusy(false);
    }
    const requestId = ++requestSequence.current;
    setError("");
    setBusy(true);
    api.coverageCompleteness(run.run_id, makeInput(
      axisX, axisY, bins, target, dStar, appliedFrequencies.current,
    )).then((result) => {
      if (requestSequence.current !== requestId) return;
      setGrid(result);
      setActiveKey((current) => result.cells.some((cell) => cellKey(cell.x, cell.y) === current) ? current : "");
    }).catch((reason: unknown) => {
      if (requestSequence.current === requestId) {
        setGrid(null);
        setError(reason instanceof Error ? reason.message : t("Could not calculate the attribute grid.", "無法計算屬性棋盤。"));
      }
    }).finally(() => {
      if (requestSequence.current === requestId) setBusy(false);
    });
    return () => {
      requestSequence.current += 1;
    };
  }, [run.run_id, axisX, axisY, bins, target, dStar]);

  const activeCell = useMemo(() => grid?.cells.find((cell) => cellKey(cell.x, cell.y) === activeKey) || null,
    [activeKey, grid]);
  const activeRecords = useMemo(() => activeCell
    ? activeCell.sample_indices.flatMap((index) => run.records[index] ? [{ index, record: run.records[index] }] : [])
    : [], [activeCell, run.records]);
  const missingCount = grid
    ? (grid.health.counts["空"] || 0) + (grid.health.counts["缺"] || 0)
    : 0;
  const gapCells = grid?.health.top_gaps.filter((cell) => ["空", "缺", "偏缺"].includes(cell.state)).slice(0, 30) || [];
  const axisLabel = (axis: CompletenessAxis) => axisOptions.find((option) => option.value === axis)?.label || axis;
  const attributeHeatmap = useMemo(() => {
    if (!grid) return null;
    const states = Object.keys(stateColors) as Array<keyof typeof stateColors>;
    const valueForState = new Map(states.map((state, index) => [state, index]));
    const byKey = new Map(grid.cells.map((cell) => [`${cell.x}:${cell.y}`, cell]));
    const z = grid.labels_y.map((_, y) => grid.labels_x.map((__, x) => {
      const cell = byKey.get(`${x}:${y}`);
      return cell ? valueForState.get(cell.state) ?? null : null;
    }));
    const text = grid.labels_y.map((_, y) => grid.labels_x.map((__, x) => {
      const cell = byKey.get(`${x}:${y}`);
      return cell ? `${cell.state}<br>n=${cell.n} / t=${cell.t.toFixed(1)}<br>多樣性 d=${cell.d.toFixed(2)}` : "";
    }));
    const colorscale = states.flatMap((state, index) => {
      const low = index / states.length;
      const high = (index + 1) / states.length;
      return [[low, stateColors[state]], [high - 0.0001, stateColors[state]]];
    });
    const data: Data[] = [{
      type: "heatmap", x: grid.labels_x, y: grid.labels_y, z, text,
      hovertemplate: "%{text}<extra></extra>", colorscale, zmin: 0, zmax: states.length,
      showscale: false, xgap: 3, ygap: 3,
    } as Data];
    const layout: Partial<Layout> = {
      autosize: true, height: 490, margin: { l: 10, r: 10, t: 14, b: 55 },
      xaxis: { title: { text: axisLabel(axisX) }, automargin: true },
      yaxis: { title: { text: axisLabel(axisY) }, autorange: "reversed", automargin: true },
      paper_bgcolor: "#fff", plot_bgcolor: "#fff",
    };
    return { data, layout };
  }, [axisX, axisY, grid]);

  function resetGrid(next: Partial<{ axisX: CompletenessAxis; axisY: CompletenessAxis; bins: number }>) {
    ++requestSequence.current;
    setBusy(false);
    setGrid(null);
    ++candidateSequence.current;
    setCandidateBusy(false);
    setCandidateResult(null);
    appliedFrequencies.current = {};
    setFrequencies({});
    setCalibrationDirty(false);
    if (next.axisX) setAxisX(next.axisX);
    if (next.axisY) setAxisY(next.axisY);
    if (next.bins) setBins(next.bins);
  }

  function changeFrequency(key: string, frequency: CompletenessFrequency) {
    setFrequencies((current) => {
      const next = { ...current };
      if (frequency === "中") delete next[key];
      else next[key] = frequency;
      return next;
    });
    setCalibrationDirty(true);
  }

  async function chooseCandidateFolder() {
    setError("");
    if (!window.cimHost?.chooseFile) {
      setNotice(t("The Native folder picker is not connected. Paste a local folder path below.", "未連線本機選擇器，可在下方貼上資料夾路徑。"));
      return;
    }
    try {
      (await api.chooseNativeFolders()).forEach(addCandidateFolder);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("The candidate folder picker failed.", "無法開啟候選資料夾選擇器。"));
    }
  }

  function addCandidateFolder(value = candidateFolderDraft) {
    const paths = value.split(/[\r\n]+/).map((path) => path.trim()).filter(Boolean);
    if (!paths.length) return;
    setCandidateFolders((current) => [...new Set([...current, ...paths])]);
    setCandidateFolderDraft("");
    ++candidateSequence.current;
    setCandidateResult(null);
    setNotice("");
  }

  async function mineCandidates() {
    if (!grid || !activeCell || !candidateFolders.length) return;
    const requestId = ++candidateSequence.current;
    setCandidateBusy(true);
    setError("");
    setCandidateResult(null);
    try {
      const result = await api.mineCoverageCompletenessCandidates(run.run_id, {
        queryId: crypto.randomUUID(),
        folders: candidateFolders,
        folderGrantIds: api.folderGrantIds(candidateFolders),
        axis_x: axisX,
        axis_y: axisY,
        bins,
        x: activeCell.x,
        y: activeCell.y,
      });
      if (candidateSequence.current !== requestId) return;
      setCandidateResult(result);
      if (!result.total) setError(t("The candidate pool did not contain any readable images.", "候選池沒有可讀取的影像。"));
    } catch (reason) {
      if (candidateSequence.current === requestId) {
        setError(reason instanceof Error ? reason.message : t("Could not retrieve cell candidates.", "無法查找此格的候選。"));
      }
    } finally {
      if (candidateSequence.current === requestId) setCandidateBusy(false);
    }
  }

  async function exportCandidates() {
    if (!candidateResult?.total) return;
    setExportBusy(true);
    try {
      const blob = await api.coverageCompletenessCandidatesCsv(run.run_id, candidateResult.query_id);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "cell_candidates.csv";
      link.click();
      URL.revokeObjectURL(url);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not export the candidate list.", "無法匯出候選清單。"));
    } finally {
      setExportBusy(false);
    }
  }

  return (
    <section className="attribute-completeness" aria-label={t("Attribute completeness grid", "屬性完整度熱力圖")}>
      <div className="attribute-heading">
        <div>
          <h3>{t("Attribute completeness grid", "屬性完整度熱力圖")}</h3>
          <p>{t("One dataset, split into interpretable attribute cells. Embedding diversity flags full cells padded with near-duplicates.", "用可解讀的屬性分格；調整條件後會自動重新計算。多樣性低、樣本量夠的格會標示為假完整。")}</p>
        </div>
      </div>

      <div className="attribute-controls">
        <label>{t("Horizontal axis", "橫軸")}
          <select data-testid="completeness-axis-x" value={axisX} onChange={(event) => resetGrid({ axisX: event.target.value as CompletenessAxis })}>
            {axisOptions.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
          </select>
        </label>
        <label>{t("Vertical axis", "縱軸")}
          <select data-testid="completeness-axis-y" value={axisY} onChange={(event) => resetGrid({ axisY: event.target.value as CompletenessAxis })}>
            {axisOptions.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
          </select>
        </label>
        <label>{t("Continuous bins", "連續屬性分桶數")}
          <input data-testid="completeness-bins" type="number" min={2} max={8} value={bins}
            onChange={(event) => resetGrid({ bins: Math.min(8, Math.max(2, event.target.valueAsNumber || 2)) })} />
        </label>
        <label>{t("Minimum samples per cell", "每格最低樣本量")}
          <input data-testid="completeness-target" type="number" min={1} value={target}
            onChange={(event) => setTarget(Math.max(1, event.target.valueAsNumber || 1))} />
        </label>
        <label>{t("Near-duplicate threshold", "多樣性門檻")}
          <select data-testid="completeness-dstar" value={dStar} onChange={(event) => setDStar(Number(event.target.value))}>
            <option value={0.45}>{t("Relaxed (0.45)", "寬鬆（0.45）")}</option>
            <option value={0.6}>{t("Standard (0.60)", "標準（0.60）")}</option>
            <option value={0.75}>{t("Strict (0.75)", "嚴格（0.75）")}</option>
          </select>
        </label>
      </div>

      {error && <div className="error-banner" role="alert">{error}</div>}
      {notice && <div className="notice-banner" role="status">{notice}</div>}
      {grid && (
        <>
          {busy && <p className="attribute-recalculating" role="status">{t("Updating the grid…", "正在依目前條件重算棋盤…")}</p>}
          <div className="attribute-result-columns">
          <div className="attribute-map-column">
          <div className="coverage-metrics" aria-label={t("Attribute completeness summary", "屬性完整度摘要")}>
            <article><strong data-testid="completeness-health">{grid.health.coverage_health.toFixed(0)}%</strong><span>{t("Coverage Health", "覆蓋健康分數")}</span></article>
            <article><strong data-testid="completeness-missing-count">{missingCount}/{grid.cells.length}</strong><span>{t("Empty / missing cells", "空缺格")}</span></article>
            <article><strong data-testid="completeness-gini">{grid.health.gini.toFixed(2)}</strong><span>{t("Count Gini · 0 is balanced", "不均度 Gini · 0＝各格平均")}</span></article>
            <article><strong data-testid="completeness-fake-ratio">{(grid.health.fake_ratio * 100).toFixed(0)}%</strong><span>{t("Fake-complete cells", "假完整格")}</span></article>
          </div>
          {!grid.calibrated && <p className="attribute-uncalibrated" data-testid="completeness-uncalibrated">{t("Target counts use the uniform assumption. Rare combinations may appear missing until you calibrate their frequency prior.", "目標數採均勻假設。尚未校正真實頻率之前，稀有格可能被判為缺格。")}</p>}

          <figure className="attribute-heatmap" aria-labelledby="attribute-heatmap-title">
            <figcaption>
              <h4 id="attribute-heatmap-title" lang="zh-Hant">{axisLabel(axisX)} × {axisLabel(axisY)}</h4>
              <div className="attribute-legend" role="group" lang="zh-Hant" aria-label="完整度圖例">
                {Object.entries(stateColors).map(([state, color]) => <span key={state}><i aria-hidden="true" style={{ backgroundColor: color }} />{state}</span>)}
              </div>
            </figcaption>
            {attributeHeatmap && <div className="attribute-interactive-plot" aria-label={t("Interactive completeness heatmap", "可互動完整度熱力圖")}>
              <Plot data={attributeHeatmap.data} layout={attributeHeatmap.layout} config={{ ...plotlyToolbar[language], displayModeBar: true }} useResizeHandler
                style={{ width: "100%", height: 490 }} onClick={(event: Readonly<PlotMouseEvent>) => {
                  const point = event.points[0] as unknown as { pointNumber?: number | number[] };
                  const coordinates = point.pointNumber;
                  if (!Array.isArray(coordinates)) return;
                  const cell = grid.cells.find((item) => item.y === Number(coordinates[0]) && item.x === Number(coordinates[1]));
                  if (cell) { setActiveKey(cellKey(cell.x, cell.y)); ++candidateSequence.current; setCandidateBusy(false); setCandidateResult(null); }
                }} />
            </div>}
            <details className="attribute-grid-fallback">
              <summary>{t("View the selectable cell table", "以表格瀏覽並選取格子")}</summary>
              <div className="attribute-heatmap-body">
              <div className="attribute-heatmap-y-axis" lang="zh-Hant">{axisLabel(axisY)}</div>
              <div className="attribute-grid-scroll" role="group" tabIndex={0} aria-labelledby="attribute-heatmap-title">
                <div className="attribute-grid" style={{ gridTemplateColumns: `minmax(66px, 110px) repeat(${grid.labels_x.length}, minmax(100px, 1fr))` }}>
                  {grid.labels_y.map((label, y) => ({ label, y })).reverse().flatMap(({ label, y }) => [
                    <div className="attribute-grid-row-label" key={`y-${y}`}>{label}</div>,
                    ...grid.labels_x.map((_, x) => {
                      const cell = grid.cells.find((item) => item.x === x && item.y === y);
                      if (!cell) return <div key={`missing-${x}-${y}`} />;
                      const key = cellKey(cell.x, cell.y);
                      const targetText = cell.state === "不適用" ? "不適用於計分" : `n=${cell.n} / t=${cell.t.toFixed(1)}`;
                      const diversityText = `多樣性 d=${cell.d.toFixed(2)}`;
                      return (
                        <button
                          type="button"
                          key={key}
                          lang="zh-Hant"
                          data-testid="coverage-completeness-cell"
                          data-index={key}
                          data-count={cell.n}
                          data-state={cell.state}
                          aria-label={`${cell.x_label} × ${cell.y_label}，${cell.state}，${targetText}，${diversityText}`}
                          aria-pressed={activeKey === key}
                          onClick={() => { setActiveKey(key); ++candidateSequence.current; setCandidateBusy(false); setCandidateResult(null); }}
                          style={{ backgroundColor: stateColors[cell.state] }}
                        >
                          <strong>{cell.state}</strong>
                          <span>{targetText}</span>
                          <small>{diversityText}</small>
                        </button>
                      );
                    }),
                  ])}
                  <span aria-hidden="true" />
                  {grid.labels_x.map((label, index) => <div className="attribute-grid-header" key={`x-${index}`}>{label}</div>)}
                  <div className="attribute-heatmap-x-axis" lang="zh-Hant">{axisLabel(axisX)}</div>
                </div>
              </div>
            </div>
            </details>
          </figure>

          <details className="coverage-details attribute-calibration" aria-label={t("Frequency prior calibration", "頻率先驗校正")}>
            <summary>{t("🎚 Real-world frequency prior", "🎚 真實分佈校正（每格頻率先驗）")}</summary>
            <div className="attribute-card-heading">
              <p>{t("High doubles the per-cell target, medium keeps it, low scales it to 0.4, and not applicable removes an impossible combination from the denominator. Unedited cells default to medium.", "高：每格目標加倍。中：維持原目標。低：目標乘以 0.4。不適用：將不存在的組合排除。未調整的格視為中。")}</p>
              <button type="button" data-testid="completeness-apply-calibration" onClick={() => void calculate(frequencies)} disabled={busy || !calibrationDirty}>
                {busy ? t("Applying…", "套用中…") : t("Apply frequency calibration", "套用頻率校正")}
              </button>
            </div>
            <div className="attribute-table-wrap">
              <table>
                <thead><tr><th>{t("Cell", "格")}</th><th>{t("Images", "影像數")}</th><th>{t("Frequency prior", "頻率先驗")}</th></tr></thead>
                <tbody>
                  {grid.cells.map((cell) => {
                    const key = cellKey(cell.x, cell.y);
                    return <tr key={key} data-testid="completeness-frequency-row" data-index={key}>
                      <td>{cell.x_label} × {cell.y_label}</td>
                      <td>{cell.n}</td>
                      <td><select aria-label={t(`Frequency prior ${cell.x_label} × ${cell.y_label}`, `頻率先驗 ${cell.x_label} × ${cell.y_label}`)}
                        data-testid={`completeness-frequency-${cell.x}-${cell.y}`}
                        value={frequencies[key] || "中"}
                        onChange={(event) => changeFrequency(key, event.target.value as CompletenessFrequency)}>
                        {frequencyOptions.map((frequency) => <option value={frequency} key={frequency}>{frequency}</option>)}
                      </select></td>
                    </tr>;
                  })}
                </tbody>
              </table>
            </div>
          </details>
          </div>

          <aside className="attribute-inspector-column" aria-label={t("Cell inspection", "格子檢視")}>
            <section className="attribute-card" aria-label={t("Missing cell worklist", "缺格清單")}>
              <h4>{t("Largest gaps", "缺格清單（缺口大→小）")}</h4>
              {gapCells.length ? <div className="attribute-gap-list">{gapCells.map((cell) => (
                  <button type="button" className="attribute-gap" key={cellKey(cell.x, cell.y)} data-testid="coverage-completeness-gap"
                    onClick={() => { setActiveKey(cellKey(cell.x, cell.y)); ++candidateSequence.current; setCandidateBusy(false); setCandidateResult(null); }}>
                    <span>{cell.x_label} × {cell.y_label}</span>
                    <small>{cell.state} · n={cell.n}/t={cell.t.toFixed(1)} · {t("gap", "缺額")} {cell.shortfall?.toFixed(1)}</small>
                  </button>
              ))}</div> : <p className="coverage-empty-selection">{t("No underfilled cells.", "沒有缺格——每格都達標。")}</p>}
            </section>

            <section className="attribute-card" aria-label={t("Cell samples", "格內樣本")}>
              <div className="attribute-card-heading">
                <h4>{t("Images in selected cell", "檢視格內影像")}</h4>
                {activeCell && <button type="button" className="attribute-close-cell" onClick={() => {
                  setActiveKey("");
                  ++candidateSequence.current;
                  setCandidateBusy(false);
                  setCandidateResult(null);
                }}>{t("✕ Close", "✕ 關閉")}</button>}
              </div>
              {!activeCell ? <>
                <p className="coverage-empty-selection">{t("Select a gap or choose a cell to inspect its images.", "點左方缺格，或從下方挑一格檢視影像。")}</p>
                <label className="attribute-cell-picker">{t("Choose a cell", "挑一格")}
                  <select aria-label={t("Choose a cell", "挑一格")} value={activeKey} onChange={(event) => {
                    setActiveKey(event.target.value);
                    ++candidateSequence.current;
                    setCandidateBusy(false);
                    setCandidateResult(null);
                  }}>
                    <option value="">—</option>
                    {grid.cells.filter((cell) => cell.n > 0).map((cell) => <option key={cellKey(cell.x, cell.y)} value={cellKey(cell.x, cell.y)}>
                      {cell.x_label} × {cell.y_label}（{cell.state} n={cell.n}）
                    </option>)}
                  </select>
                </label>
              </> : <>
                <p className="attribute-cell-summary">{activeCell.x_label} × {activeCell.y_label} · {activeCell.state} · n={activeCell.n}/t={activeCell.t.toFixed(1)} · {t("diversity", "多樣性")} d={activeCell.d.toFixed(2)}</p>
                {activeCell.state === "假完整" && <p className="attribute-fake-note">{t("Full by count, low by diversity; inspect duplicates before adding more images.", "假完整：量夠但多樣性低，多為近重複——建議去重而非再補。")}</p>}
                {activeRecords.length ? (
                  <div className="coverage-gallery attribute-sample-gallery">
                    {activeRecords.slice(0, 30).map(({ index, record }) => (
                      <article className="coverage-image-card" key={index} data-testid="coverage-completeness-sample" data-index={index}>
                        <img src={api.coverageThumbnailUrl(run.run_id, index)} alt={record.filename} loading="lazy" />
                        <strong>{record.filename}</strong>
                        <span className="coverage-image-label">{record.label || t("(unlabeled)", "（未標註）")}</span>
                        <small>{record.split}</small>
                      </article>
                    ))}
                    {activeCell.n > activeCell.sample_indices.length && <p className="coverage-empty-selection">{t(
                      `Showing first ${Math.min(activeCell.sample_indices.length, 30)} of ${activeCell.n} images.`, `共 ${activeCell.n} 張影像，顯示前 ${Math.min(activeCell.sample_indices.length, 30)} 張。`,
                    )}</p>}
                  </div>
                ) : <p className="coverage-empty-selection">{t("This cell has no images.", "此格沒有影像。")}</p>}
              </>}
            </section>

            {activeCell && <>
              <button type="button" className="workspace-secondary attribute-candidate-trigger" aria-haspopup="dialog"
                aria-controls="attribute-candidate-popover" onClick={() => {
                  const popover = candidatePopover.current;
                  if (!popover) return;
                  if (popover.matches(":popover-open")) popover.hidePopover();
                  else popover.showPopover();
                }}>{t("🔎 Retrieve candidates for this cell", "🔎 撈候選補此格")}</button>
              <div ref={candidatePopover} id="attribute-candidate-popover" className="attribute-candidate-popover" popover="auto"
                role="dialog" aria-label={t("Retrieve candidates for this cell", "撈候選補此格")}>
                <h3>{t("Retrieve candidates for this cell", "撈候選補此格")}</h3>
              <div className="attribute-mining">
                <p>{t("Candidate images are ranked by cosine distance to the selected cell centroid. Empty cells use the selected class as a query seed.", "候選影像依與所選格中心的 cosine 距離排序。空格以所選類別作為查詢種子。")}</p>
                <button type="button" className="host-picker" onClick={() => void chooseCandidateFolder()}>
                  <span className="folder-icon" aria-hidden="true">▱</span>{t("Choose candidate folder", "選擇候選池資料夾")}<span className="picker-hint">{t("Native", "本機")}</span>
                </button>
                <label className="field-label" htmlFor="completeness-candidate-folder-path">{t("Candidate pool folders", "候選池資料夾（每行一個）")}</label>
                <div className="folder-input-row">
                  <textarea id="completeness-candidate-folder-path" data-testid="completeness-candidate-folder-path" rows={3}
                    value={candidateFolderDraft} onChange={(event) => setCandidateFolderDraft(event.target.value)}
                    placeholder={t("Paste one folder path per line", "每行貼上一個本機資料夾路徑")} autoComplete="off" />
                  <button type="button" className="add-folder" data-testid="completeness-add-candidate-folder" onClick={() => addCandidateFolder()} aria-label={t("Add candidate pool folder", "加入候選池資料夾")}>+</button>
                </div>
                {candidateFolders.length > 0 && <ul className="folder-list" aria-label={t("Completeness candidate folders", "候選池資料夾")}>
                  {candidateFolders.map((folder) => <li key={folder} title={api.folderTitle(folder)}>
                    <span className="folder-chip-dot" /><span className="folder-chip-name">{api.folderName(folder)}</span>
                    <button type="button" aria-label={t(`Remove candidate folder ${api.folderTitle(folder)}`, `移除候選資料夾 ${api.folderName(folder)}`)} onClick={() => {
                      setCandidateFolders((current) => current.filter((item) => item !== folder));
                      ++candidateSequence.current;
                      setCandidateBusy(false);
                      setCandidateResult(null);
                    }}>×</button>
                  </li>)}
                </ul>}
                <button type="button" data-testid="completeness-mine-candidates" className="run-button"
                  onClick={() => { candidatePopover.current?.hidePopover(); void mineCandidates(); }} disabled={!candidateFolders.length || candidateBusy}>
                  {candidateBusy ? t("Retrieving candidates…", "正在查找候選…") : t("Retrieve candidates for selected cell", "開始撈候選")}
                </button>
              </div>
              </div></>}
            {candidateResult && <section className="attribute-card attribute-candidate-results" aria-label={t("Candidate images", "候選影像")}>
              <div className="attribute-card-heading"><p data-testid="completeness-candidate-count">{t(`${candidateResult.total} candidates · nearest first`, `${candidateResult.total} 筆候選，依距離由近到遠排列`)}</p>
                <button type="button" data-testid="completeness-export-candidates" onClick={() => void exportCandidates()} disabled={exportBusy}>
                  {exportBusy ? t("Preparing CSV…", "正在準備 CSV…") : t("Export candidate CSV", "匯出候選 CSV")}
                </button>
              </div>
              {candidateResult.items.length ? <div className="coverage-gallery attribute-sample-gallery">
                {candidateResult.items.map((item) => <article className="coverage-image-card" key={item.index} data-testid="completeness-candidate" data-index={item.index}>
                  <img src={api.coverageCompletenessCandidateThumbnailUrl(run.run_id, candidateResult.query_id, item.index)} alt={item.filename} loading="lazy" />
                  <strong>{item.filename}</strong>
                  <span className="coverage-image-label">{item.label || t("(unlabeled)", "（未標註）")}</span>
                  <small>{item.split} · {t("cosine distance", "餘弦距離")} {item.distance.toFixed(3)}</small>
                </article>)}
              </div> : <p className="coverage-empty-selection">{t("The candidate pool contains no readable images.", "候選池沒有可讀取的影像。")}</p>}
            </section>}
          </aside>
          </div>
        </>
      )}
      {!grid && !error && <div className="job-status" role="status">{busy ? t("Calculating attribute cells…", "正在計算屬性分格…") : t("Choose the axes to calculate the grid.", "選擇分析條件以計算屬性分格。")}</div>}
      <footer className="attribute-provenance">{t(`Run ${run.run_id.slice(0, 8)} · ${run.records.length} source images · ${run.model_id} feature model`,
        `本次分析 ${run.run_id.slice(0, 8)} · ${run.records.length} 張來源影像 · 特徵模型 ${run.model_id}`)}</footer>
    </section>
  );
}

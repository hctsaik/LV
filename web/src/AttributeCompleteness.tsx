import { useEffect, useMemo, useRef, useState } from "react";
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
  const { t } = useUiLanguage();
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
      setCalibrationDirty(false);
      setActiveKey((current) => result.cells.some((cell) => cellKey(cell.x, cell.y) === current)
        ? current
        : cellKey(result.cells.find((cell) => cell.n > 0)?.x ?? 0, result.cells.find((cell) => cell.n > 0)?.y ?? 0));
    } catch (reason) {
      if (requestSequence.current === requestId) {
        setError(reason instanceof Error ? reason.message : t("Could not calculate the attribute grid.", "無法計算屬性棋盤。"));
      }
    } finally {
      if (requestSequence.current === requestId) setBusy(false);
    }
  }

  useEffect(() => {
    let active = true;
    const requestId = ++requestSequence.current;
    setGrid(null);
    setFrequencies({});
    setCalibrationDirty(false);
    setCandidateResult(null);
    setError("");
    setBusy(true);
    api.coverageCompleteness(run.run_id, {
      axis_x: axisX, axis_y: axisY, bins, t_abs: target, d_star: dStar, frequencies: [],
    }).then((result) => {
      if (!active || requestSequence.current !== requestId) return;
      setGrid(result);
      setActiveKey(cellKey(result.cells.find((cell) => cell.n > 0)?.x ?? 0,
        result.cells.find((cell) => cell.n > 0)?.y ?? 0));
    }).catch((reason: unknown) => {
      if (active && requestSequence.current === requestId) {
        setError(reason instanceof Error ? reason.message : t("Could not calculate the attribute grid.", "無法計算屬性棋盤。"));
      }
    }).finally(() => {
      if (active && requestSequence.current === requestId) setBusy(false);
    });
    return () => {
      active = false;
      requestSequence.current += 1;
    };
  }, [run.run_id]);

  const activeCell = useMemo(() => grid?.cells.find((cell) => cellKey(cell.x, cell.y) === activeKey) || null,
    [activeKey, grid]);
  const activeRecords = useMemo(() => activeCell
    ? activeCell.sample_indices.flatMap((index) => run.records[index] ? [{ index, record: run.records[index] }] : [])
    : [], [activeCell, run.records]);
  const missingCount = grid
    ? (grid.health.counts["空"] || 0) + (grid.health.counts["缺"] || 0)
    : 0;
  const axisLabel = (axis: CompletenessAxis) => axisOptions.find((option) => option.value === axis)?.label || axis;

  function resetGrid(next: Partial<{ axisX: CompletenessAxis; axisY: CompletenessAxis; bins: number }>) {
    ++requestSequence.current;
    setBusy(false);
    setGrid(null);
    setActiveKey("");
    ++candidateSequence.current;
    setCandidateBusy(false);
    setCandidateResult(null);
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
      api.acceptFolderSelection(await window.cimHost.chooseFile()).forEach(addCandidateFolder);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("The candidate folder picker failed.", "無法開啟候選資料夾選擇器。"));
    }
  }

  function addCandidateFolder(value = candidateFolderDraft) {
    const path = value.trim();
    if (!path) return;
    setCandidateFolders((current) => current.includes(path) ? current : [...current, path]);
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
      const blob = await api.coverageCompletenessCandidatesCsv(run.run_id);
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
          <p>{t("One dataset, split into interpretable attribute cells. Embedding diversity flags full cells padded with near-duplicates.", "用可解讀的屬性分格。多樣性低、樣本量夠的格會標示為假完整。")}</p>
        </div>
        <button type="button" data-testid="completeness-recalculate" onClick={() => void calculate(frequencies)} disabled={busy}>
          {busy ? t("Calculating…", "計算中…") : t("Recalculate grid", "重新計算棋盤")}
        </button>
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
            onChange={(event) => { ++requestSequence.current; setBusy(false); setGrid(null); setTarget(Math.max(1, event.target.valueAsNumber || 1)); }} />
        </label>
        <label>{t("Near-duplicate threshold", "多樣性門檻")}
          <select data-testid="completeness-dstar" value={dStar} onChange={(event) => { ++requestSequence.current; setBusy(false); setGrid(null); setDStar(Number(event.target.value)); }}>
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
          </figure>

          <div className="attribute-columns">
            <section className="attribute-card" aria-label={t("Missing cell worklist", "缺格清單")}>
              <h4>{t("Largest gaps", "主要缺格")}</h4>
              {grid.health.top_gaps.length ? grid.health.top_gaps.slice(0, 30).map((cell) => (
                <button type="button" className="attribute-gap" key={cellKey(cell.x, cell.y)} data-testid="coverage-completeness-gap"
                  onClick={() => { setActiveKey(cellKey(cell.x, cell.y)); ++candidateSequence.current; setCandidateBusy(false); setCandidateResult(null); }}>
                  <span>{cell.x_label} × {cell.y_label}</span>
                  <small>{cell.state} · n={cell.n}/t={cell.t.toFixed(1)} · {t("gap", "缺額")} {cell.shortfall?.toFixed(1)}</small>
                </button>
              )) : <p className="coverage-empty-selection">{t("No underfilled cells.", "目前沒有缺格。")}</p>}
            </section>

            <section className="attribute-card" aria-label={t("Cell samples", "格內樣本")}>
              <h4>{t("Images in selected cell", "所選格的影像")}</h4>
              {activeCell && <p className="attribute-cell-summary">{activeCell.x_label} × {activeCell.y_label} · {activeCell.state} · n={activeCell.n}/t={activeCell.t.toFixed(1)} · {t("diversity", "多樣性")} d={activeCell.d.toFixed(2)}</p>}
              {activeCell?.state === "假完整" && <p className="attribute-fake-note">{t("Full by count, low by diversity; inspect duplicates before adding more images.", "數量已足、多樣性偏低。補樣本前請先看是否有近重複。")}</p>}
              {activeRecords.length ? (
                <div className="coverage-gallery attribute-sample-gallery">
                  {activeRecords.map(({ index, record }) => (
                    <article className="coverage-image-card" key={index} data-testid="coverage-completeness-sample" data-index={index}>
                      <img src={api.coverageThumbnailUrl(run.run_id, index)} alt={record.filename} loading="lazy" />
                      <strong>{record.filename}</strong>
                      <span className="coverage-image-label">{record.label || t("(unlabeled)", "（未標註）")}</span>
                      <small>{record.split}</small>
                    </article>
                  ))}
                  {activeCell && activeCell.n > activeCell.sample_indices.length && <p className="coverage-empty-selection">{t(
                    `Showing first ${activeCell.sample_indices.length} of ${activeCell.n} images.`, `共 ${activeCell.n} 張影像，顯示前 ${activeCell.sample_indices.length} 張。`,
                  )}</p>}
                </div>
              ) : <p className="coverage-empty-selection">{t("This cell has no images.", "此格沒有影像。")}</p>}
            </section>
          </div>

          <section className="attribute-card attribute-calibration" aria-label={t("Frequency prior calibration", "頻率先驗校正")}>
            <div className="attribute-card-heading">
              <div><h4>{t("Real-world frequency prior", "現實頻率先驗")}</h4><p>{t("High doubles the per-cell target, medium keeps it, low scales it to 0.4, and not applicable removes an impossible combination from the denominator. Unedited cells default to medium.", "高：每格目標加倍。中：維持原目標。低：目標乘以 0.4。不適用：將不存在的組合排除。未調整的格視為中。")}</p></div>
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
          </section>

          <section className="attribute-card attribute-mining" aria-label={t("Cell candidate pool", "格內候選池")}>
            <h4>{t("Retrieve similar images for this cell", "找與此格相似的影像")}</h4>
            <p>{t("Candidate images are ranked by cosine distance to the selected cell centroid. Empty cells use the selected class as a query seed.", "以候選影像到所選格中心的 cosine 距離排序。空格以同類樣本為查詢種子。")}</p>
            <button type="button" className="host-picker" onClick={() => void chooseCandidateFolder()}>
              <span className="folder-icon" aria-hidden="true">▱</span>{t("Choose candidate folder", "選擇候選資料夾")}<span className="picker-hint">{t("Native", "本機")}</span>
            </button>
            <label className="field-label" htmlFor="completeness-candidate-folder-path">{t("Candidate pool folder", "候選池資料夾")}</label>
            <div className="folder-input-row">
              <input id="completeness-candidate-folder-path" data-testid="completeness-candidate-folder-path"
                value={candidateFolderDraft} onChange={(event) => setCandidateFolderDraft(event.target.value)}
                onKeyDown={(event) => event.key === "Enter" && (event.preventDefault(), addCandidateFolder())}
                placeholder={t("Paste a local folder path", "貼上本機資料夾路徑")} autoComplete="off" />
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
              onClick={() => void mineCandidates()} disabled={!activeCell || !candidateFolders.length || candidateBusy}>
              {candidateBusy ? t("Retrieving candidates…", "正在查找候選…") : t("Retrieve candidates for selected cell", "查找所選格的候選")}
            </button>
            {candidateResult && <>
              <div className="attribute-card-heading"><p data-testid="completeness-candidate-count">{t(`${candidateResult.total} candidates · nearest first`, `${candidateResult.total} 筆候選，依距離由近到遠排列`)}</p>
                <button type="button" data-testid="completeness-export-candidates" onClick={() => void exportCandidates()} disabled={exportBusy}>
                  {exportBusy ? t("Preparing CSV…", "正在準備 CSV…") : t("Export candidate CSV", "匯出候選 CSV")}
                </button>
              </div>
              {candidateResult.items.length ? <div className="coverage-gallery attribute-sample-gallery">
                {candidateResult.items.map((item) => <article className="coverage-image-card" key={item.index} data-testid="completeness-candidate" data-index={item.index}>
                  <img src={api.coverageCompletenessCandidateThumbnailUrl(run.run_id, item.index)} alt={item.filename} loading="lazy" />
                  <strong>{item.filename}</strong>
                  <span className="coverage-image-label">{item.label || t("(unlabeled)", "（未標註）")}</span>
                  <small>{item.split} · {t("cosine distance", "餘弦距離")} {item.distance.toFixed(3)}</small>
                </article>)}
              </div> : <p className="coverage-empty-selection">{t("The candidate pool contains no readable images.", "候選池沒有可讀取的影像。")}</p>}
            </>}
          </section>
        </>
      )}
      {!grid && !error && <div className="job-status" role="status">{busy ? t("Calculating attribute cells…", "正在計算屬性分格…") : t("Choose the axes and recalculate.", "選擇兩軸後重新計算。")}</div>}
      <footer className="attribute-provenance">{t(`Run ${run.run_id.slice(0, 8)} · ${run.records.length} source images · ${run.model_id} feature model`,
        `本次分析 ${run.run_id.slice(0, 8)} · ${run.records.length} 張來源影像 · 特徵模型 ${run.model_id}`)}</footer>
    </section>
  );
}

import Versions from "./CleanLabVersions";
import { PriorityControls } from "./CleanLabPriority";
import CleanLabAudit from "./CleanLabAudit";
import CleanLabTraining from "./CleanLabTraining";
import CleanLabExportPanel from "./CleanLabExportPanel";
import { useEffect, useMemo, useRef, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";
import type { Data, Layout } from "plotly.js";
import { useUiLanguage } from "./UiLanguage";
import { plotlyToolbar } from "./plotlyToolbar";

const Plot = createPlotlyComponent(Plotly);
import {
  api,
  type LabelQualityResult,
  type CleanLabCandidatePage,
  type NeighborSource,
  type RunRecord,
  type VisualizeUnit,
} from "./api";
import CleanLabWorkspace from "./CleanLabWorkspace";

type Props = {
  runId: string;
  modelId: string;
  models: string[];
  unit: VisualizeUnit;
  mode: "classifier" | "detector";
  records: RunRecord[];
  embedded?: boolean;
  predictionFolder?: string;
  visible?: boolean;
  onReturn: () => void;
  onOpenRecord: (index: number) => void;
  onReplaceSelection: (indices: number[]) => void;
  onDirtyChange?: (dirty: boolean, saving: boolean) => void;
};

// Plotly Blues, the same locked 0–100 scale used by the Streamlit heatmap.
const neighborShareColors = [
  [247, 251, 255], [222, 235, 247], [198, 219, 239], [158, 202, 225], [107, 174, 214],
  [66, 146, 198], [33, 113, 181], [8, 81, 156], [8, 48, 107],
] as const;

function heatmapCellStyle(fraction: number) {
  const position = Math.max(0, Math.min(1, fraction)) * (neighborShareColors.length - 1);
  const low = Math.floor(position);
  const high = Math.min(low + 1, neighborShareColors.length - 1);
  const rgb = neighborShareColors[low].map((channel, index) => Math.round(
    channel + (neighborShareColors[high][index] - channel) * (position - low),
  ));
  const linear = rgb.map((channel) => {
    const normalized = channel / 255;
    return normalized <= 0.04045 ? normalized / 12.92 : ((normalized + 0.055) / 1.055) ** 2.4;
  });
  const luminance = linear[0] * 0.2126 + linear[1] * 0.7152 + linear[2] * 0.0722;
  return { backgroundColor: `rgb(${rgb.join(", ")})`, color: luminance > 0.179 ? "#000" : "#fff" };
}

export default function LabelQualityWorkspace({
  runId,
  modelId,
  models,
  unit,
  mode,
  records,
  predictionFolder,
  embedded = false,
  visible = true,
  onReturn,
  onOpenRecord,
  onReplaceSelection,
  onDirtyChange,
}: Props) {
  const { t, language } = useUiLanguage();
  const [activeView, setActiveView] = useState<"confusion" | "suspected">("confusion");
  const [result, setResult] = useState<LabelQualityResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [source, setSource] = useState<NeighborSource>("knn");
  const [priority, setPriority] = useState<CleanLabCandidatePage | null>(null);
  const [priorityError, setPriorityError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [assisted, setAssisted] = useState(false);
  const [cleanlabSession, setCleanlabSession] = useState<{ offset: number; firstUnreviewed: boolean; fromRemaining?: boolean; history?: boolean; rankingId?: string } | null>(null);
  const startButton = useRef<HTMLButtonElement>(null);
  const remainingButton = useRef<HTMLButtonElement>(null);
  const suspectedTab = useRef<HTMLButtonElement>(null);
  const cardButtons = useRef(new Map<number, HTMLButtonElement>());
  const initialCalculation = useRef(false);
  const classesPresent = new Set(records.map((record) => record.label).filter(Boolean));
  const ready = records.length >= 3 && classesPresent.size >= 2;
  const Root = embedded ? "section" : "main";
  const titleId = embedded ? "label-quality-embedded-title" : "label-quality-title";

  const separation = useMemo(() => {
    if (!result) return [];
    return result.classes.map((label, row) => {
      const values = result.confusion[row] || [];
      let rivalIndex = -1;
      let rivalShare = -1;
      values.forEach((value, column) => {
        if (column !== row && value > rivalShare) {
          rivalIndex = column;
          rivalShare = value;
        }
      });
      return {
        label,
        separation: values[row] || 0,
        count: result.counts[row] || 0,
        rival: rivalIndex >= 0 ? result.classes[rivalIndex] : "",
        rivalShare: Math.max(0, rivalShare),
      };
    }).sort((left, right) => left.separation - right.separation).slice(0, 5);
  }, [result]);

  const confusionDirections = useMemo(() => {
    if (!result) return [];
    const directions: Array<{ from: string; to: string; share: number }> = [];
    result.classes.forEach((from, row) => result.classes.forEach((to, column) => {
      if (row !== column && (result.confusion[row]?.[column] || 0) > 0) {
        directions.push({ from, to, share: result.confusion[row][column] });
      }
    }));
    return directions.sort((left, right) => right.share - left.share).slice(0, 8);
  }, [result]);

  async function calculate() {
    setLoading(true);
    setError("");
    setMessage("");
    try {
      setResult(await api.createLabelQualityResult(runId, { model_id: modelId, k: 10 }));
    } catch (reason) {
      setResult(null);
      setError(t(reason instanceof Error ? reason.message : "Label-quality analysis failed.", "標註品質分析失敗。請確認原始資料與目前分析相符後重試。"));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (!ready || initialCalculation.current) return;
    initialCalculation.current = true;
    void calculate();
  }, [ready]);

  useEffect(() => {
    if (source === "knn") return;
    let current = true;
    api.cleanlabCandidates(runId, modelId, 0, 30, { ranking_source: source }).then(page => {
      if (current) setPriority(page);
    }).catch(() => { if (current) setPriorityError(true); });
    return () => { current = false; };
  }, [source, runId, modelId, attempt]);

  function changeSource(next: NeighborSource) {
    setPriority(null);
    setPriorityError(false);
    setMessage("");
    setSource(next);
  }

  const candidates: LabelQualityResult["candidates"] = source === "knn" ? result?.candidates ?? []
    : priority?.candidates.filter(item => "suggested_frac" in item) ?? [];

  const priorityCount = priority?.priority?.after ?? 0;

  function selectSuspected() {
    if (!candidates.length) return;
    const indices = candidates.map((item) => item.index);
    onReplaceSelection(indices);
    setMessage(t(`Selected ${indices.length} suspected ${unit === "object" ? "object(s)" : "record(s)"} in Visualize.`,
      `已用 ${indices.length} ${unit === "object" ? "個疑似標錯物件" : "筆疑似標錯紀錄"}取代資料探索的目前選取。`));
  }

  return (
    <Root className="label-quality-workspace" data-testid="label-quality-workspace" aria-labelledby={cleanlabSession ? "cleanlab-title" : titleId}>
      {cleanlabSession ? <CleanLabWorkspace
        runId={runId}
        modelId={modelId}
        modelRankingId={cleanlabSession.rankingId}
        neighborSource={source}
        neighborRankingId={priority?.ranking_id}
        onSwitchMode={() => {
          setAssisted(!assisted);
          setCleanlabSession(null);
          requestAnimationFrame(() => suspectedTab.current?.focus());
        }}
        initialOffset={cleanlabSession.offset}
        initialHistory={cleanlabSession.history}
        startAtFirstUnreviewed={cleanlabSession.firstUnreviewed}
        onDirtyChange={onDirtyChange}
        onReturnToList={() => {
          setCleanlabSession(null);
          const { firstUnreviewed, offset } = cleanlabSession;
          window.requestAnimationFrame(() => {
            const trigger = cleanlabSession.fromRemaining ? remainingButton.current
              : firstUnreviewed ? startButton.current : cardButtons.current.get(offset);
            (trigger ?? suspectedTab.current)?.focus();
          });
        }}
      /> : <>
      <header className="label-quality-header">
        <div>
          <div className="eyebrow">{t("VISUALIZE · LABEL REVIEW", "資料探索 · 標註覆核")}</div>
          {embedded ? <h2 id={titleId}>類別混淆與疑似標錯</h2> : <h1 id={titleId}>類別混淆與疑似標錯</h1>}
          <p>以這次分析的原始高維特徵找出近鄰。可優先覆核近鄰多數標籤與目前標籤不同的紀錄。</p>
        </div>
        {!embedded && <button type="button" className="secondary-action" onClick={onReturn}>{t("Return to Visualize", "返回資料探索")}</button>}
      </header>

      <Versions runId={runId} modelId={modelId} onRestore={()=>{
        setAssisted(false);changeSource("knn");
      }} />
      <CleanLabAudit key={predictionFolder ?? ""} runId={runId} detector={mode === "detector"} predictionFolder={predictionFolder} />
      {!ready && <p className="label-quality-notice" data-testid="label-quality-insufficient">{t("At least three records from two classes are required.", "至少需要三筆資料，且涵蓋兩個類別。")}</p>}
      {loading && <p className="label-quality-notice" role="status">{t("Calculating label quality…", "正在計算標註品質…")}</p>}
      {error && <div className="label-quality-error" role="alert">{error}<button type="button" onClick={() => void calculate()} disabled={loading}>{t("Retry", "重試")}</button></div>}
      {message && <div className="label-quality-notice" role="status">{message}</div>}

      {result && <>
        <section className="label-quality-summary" data-testid="label-quality-summary" aria-label={t("Label quality summary", "標註品質摘要")}>
          <span><strong>{result.record_count}</strong> {t("records", "筆紀錄")}</span>
          <span><strong>{result.classes.length}</strong> {t("classes", "個類別")}</span>
          <span><strong>{result.mismatch_count}</strong> {t("suspected label issue(s)", "筆疑似標錯")}</span>
          <span>{result.model_id} · {result.unit === "object" ? t("object", "物件") : t("image", "影像")}</span>
        </section>

        <div className="label-quality-tabs" role="group" aria-label={t("Label quality views", "標註品質檢視")}>
          <button type="button" data-testid="label-quality-tab-confusion" aria-pressed={activeView === "confusion"} onClick={() => setActiveView("confusion")}>
            🔀 {t("Class confusion / separation", "類別混淆／分離度")}
          </button>
          <button type="button" ref={suspectedTab} data-testid="label-quality-tab-suspected" aria-pressed={activeView === "suspected"} onClick={() => setActiveView("suspected")}>
            🩹 {t("Suspected mislabeled", "疑似標錯")}
          </button>
        </div>

        <div hidden={activeView !== "confusion"}>
        <div className="label-quality-results-grid">
          <section className="label-quality-matrix-panel" aria-labelledby="label-quality-matrix-title">
            <div className="label-quality-panel-heading">
              <div><div className="eyebrow">{t("FULL-D NEIGHBOR DISTRIBUTION", "原始特徵的近鄰分布")}</div><h2 id="label-quality-matrix-title">類別混淆／分離度</h2></div>
            </div>
            <p className="label-quality-matrix-guide" id="label-quality-matrix-guide">每列是目前標籤的 k 近鄰類別分布。對角線是分離度，其他格是混淆比例。</p>
            <div className="label-quality-interactive-chart" aria-label={t("Interactive class confusion heatmap", "可互動類別混淆熱力圖")}>
              <Plot
                data={[{
                  type: "heatmap", z: result.confusion.map((row) => row.map((value) => value * 100)),
                  x: result.classes, y: result.classes, colorscale: "Blues", zmin: 0, zmax: 100,
                  colorbar: { title: { text: "鄰居%" } },
                  hovertemplate: "標為 %{y}・鄰居是 %{x}:%{z:.1f}%<extra></extra>",
                } as Data]}
                layout={{ autosize: true, height: 380, margin: { l: 10, r: 20, t: 12, b: 50 },
                  yaxis: { autorange: "reversed", automargin: true }, xaxis: { automargin: true },
                  paper_bgcolor: "#fff", plot_bgcolor: "#fff" } as Partial<Layout>}
                config={{ ...plotlyToolbar[language], displayModeBar: true }} useResizeHandler style={{ width: "100%", height: 380 }}
              />
            </div>
            <div className="label-quality-scale" data-testid="label-quality-scale">
              <strong>鄰居 %</strong>
              <div className="label-quality-scale-key" role="img" aria-label="鄰居比例色階，淺藍 0% 到深藍 100%">
                <div className="label-quality-scale-ramp" style={{ backgroundImage: `linear-gradient(to right, ${neighborShareColors.map((rgb) => `rgb(${rgb.join(", ")})`).join(", ")})` }} />
                <div className="label-quality-scale-ticks" aria-hidden="true"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
              </div>
            </div>
            <details className="label-quality-table-details"><summary>查看精確數值表</summary>
            <div className="label-quality-table-scroll" tabIndex={0} role="region" aria-label="類別混淆矩陣">
              <table data-testid="label-quality-confusion-matrix" aria-describedby="label-quality-matrix-guide" style={{ minWidth: `${9 + result.classes.length * 4.5}rem` }}>
                <caption className="chart-sr-only">列為目前標籤，欄為近鄰標籤。數值為近鄰百分比。</caption>
                <colgroup><col className="label-quality-row-axis" /><col span={result.classes.length} /></colgroup>
                <thead><tr><th scope="col">目前標籤 ↓<br />近鄰標籤 →</th>{result.classes.map((label) => <th scope="col" key={label}>{label}</th>)}</tr></thead>
                <tbody>{result.classes.map((label, row) => <tr key={label}>
                  <th scope="row">{label} <small>{result.counts[row]} {t("records", "筆")}</small></th>
                  {result.classes.map((neighborLabel, column) => {
                    const value = result.confusion[row]?.[column] || 0;
                    const percent = `${(value * 100).toFixed(1)}%`;
                    return <td key={neighborLabel} title={`標為 ${label}、近鄰是 ${neighborLabel}：${percent}`} style={heatmapCellStyle(value)} data-diagonal={row === column}>
                      {percent}
                    </td>;
                  })}
                </tr>)}</tbody>
              </table>
            </div>
            </details>
          </section>

          <section className="label-quality-confusion-panel" aria-label={t("Most confused classes", "最難分離的類別")}>
            <div className="label-quality-panel-heading"><div><div className="eyebrow">{t("CLASS SEPARATION", "類別分離度")}</div><h2>最難分離的類別</h2></div></div>
            <ul data-testid="label-quality-separation-list">
              {separation.map((item) => <li key={item.label}>
                <span><strong>{item.label}</strong> · {item.count} {t("records", "筆")}</span>
                <span>{t("separation", "分離度")} {(item.separation * 100).toFixed(1)}% · {t("most confused with", "最常混為")} {item.rival} ({(item.rivalShare * 100).toFixed(1)}%)</span>
              </li>)}
            </ul>
            <h3>最常混淆方向</h3>
            <ol data-testid="label-quality-confusion-directions">
              {confusionDirections.map((item) => <li key={`${item.from}-${item.to}`}><strong>{item.from} → {item.to}</strong>: {(item.share * 100).toFixed(1)}%</li>)}
            </ol>
          </section>
        </div>
        </div>

        <section className="label-quality-candidates" aria-labelledby="label-quality-candidates-title" hidden={activeView !== "suspected"}>
          <div className="label-quality-panel-heading">
            <div><div className="eyebrow">{t("HUMAN REVIEW CANDIDATES", "人工覆核候選")}</div><h2 id="label-quality-candidates-title">疑似標錯</h2></div>
            {!assisted && source === "knn" && <span>{t(`Showing up to ${candidates.length} of ${result.mismatch_count} records where neighbor-majority differs from the current label.`,
              `近鄰多數標籤與目前標籤不同的紀錄共 ${result.mismatch_count} 筆，顯示前 ${candidates.length} 筆。`)}</span>}
          </div>
          <div className="label-quality-tabs" role="group" aria-label={t("Ranking source", "排名來源")}>
            <button type="button" aria-pressed={!assisted} onClick={() => setAssisted(false)}>{t("Neighbors", "近鄰")}</button>
            <button type="button" aria-pressed={assisted} onClick={() => setAssisted(true)}>{t("Local model assistance", "本機模型輔助")}</button>
          </div>
          <CleanLabExportPanel runId={runId} />
          {!assisted && <PriorityControls models={models} source={source} onChange={changeSource} info={priority?.priority} />}
          {assisted ? visible && activeView === "suspected" && <CleanLabTraining runId={runId} modelId={modelId}
            records={records} needsObjects={mode === "detector" && unit !== "object"}
            onReview={(rankingId) => setCleanlabSession({offset: 0, firstUnreviewed: true, rankingId})} />
          : priorityError ? <div className="label-quality-error" role="alert">
            {t("Could not sort candidates. Check the selected models and source files.", "無法排序候選，請檢查模型與來源檔。")}
            <button type="button" onClick={() => { setPriorityError(false); setAttempt(value => value + 1); }}>{t("Retry", "重試")}</button>
          </div> : source !== "knn" && !priority ? <p role="status">{t("Comparing neighbor votes…", "正在比較近鄰投票…")}</p>
          : candidates.length ? <>
            <button type="button" className="primary-action cleanlab-entry-button" data-testid="cleanlab-start"
              ref={startButton} onClick={() => {
                setCleanlabSession({ offset: 0, firstUnreviewed: true });
              }}>{t("Start CleanLab review", "開始 CleanLab 覆核")}</button>
            {priority && priorityCount > 0 && priorityCount < priority.total &&
              <button type="button" className="workspace-secondary cleanlab-entry-button" ref={remainingButton}
                data-testid="cleanlab-start-remaining"
                onClick={() => setCleanlabSession({ offset: priorityCount, firstUnreviewed: false, fromRemaining: true })}>
                {t(`Review remaining candidates from #${priorityCount + 1}`, `從第 ${priorityCount + 1} 筆覆核其餘候選`)}
              </button>}
            <button type="button" className="primary-action" onClick={selectSuspected} data-testid="label-quality-select-candidates">
              {t(`Add top ${candidates.length} suspected ${unit === "object" ? "objects" : "records"} to Visualize selection`,
                `將前 ${candidates.length} 筆疑似標錯加到資料探索`)}
            </button>
            {priority && priority.total > candidates.length && <p className="field-note">
              {t(`Previewing the first ${candidates.length}. Open CleanLab to review all ${priority.total} candidates.`,
                `此處預覽前 ${candidates.length} 筆，進入 CleanLab 可逐頁覆核全部 ${priority.total} 筆。`)}
            </p>}
            <div className="label-quality-candidate-grid" data-testid="label-quality-candidate-grid">
              {candidates.map((item, candidateOffset) => <article className="label-quality-candidate" data-testid="label-quality-candidate"
                data-index={item.index} data-candidate-offset={candidateOffset} key={`${item.index}-${item.own}-${item.suggested}`}>
                <img src={`${window.NATIVEAPP_LOCAL_API || ""}/api/v1/runs/${encodeURIComponent(runId)}/images/${item.index}/${unit === "object" ? "crop" : "thumbnail"}`} alt={item.filename} loading="lazy" />
                <div><strong>{item.own} → {item.suggested}</strong><span>{item.filename}</span><small>{t(
                  `Suggested class in ${(item.suggested_frac * 100).toFixed(0)}% of neighbors · current class ${(item.own_frac * 100).toFixed(0)}%`,
                  `建議類別占近鄰 ${(item.suggested_frac * 100).toFixed(0)}% · 目前類別占 ${(item.own_frac * 100).toFixed(0)}%`)}</small>
                  {item.model_votes && <small>
                    {item.is_priority ? t("Priority", "優先") : t("Standard", "一般")} · {t("Supporting models", "支持模型")} {item.agreeing_models} / {item.model_votes.length}
                    {priority?.priority?.adaptive && ` · ${t("Active threshold", "目前模型門檻")} ≥ ${item.model_votes[0].threshold}%`}</small>}</div>
                <div className="label-quality-candidate-actions">
                  <button type="button" className="secondary-action" ref={(button) => {
                    if (button) cardButtons.current.set(candidateOffset, button);
                    else cardButtons.current.delete(candidateOffset);
                  }} onClick={() => {
                    setCleanlabSession({ offset: candidateOffset, firstUnreviewed: false });
                  }} data-testid="cleanlab-review-candidate">{t("Review this", "覆核此筆")}</button>
                  <button type="button" className="secondary-action" onClick={() => onOpenRecord(item.index)}>{t("Open in Visualize", "在資料探索檢視")}</button>
                </div>
              </article>)}
            </div>
          </> : <>
            <button type="button" className="workspace-secondary" ref={startButton}
              onClick={() => setCleanlabSession({offset: 0, firstUnreviewed: true, history: true})}>
              {t("Review history", "覆核紀錄")}
            </button>
            <p className="label-quality-notice" data-testid="label-quality-no-candidates">{t("No record currently has a different neighbor-majority class.", "目前沒有近鄰多數標籤與原標籤不同的紀錄。")}</p></>}
        </section>
      </>}
      </>}
    </Root>
  );
}

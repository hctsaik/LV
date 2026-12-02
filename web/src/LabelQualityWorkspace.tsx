import { useMemo, useState } from "react";
import { useUiLanguage } from "./UiLanguage";
import {
  api,
  type LabelQualityResult,
  type RunRecord,
  type VisualizeUnit,
} from "./api";

type Props = {
  runId: string;
  modelId: string;
  unit: VisualizeUnit;
  records: RunRecord[];
  onReturn: () => void;
  onOpenRecord: (index: number) => void;
  onAddSelection: (indices: number[]) => void;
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
  unit,
  records,
  onReturn,
  onOpenRecord,
  onAddSelection,
}: Props) {
  const { t } = useUiLanguage();
  const [k, setK] = useState(10);
  const [result, setResult] = useState<LabelQualityResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const classesPresent = new Set(records.map((record) => record.label).filter(Boolean));
  const ready = records.length >= 3 && classesPresent.size >= 2;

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
      setResult(await api.createLabelQualityResult(runId, { model_id: modelId, k }));
    } catch (reason) {
      setResult(null);
      setError(t(reason instanceof Error ? reason.message : "Label-quality analysis failed.", "標註品質分析失敗。請確認原始資料與目前分析相符後重試。"));
    } finally {
      setLoading(false);
    }
  }

  function selectSuspected() {
    if (!result?.candidates.length) return;
    const indices = result.candidates.map((item) => item.index);
    onAddSelection(indices);
    setMessage(t(`Added ${indices.length} suspected ${unit === "object" ? "object(s)" : "record(s)"} to Visualize selection.`,
      `已將 ${indices.length} ${unit === "object" ? "個疑似標錯物件" : "筆疑似標錯紀錄"}加到資料探索的選取項目。`));
  }

  return (
    <main className="label-quality-workspace" data-testid="label-quality-workspace" aria-labelledby="label-quality-title">
      <header className="label-quality-header">
        <div>
          <div className="eyebrow">{t("VISUALIZE · LABEL REVIEW", "資料探索 · 標註覆核")}</div>
          <h1 id="label-quality-title">類別混淆與疑似標錯</h1>
          <p>以這次分析的原始高維特徵找出近鄰。可優先覆核近鄰多數標籤與目前標籤不同的紀錄。</p>
        </div>
        <button type="button" className="secondary-action" onClick={onReturn}>{t("Return to Visualize", "返回資料探索")}</button>
      </header>

      <section className="label-quality-controls" aria-label={t("Label quality settings", "標註品質設定")}>
        <label><span>{t("Model", "模型")}</span><input aria-label={t("Label quality model", "標註品質模型")} value={modelId} readOnly /></label>
        <label><span>{t("Record type", "分析單位")}</span><input aria-label={t("Label quality record type", "標註品質分析單位")} value={unit === "object" ? t("Objects", "物件") : t("Images", "影像")} readOnly /></label>
        <label><span>{t("Neighbors per record", "每筆近鄰數")}</span><input aria-label={t("Label quality K", "標註品質近鄰數 K")} type="number" min={1} max={20} value={k} onChange={(event) => setK(Math.max(1, Math.min(20, Number(event.target.value) || 1)))} disabled={loading} /></label>
        <button type="button" className="primary-action" onClick={() => void calculate()} disabled={!ready || loading} data-testid="label-quality-calculate">
          {loading ? t("Calculating…", "計算中…") : result ? t("Recalculate", "重新計算") : t("Calculate label quality", "計算類別混淆")}
        </button>
      </section>

      {!ready && <p className="label-quality-notice" data-testid="label-quality-insufficient">{t("At least three records from two classes are required.", "至少需要三筆資料，且涵蓋兩個類別。")}</p>}
      {error && <div className="label-quality-error" role="alert">{error}</div>}
      {message && <div className="label-quality-notice" role="status">{message}</div>}

      {result && <>
        <section className="label-quality-summary" data-testid="label-quality-summary" aria-label={t("Label quality summary", "標註品質摘要")}>
          <span><strong>{result.record_count}</strong> {t("records", "筆紀錄")}</span>
          <span><strong>{result.classes.length}</strong> {t("classes", "個類別")}</span>
          <span><strong>{result.mismatch_count}</strong> {t("suspected label issue(s)", "筆疑似標錯")}</span>
          <span>{result.model_id} · K={result.k} · {result.unit === "object" ? t("object", "物件") : t("image", "影像")}</span>
        </section>

        <div className="label-quality-results-grid">
          <section className="label-quality-matrix-panel" aria-labelledby="label-quality-matrix-title">
            <div className="label-quality-panel-heading">
              <div><div className="eyebrow">{t("FULL-D NEIGHBOR DISTRIBUTION", "原始特徵的近鄰分布")}</div><h2 id="label-quality-matrix-title">類別混淆／分離度</h2></div>
            </div>
            <p className="label-quality-matrix-guide" id="label-quality-matrix-guide">每列是目前標籤的 k 近鄰類別分布。對角線是分離度，其他格是混淆比例。</p>
            <div className="label-quality-scale" data-testid="label-quality-scale">
              <strong>鄰居 %</strong>
              <div className="label-quality-scale-key" role="img" aria-label="鄰居比例色階，淺藍 0% 到深藍 100%">
                <div className="label-quality-scale-ramp" style={{ backgroundImage: `linear-gradient(to right, ${neighborShareColors.map((rgb) => `rgb(${rgb.join(", ")})`).join(", ")})` }} />
                <div className="label-quality-scale-ticks" aria-hidden="true"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
              </div>
            </div>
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

        <section className="label-quality-candidates" aria-labelledby="label-quality-candidates-title">
          <div className="label-quality-panel-heading">
            <div><div className="eyebrow">{t("HUMAN REVIEW CANDIDATES", "人工覆核候選")}</div><h2 id="label-quality-candidates-title">疑似標錯</h2></div>
            <span>{t(`Showing up to ${result.candidates.length} of ${result.mismatch_count} records where neighbor-majority differs from the current label.`,
              `近鄰多數標籤與目前標籤不同的紀錄共 ${result.mismatch_count} 筆，顯示前 ${result.candidates.length} 筆。`)}</span>
          </div>
          {result.candidates.length ? <>
            <button type="button" className="primary-action" onClick={selectSuspected} data-testid="label-quality-select-candidates">
              {t(`Add top ${result.candidates.length} suspected ${unit === "object" ? "objects" : "records"} to Visualize selection`,
                `將前 ${result.candidates.length} 筆疑似標錯加到資料探索`)}
            </button>
            <div className="label-quality-candidate-grid" data-testid="label-quality-candidate-grid">
              {result.candidates.map((item) => <article className="label-quality-candidate" data-testid="label-quality-candidate" key={`${item.index}-${item.own}-${item.suggested}`}>
                <img src={`/api/v1/runs/${encodeURIComponent(runId)}/images/${item.index}/thumbnail`} alt={item.filename} loading="lazy" />
                <div><strong>{item.own} → {item.suggested}</strong><span>{item.filename}</span><small>{t(
                  `Suggested class in ${(item.suggested_frac * 100).toFixed(0)}% of neighbors · current class ${(item.own_frac * 100).toFixed(0)}%`,
                  `建議類別占近鄰 ${(item.suggested_frac * 100).toFixed(0)}% · 目前類別占 ${(item.own_frac * 100).toFixed(0)}%`)}</small></div>
                <button type="button" className="secondary-action" onClick={() => onOpenRecord(item.index)}>{t("Open in Visualize", "在資料探索檢視")}</button>
              </article>)}
            </div>
          </> : <p className="label-quality-notice" data-testid="label-quality-no-candidates">{t("No record currently has a different neighbor-majority class.", "目前沒有近鄰多數標籤與原標籤不同的紀錄。")}</p>}
        </section>
      </>}
    </main>
  );
}

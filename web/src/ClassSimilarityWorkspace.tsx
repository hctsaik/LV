import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import {
  api,
  localApiUrl,
  type ClassSimilarityBoxSummary,
  type ClassSimilarityItem,
  type ClassSimilarityMetric,
  type ClassSimilarityResult,
  type ClassSimilarityEvaluationPreview,
  type ClassSimilarityScatterItem,
  type VisualizeUnit,
  type RunRecord,
} from "./api";
import { useChartWidth } from "./useChartWidth";
import { useUiLanguage } from "./UiLanguage";

type Props = {
  runId: string;
  modelId: string;
  unit: VisualizeUnit;
  records: RunRecord[];
  onReturn: () => void;
  onOpenRecord: (index: number) => void;
  onAddSelection: (indices: number[]) => void;
};

const terminalStates = new Set(["completed", "failed", "cancelled"]);

function delay(ms: number) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

function saveBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function PrecisionRecallPlot({ points, operatingPoint }: {
  points: ClassSimilarityEvaluationPreview["precision_recall_curve"];
  operatingPoint: { precision: number | null; recall: number | null } | null;
}) {
  const { t } = useUiLanguage();
  if (points.length < 2) return <p className="class-similarity-empty">{t("A tuning review set with at least one reviewed incorrect and one reviewed correct item is needed for a PR curve.", "調校覆核集須至少包含一筆確認誤標與一筆確認正確的紀錄，才能繪製 PR 曲線。")}</p>;
  const xy = points.map((point) => `${32 + point.recall * 260},${180 - point.precision * 150}`).join(" ");
  return <svg className="class-similarity-pr-plot" viewBox="0 0 320 220" role="img" aria-label={t("Precision recall curve", "精確率與召回率曲線")}>
    {[0, 0.25, 0.5, 0.75, 1].map((tick) => <g key={tick}>
      <line x1={32 + tick * 260} x2={32 + tick * 260} y1="30" y2="180" className="class-similarity-scatter-grid" />
      <line x1="32" x2="292" y1={180 - tick * 150} y2={180 - tick * 150} className="class-similarity-scatter-grid" />
      <text x={32 + tick * 260} y="195" textAnchor="middle" className="class-similarity-pr-label">{tick}</text>
      <text x="26" y={183 - tick * 150} textAnchor="end" className="class-similarity-pr-label">{tick}</text>
    </g>)}
    <line x1="32" y1="30" x2="32" y2="180" className="class-similarity-pr-axis" />
    <line x1="32" y1="180" x2="292" y2="180" className="class-similarity-pr-axis" />
    <polyline points={xy} className="class-similarity-pr-line" />
    {points.map((point, index) => <circle key={`${point.threshold}-${index}`} cx={32 + point.recall * 260} cy={180 - point.precision * 150} r="3" className="class-similarity-pr-point" />)}
    {operatingPoint?.recall != null && operatingPoint.precision != null && <circle
      cx={32 + operatingPoint.recall * 260} cy={180 - operatingPoint.precision * 150} r="5"
      className="class-similarity-operating-point" data-testid="class-similarity-pr-operating-point"
    ><title>{`目前：Recall ${operatingPoint.recall.toFixed(3)}，Precision ${operatingPoint.precision.toFixed(3)}`}</title></circle>}
    <text x="162" y="213" textAnchor="middle" className="class-similarity-pr-label">{t("Recall", "召回率（Recall）")}</text>
    <text x="4" y="22" className="class-similarity-pr-label">{t("Precision", "精確率（Precision）")}</text>
  </svg>;
}

function ScatterPlot({
  items, rows, labels, metric, metricLabel, domain, threshold, candidateIds, selectedIds, selectionMode,
  onInspect, onBoxSelect,
}: {
  items: ClassSimilarityScatterItem[];
  rows: ClassSimilarityBoxSummary[];
  labels: string[];
  metric: ClassSimilarityMetric;
  metricLabel: string;
  domain: [number, number];
  threshold: number | null;
  candidateIds: Set<string>;
  selectedIds: string[];
  selectionMode: "box" | "lasso";
  onInspect: (recordId: string) => void;
  onBoxSelect: (recordIds: string[]) => void;
}) {
  const { t } = useUiLanguage();
  const { ref: plotRef, width } = useChartWidth(800);
  const height = 390;
  const left = width < 540 ? 62 : Math.round(width * 72 / 800);
  const right = Math.round(width * 782 / 800);
  const top = 18;
  const bottom = 342;
  const span = domain[1] - domain[0] || 1;
  const step = (right - left) / Math.max(1, labels.length);
  const classPositions = new Map(labels.map((label, index) => [label, left + (index + 0.5) * step]));
  const xAt = (item: ClassSimilarityScatterItem) => (classPositions.get(item.label || "") ?? left) + item.jitter * step;
  const yAt = (value: number) => bottom - ((value - domain[0]) / span) * (bottom - top);
  const points = items.filter((item) => classPositions.has(item.label || ""));
  const thresholdVisible = threshold !== null && threshold >= domain[0] && threshold <= domain[1];
  const boxHalfWidth = Math.min(32, step * 0.32);
  const maxLabelLength = Math.max(3, Math.floor((step - 4) / 8));
  const startRef = useRef<{ x: number; y: number } | null>(null);
  const draggedRef = useRef(false);
  const pathRef = useRef<Array<{ x: number; y: number }>>([]);
  const [path, setPath] = useState<Array<{ x: number; y: number }>>([]);
  const [drag, setDrag] = useState<{ x1: number; y1: number; x2: number; y2: number } | null>(null);

  function point(event: ReactPointerEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    return { x: (event.clientX - rect.left) * width / rect.width, y: (event.clientY - rect.top) * height / rect.height };
  }

  function pointerDown(event: ReactPointerEvent<SVGSVGElement>) {
    if (event.button !== 0) return;
    const p = point(event);
    startRef.current = p;
    pathRef.current = [p];
    setPath([p]);
    draggedRef.current = false;
    setDrag({ x1: p.x, y1: p.y, x2: p.x, y2: p.y });
  }

  function pointerMove(event: ReactPointerEvent<SVGSVGElement>) {
    if (!startRef.current) return;
    const p = point(event);
    if (!draggedRef.current && Math.abs(p.x - startRef.current.x) + Math.abs(p.y - startRef.current.y) > 5) {
      draggedRef.current = true;
      event.currentTarget.setPointerCapture(event.pointerId);
    }
    setDrag({ x1: startRef.current.x, y1: startRef.current.y, x2: p.x, y2: p.y });
    if (selectionMode === "lasso") {
      pathRef.current = [...pathRef.current, p];
      setPath(pathRef.current);
    }
  }

  function clearDrag() {
    startRef.current = null;
    setDrag(null);
    pathRef.current = [];
    setPath([]);
  }

  function pointerUp(event: ReactPointerEvent<SVGSVGElement>) {
    const start = startRef.current;
    if (!start) return;
    if (draggedRef.current) {
      const end = point(event);
      const x1 = Math.min(start.x, end.x), x2 = Math.max(start.x, end.x);
      const y1 = Math.min(start.y, end.y), y2 = Math.max(start.y, end.y);
      const selected = points.filter((item) => {
        const x = xAt(item), y = yAt(item.value);
        if (selectionMode === "lasso") {
          const polygon = [...pathRef.current, end];
          if (polygon.length < 3) return false;
          let inside = false;
          for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
            const a = polygon[i], b = polygon[j];
            if ((a.y > y) !== (b.y > y) && x < (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x) inside = !inside;
          }
          return inside;
        }
        return x >= x1 && x <= x2 && y >= y1 && y <= y2;
      }).map((item) => item.record_id);
      if (selected.length) onBoxSelect(selected);
      window.setTimeout(() => { draggedRef.current = false; }, 0);
    }
    clearDrag();
  }

  const selected = new Set(selectedIds);
  const tickDigits = Math.max(2, -Math.floor(Math.log10(span / 4)));
  return <svg ref={plotRef} className="class-similarity-scatter" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={t(`${metric} distribution scatter plot`, `${metricLabel}分布散點圖`)}
    onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp} onPointerCancel={clearDrag}>
    <rect width={width} height={height} fill="transparent" />
    {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
      const value = domain[0] + span * fraction;
      const y = yAt(value);
      return <g key={fraction}><line x1={left} x2={right} y1={y} y2={y} className="class-similarity-scatter-grid" /><text x={left - 8} y={y + 4} textAnchor="end" className="class-similarity-scatter-axis">{value.toFixed(tickDigits)}</text></g>;
    })}
    {rows.map((row) => {
      const x = classPositions.get(row.label);
      if (x === undefined || row.q1 === undefined || row.q3 === undefined || row.median === undefined) return null;
      const low = yAt(row.whisker_low ?? row.q1);
      const high = yAt(row.whisker_high ?? row.q3);
      const median = yAt(row.median);
      return <g key={row.label} className="class-similarity-box-summary" data-testid="class-similarity-box-summary">
        <title>{`${row.label} · ${row.n_scored}/${row.n_total} scored · median ${row.median.toFixed(4)}`}</title>
        <line x1={x} x2={x} y1={low} y2={high} className="class-similarity-whisker" />
        <line x1={x - boxHalfWidth / 2} x2={x + boxHalfWidth / 2} y1={low} y2={low} className="class-similarity-whisker-cap" />
        <line x1={x - boxHalfWidth / 2} x2={x + boxHalfWidth / 2} y1={high} y2={high} className="class-similarity-whisker-cap" />
        <rect x={x - boxHalfWidth} y={yAt(row.q3)} width={boxHalfWidth * 2} height={Math.max(1, yAt(row.q1) - yAt(row.q3))} rx="2" className="class-similarity-box" />
        <line x1={x - boxHalfWidth} x2={x + boxHalfWidth} y1={median} y2={median} className="class-similarity-median" />
      </g>;
    })}
    {metric === "margin" && domain[0] <= 0 && domain[1] >= 0 && <line x1={left} x2={right} y1={yAt(0)} y2={yAt(0)} className="class-similarity-scatter-zero" />}
    {thresholdVisible && <g>
      <line x1={left} x2={right} y1={yAt(threshold)} y2={yAt(threshold)} className="class-similarity-scatter-threshold" />
      <text x={right - 4} y={yAt(threshold) < top + 18 ? yAt(threshold) + 15 : yAt(threshold) - 6} textAnchor="end" className="class-similarity-threshold-tag">t={threshold.toFixed(6)}</text>
    </g>}
    {labels.map((label) => <text key={label} x={classPositions.get(label)} y={bottom + 23} textAnchor="middle" className="class-similarity-scatter-axis">
      <title>{label}</title>{label.length > maxLabelLength ? `${label.slice(0, maxLabelLength - 1)}…` : label}
    </text>)}
    {points.map((item) => <circle key={item.record_id} cx={xAt(item)} cy={yAt(item.value)} r={selected.has(item.record_id) ? 5.5 : 4} className={candidateIds.has(item.record_id) ? "class-similarity-scatter-point candidate" : "class-similarity-scatter-point"} data-record-id={item.record_id} onClick={(event) => { event.stopPropagation(); if (!draggedRef.current) onInspect(item.record_id); }}><title>{`${item.label || t("Unclassified", "未分類")} · ${item.value.toFixed(4)} · ${item.record_id}`}</title></circle>)}
    {draggedRef.current && drag && (selectionMode === "lasso"
      ? <polygon points={path.map((p) => `${p.x},${p.y}`).join(" ")} className="class-similarity-scatter-selection" />
      : <rect x={Math.min(drag.x1, drag.x2)} y={Math.min(drag.y1, drag.y2)} width={Math.abs(drag.x2 - drag.x1)} height={Math.abs(drag.y2 - drag.y1)} className="class-similarity-scatter-selection" />)}
    <text x={(left + right) / 2} y={height - 5} textAnchor="middle" className="class-similarity-scatter-axis">類別</text>
    <text transform={`translate(15 ${(top + bottom) / 2}) rotate(-90)`} textAnchor="middle" className="class-similarity-scatter-axis">{metricLabel}</text>
  </svg>;
}

function WorkloadCurve({ points }: { points: Array<{ candidate_n: number; mode: string; threshold: number | null }> }) {
  const { t } = useUiLanguage();
  if (points.length < 2) return null;
  const width = 760, height = 205, left = 56, right = 735, top = 16, bottom = 144;
  const max = Math.max(1, points.at(-1)?.candidate_n ?? 0);
  const ticks = [...new Set([0, Math.round(max / 2), max])];
  const coords = points.map((point, index) => `${left + index * (right - left) / (points.length - 1)},${bottom - point.candidate_n / max * (bottom - top)}`).join(" ");
  return <svg className="class-similarity-workload-plot" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={t("Workload curve", "覆核數量曲線")}>
    {ticks.map((tick) => { const y = bottom - tick / max * (bottom - top); return <g key={tick}><line x1={left} x2={right} y1={y} y2={y} className="class-similarity-scatter-grid" /><text x={left - 7} y={y + 4} textAnchor="end" className="class-similarity-scatter-axis">{tick.toLocaleString()}</text></g>; })}
    <polyline points={coords} className="class-similarity-workload-line" />
    <text x={left} y={bottom + 20} textAnchor="start" className="class-similarity-scatter-axis">無候選</text>
    <text x={right} y={bottom + 20} textAnchor="end" className="class-similarity-scatter-axis">全部可計分</text>
    <text x={(left + right) / 2} y={height - 14} textAnchor="middle" className="class-similarity-scatter-axis">門檻順序 · {points.length - 2} 個不同 margin</text>
    <text transform={`translate(13 ${(top + bottom) / 2}) rotate(-90)`} textAnchor="middle" className="class-similarity-scatter-axis">候選數</text>
  </svg>;
}

export default function ClassSimilarityWorkspace({ runId, modelId, unit, records, onReturn, onOpenRecord, onAddSelection }: Props) {
  const { t } = useUiLanguage();
  const [k, setK] = useState(5);
  const [analysisSplit, setAnalysisSplit] = useState("all");
  const [metric, setMetric] = useState<ClassSimilarityMetric>("margin");
  const [visibleClasses, setVisibleClasses] = useState<string[]>([]);
  const [axisMode, setAxisMode] = useState<"full" | "data">("full");
  const [selectionMode, setSelectionMode] = useState<"box" | "lasso">("box");
  const [onlyCandidates, setOnlyCandidates] = useState(false);
  const [onlyNegative, setOnlyNegative] = useState(false);
  const [confusionFilter, setConfusionFilter] = useState<"tp" | "fp" | "fn" | "tn" | null>(null);
  const [jobId, setJobId] = useState("");
  const [jobState, setJobState] = useState("");
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState<ClassSimilarityResult | null>(null);
  const [error, setError] = useState("");
  const [selected, setSelected] = useState<ClassSimilarityItem | null>(null);
  const [page, setPage] = useState(1);
  const [busy, setBusy] = useState(false);
  const [threshold, setThreshold] = useState(0);
  const [candidateMode, setCandidateMode] = useState<"threshold" | "none" | "all_eligible">("threshold");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [cartBusy, setCartBusy] = useState(false);
  const [cartMessage, setCartMessage] = useState("");
  const [selectionMessage, setSelectionMessage] = useState("");
  const [evaluationScope, setEvaluationScope] = useState<"all" | "selected">("all");
  const [evaluationPurpose, setEvaluationPurpose] = useState<"tuning" | "heldout">("tuning");
  const [evaluationPreview, setEvaluationPreview] = useState<ClassSimilarityEvaluationPreview | null>(null);
  const [evaluationBusy, setEvaluationBusy] = useState(false);
  const [evaluationMessage, setEvaluationMessage] = useState("");
  const [evaluationManifest, setEvaluationManifest] = useState<Record<string, unknown> | null>(null);
  const [reportBusy, setReportBusy] = useState(false);

  const candidateIds = useMemo(() => {
    if (!result || candidateMode === "none") return [];
    return result.items.filter((item) => item.margin !== null && (
      candidateMode === "all_eligible" || item.margin < threshold
    )).map((item) => item.record_id);
  }, [result, candidateMode, threshold]);
  const splits = useMemo(() => [...new Set(records.map((record) => record.split).filter(Boolean))].sort(), [records]);
  const classes = useMemo(() => [...new Set((result?.items || []).map((item) => item.label).filter((label): label is string => Boolean(label)))].sort(), [result]);
  const chartClasses = visibleClasses.length ? visibleClasses : classes;
  const candidateIdSet = useMemo(() => new Set(candidateIds), [candidateIds]);
  const itemById = useMemo(() => new Map((result?.items || []).map((item) => [item.record_id, item])), [result]);
  const visibleMetricValues = useMemo(() => {
    const visibleLabels = new Set(chartClasses);
    return (result?.items || []).filter((item) => visibleLabels.has(item.label || ""))
      .map((item) => item[metric]).filter((value): value is number => value !== null && Number.isFinite(value));
  }, [result, chartClasses, metric]);
  const plotDomain = useMemo<[number, number]>(() => {
    if (axisMode === "full") return metric === "margin" ? [-2, 2] : [-1, 1];
    if (!visibleMetricValues.length) return metric === "margin" ? [-2, 2] : [-1, 1];
    let lo = visibleMetricValues[0], hi = lo;
    for (const value of visibleMetricValues) { lo = Math.min(lo, value); hi = Math.max(hi, value); }
    const pad = Math.max((hi - lo) * 0.05, 1e-4);
    return [lo - pad, hi + pad];
  }, [axisMode, metric, visibleMetricValues]);
  const workloadCurve = useMemo(() => {
    const counts = new Map<number, number>();
    for (const { margin } of result?.items || []) {
      if (margin !== null && Number.isFinite(margin)) counts.set(margin, (counts.get(margin) ?? 0) + 1);
    }
    let candidates = 0;
    const thresholds = [...counts.keys()].sort((a, b) => a - b).map((margin) => {
      // Evaluate the strict threshold just above each distinct margin, as Streamlit does.
      candidates += counts.get(margin) ?? 0;
      return { candidate_n: candidates, mode: "threshold", threshold: margin };
    });
    return [{ candidate_n: 0, mode: "none", threshold: null }, ...thresholds, { candidate_n: candidates, mode: "all_eligible", threshold: null }];
  }, [result]);
  const perClassSummary = useMemo(() => {
    const summary = new Map<string, { label: string; total: number; scored: number; candidates: number }>();
    for (const item of result?.items || []) {
      const label = item.label || "未分類／標籤無效";
      const row = summary.get(label) || { label, total: 0, scored: 0, candidates: 0 };
      row.total += 1;
      if (item.margin !== null) row.scored += 1;
      if (candidateIdSet.has(item.record_id)) row.candidates += 1;
      summary.set(label, row);
    }
    return [...summary.values()].sort((a, b) => a.label.localeCompare(b.label));
  }, [result, candidateIdSet]);
  const rows = useMemo(() => {
    if (!result) return [];
    let filtered = [...result.items];
    if (onlyCandidates) filtered = filtered.filter((item) => candidateIdSet.has(item.record_id));
    if (onlyNegative) filtered = filtered.filter((item) => item.margin !== null && item.margin < 0);
    if (confusionFilter && evaluationPreview?.counts?.confusion_ids) {
      const ids = new Set(evaluationPreview.counts.confusion_ids[confusionFilter] || []);
      filtered = filtered.filter((item) => ids.has(item.record_id));
    }
    return filtered.sort((a, b) => {
      const av = a.margin;
      const bv = b.margin;
      if (av === null && bv === null) return a.index - b.index;
      if (av === null) return 1;
      if (bv === null) return -1;
      return av - bv || a.index - b.index;
    });
  }, [result, onlyCandidates, onlyNegative, confusionFilter, evaluationPreview, candidateIdSet]);
  const eligibleCount = result?.items.filter((item) => item.margin !== null).length || 0;
  const currentPolicy: ClassSimilarityEvaluationPreview["policy"] = {
    mode: candidateMode,
    threshold: candidateMode === "threshold" ? threshold : null,
    comparator: "lt",
    score: "margin",
  };
  const evaluationPreviewIsCurrent = evaluationPreview?.policy.mode === currentPolicy.mode
    && evaluationPreview.policy.threshold === currentPolicy.threshold;
  const heldoutLocked = evaluationPreview?.evaluation?.purpose === "heldout"
    && evaluationPreview.frozen_policy !== null;
  const pendingItems = useMemo(() => {
    if (!evaluationManifest || !evaluationPreview?.evaluation) return [];
    const reviews = Array.isArray(evaluationManifest.reviews) ? evaluationManifest.reviews : [];
    const reviewed = new Map(reviews.filter((row): row is { record_id: string; verdict: string } =>
      typeof row === "object" && row !== null && typeof row.record_id === "string")
      .map((row) => [row.record_id, row.verdict]));
    return evaluationPreview.evaluation.frozen_ids
      .filter((id) => !reviewed.has(id) || reviewed.get(id) === "unreviewed")
      .map((id) => itemById.get(id)).filter((item): item is ClassSimilarityItem => Boolean(item)).slice(0, 20);
  }, [evaluationManifest, evaluationPreview, itemById]);

  useEffect(() => {
    if (!jobId || !evaluationPreview?.evaluation || heldoutLocked || evaluationPreviewIsCurrent) return;
    let cancelled = false;
    const policy = { mode: candidateMode, threshold: candidateMode === "threshold" ? threshold : null, comparator: "lt" as const, score: "margin" as const };
    const timer = window.setTimeout(() => {
      api.previewClassSimilarityEvaluation(jobId, policy).then((preview) => {
        if (!cancelled) setEvaluationPreview(preview);
      }).catch((reason) => {
        if (!cancelled) setEvaluationMessage(reason instanceof Error ? reason.message : "無法評估目前門檻。");
      });
    }, 200);
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [jobId, candidateMode, threshold, evaluationPreview?.evaluation, evaluationPreviewIsCurrent, heldoutLocked]);

  useEffect(() => { setPage(1); }, [onlyCandidates, onlyNegative, confusionFilter, result]);

  async function calculate() {
    if (busy) return;
    setBusy(true);
    setError("");
    setResult(null);
    setSelected(null);
    setSelectedIds([]);
    setCartMessage("");
    setEvaluationPreview(null);
    setEvaluationManifest(null);
    setEvaluationMessage("");
    setPage(1);
    try {
      const created = await api.createClassSimilarityJob(runId, { model_id: modelId, k, analysis_split: analysisSplit });
      setJobId(created.job_id);
      setJobState(created.state);
      for (;;) {
        const status = await api.classSimilarityJob(created.job_id);
        setJobState(status.state);
        setProgress(status.percent);
        if (terminalStates.has(status.state)) {
          if (status.state === "completed" && status.result) {
            setResult(status.result);
            const nextClasses = [...new Set(status.result.items.map((item) => item.label).filter((label): label is string => Boolean(label)))].sort();
            setVisibleClasses(nextClasses.slice(0, 10));
          }
          else if (status.state === "failed") setError(t(status.error?.message || "Class-similarity analysis failed.",
            "類別相似度分析失敗。請確認原始資料後重新分析。"));
          break;
        }
        await delay(160);
      }
    } catch (reason) {
      setError(t(reason instanceof Error ? reason.message : "Class-similarity analysis failed.", "無法計算類別相似度。請重新分析資料後重試。"));
    } finally {
      setBusy(false);
    }
  }

  async function cancel() {
    if (!jobId || !busy) return;
    try {
      await api.cancelClassSimilarityJob(jobId);
      setJobState("cancelling");
    } catch (reason) {
      setError(t(reason instanceof Error ? reason.message : "Could not cancel this analysis.", "無法取消這次分析。"));
    }
  }

  async function addSelectedToCuration() {
    if (!result || !selectedIds.length || cartBusy) return;
    setCartBusy(true);
    setCartMessage("");
    try {
      const selectedSet = new Set(selectedIds);
      const indices = result.items.filter((item) => selectedSet.has(item.record_id)).map((item) => item.index);
      const reason = candidateMode === "threshold"
        ? `類別相似度候選：margin < ${threshold}`
        : candidateMode === "all_eligible" ? "類別相似度：人工選取全部可計分記錄" : "類別相似度：人工選取記錄";
      const response = await api.addCuration(runId, indices, "類別相似度", reason);
      setCartMessage(t(`Added ${response.added}; skipped ${response.skipped} existing item(s).`,
        `已加入 ${response.added} 筆，略過 ${response.skipped} 筆既有紀錄。`));
    } catch (reason) {
      setCartMessage(t(reason instanceof Error ? reason.message : "Could not add the selected records to Curation.", "無法將選取的紀錄加入策展清單。"));
    } finally {
      setCartBusy(false);
    }
  }

  function syncSelectedToVisualize() {
    if (!result || !selectedIds.length) return;
    const selected = new Set(selectedIds);
    const indices = result.items.filter((item) => selected.has(item.record_id)).map((item) => item.index);
    onAddSelection(indices);
    setSelectionMessage(t(`Added ${indices.length} selected item(s) to the Visualize selection.`, `已將 ${indices.length} 筆選取的紀錄加到資料探索。`));
  }

  function addCandidatesToVisualize() {
    if (!result || !candidateIds.length) return;
    const candidates = new Set(candidateIds);
    const indices = result.items.filter((item) => candidates.has(item.record_id)).map((item) => item.index);
    onAddSelection(indices);
    setSelectionMessage(t(`Added ${indices.length} current candidate(s) across all classes to the Visualize selection.`,
      `已將所有類別的 ${indices.length} 筆候選加到資料探索。`));
  }

  function clearPanelSelection() {
    setSelectedIds([]);
    setSelected(null);
    setSelectionMessage(t("Cleared the class-similarity panel selection.", "已清除類別相似度面板的選取。"));
  }

  async function downloadEvaluationTemplate() {
    if (!jobId || evaluationBusy) return;
    setEvaluationBusy(true);
    setEvaluationMessage("");
    try {
      const blob = await api.classSimilarityEvaluationTemplate(jobId, {
        scope: evaluationScope,
        purpose: evaluationPurpose,
        selected_ids: evaluationScope === "selected" ? selectedIds : [],
      });
      saveBlob(blob, "class_similarity_evaluation.json");
      setEvaluationMessage(t(`${evaluationPurpose} template downloaded. Review verdicts in the JSON, then upload it here.`,
        "已下載範本。請在 JSON 填寫覆核結果並上傳。"));
    } catch (reason) {
      setEvaluationMessage(t(reason instanceof Error ? reason.message : "Could not create the review template.", "無法建立覆核範本，請確認所選紀錄。"));
    } finally {
      setEvaluationBusy(false);
    }
  }

  async function importEvaluationFile(file: File | undefined) {
    if (!file || !jobId || evaluationBusy) return;
    setEvaluationBusy(true);
    setEvaluationMessage("");
    try {
      const manifest = JSON.parse(await file.text()) as Record<string, unknown>;
      const preview = await api.importClassSimilarityEvaluation(jobId, manifest, currentPolicy);
      setEvaluationPreview(preview);
      setEvaluationManifest(manifest);
      setEvaluationPurpose(preview.evaluation?.purpose || "tuning");
      if (preview.evaluation?.purpose === "heldout") {
        setCandidateMode(preview.policy.mode);
        if (preview.policy.threshold !== null) setThreshold(preview.policy.threshold);
      }
      setEvaluationMessage(preview.evaluation?.purpose === "heldout"
        ? t("Heldout verdicts validated against the saved operating point and disjoint source groups.", "獨立驗證集已通過資料分離與已儲存門檻的檢查。")
        : t("Tuning review set validated against this Visualize source snapshot.", "調校覆核集已與本次資料快照核對。"));
    } catch (reason) {
      setEvaluationPreview(null);
      setEvaluationManifest(null);
      setEvaluationMessage(t(reason instanceof Error ? reason.message : "Could not validate this review JSON.", "無法驗證覆核 JSON。請確認格式、資料快照與覆核目的。"));
    } finally {
      setEvaluationBusy(false);
    }
  }

  async function switchToTuning() {
    if (!jobId || !evaluationManifest || evaluationBusy) return;
    setEvaluationBusy(true);
    try {
      const manifest = { ...evaluationManifest, purpose: "tuning" };
      const preview = await api.importClassSimilarityEvaluation(jobId, manifest, currentPolicy);
      setEvaluationManifest(manifest);
      setEvaluationPreview(preview);
      setEvaluationPurpose("tuning");
      setEvaluationMessage("已切換為門檻調校資料。此資料不得再作為獨立驗證集。 ");
    } catch (reason) {
      setEvaluationMessage(reason instanceof Error ? reason.message : "無法切換至門檻調校。");
    } finally { setEvaluationBusy(false); }
  }

  async function previewEvaluation() {
    if (!jobId || !evaluationPreview?.evaluation || evaluationBusy) return;
    setEvaluationBusy(true);
    setEvaluationMessage("");
    try {
      setEvaluationPreview(await api.previewClassSimilarityEvaluation(jobId, currentPolicy));
    } catch (reason) {
      setEvaluationMessage(t(reason instanceof Error ? reason.message : "Could not score the current threshold.", "無法評估目前門檻。"));
    } finally {
      setEvaluationBusy(false);
    }
  }

  async function saveOperatingPoint() {
    if (!jobId || !evaluationPreview?.evaluation || evaluationPreview.evaluation.purpose !== "tuning" || evaluationBusy) return;
    setEvaluationBusy(true);
    setEvaluationMessage("");
    try {
      const saved = await api.saveClassSimilarityOperatingPoint(jobId, currentPolicy);
      setEvaluationPreview(saved);
      setEvaluationMessage(t("Current tuning policy saved as the operating point for a disjoint heldout review.", "已儲存目前門檻，可用與調校集分離的資料驗證。"));
    } catch (reason) {
      setEvaluationMessage(t(reason instanceof Error ? reason.message : "Could not save this operating point.", "無法儲存目前門檻。"));
    } finally {
      setEvaluationBusy(false);
    }
  }

  async function restoreOperatingPoint() {
    const frozen = evaluationPreview?.frozen_policy;
    if (!jobId || !frozen || evaluationBusy) return;
    setEvaluationBusy(true);
    setEvaluationMessage("");
    try {
      const policy = frozen.policy;
      setCandidateMode(policy.mode);
      if (policy.threshold !== null) setThreshold(policy.threshold);
      setEvaluationPreview(await api.previewClassSimilarityEvaluation(jobId, policy));
      setEvaluationMessage(t("Saved operating point restored.", "已還原儲存的門檻。"));
    } catch (reason) {
      setEvaluationMessage(t(reason instanceof Error ? reason.message : "Could not restore this operating point.", "無法還原儲存的門檻。"));
    } finally {
      setEvaluationBusy(false);
    }
  }

  async function exportReport(scope: "all" | "candidates" | "selected", format: "csv" | "json") {
    if (!jobId || reportBusy || (scope === "selected" && !selectedIds.length)) return;
    setReportBusy(true);
    setEvaluationMessage("");
    try {
      const blob = await api.classSimilarityReport(jobId, {
        scope,
        selected_ids: scope === "selected" ? selectedIds : [],
        policy: currentPolicy,
        format,
      });
      saveBlob(blob, `class_similarity_${scope}.${format}`);
    } catch (reason) {
      setEvaluationMessage(t(reason instanceof Error ? reason.message : "Could not export class-similarity evidence.", "無法匯出類別相似度證據。"));
    } finally {
      setReportBusy(false);
    }
  }

  const metricLabels: Record<ClassSimilarityMetric, string> = {
    margin: t("margin（same − other）", "差值（同類 − 異類）"),
    same: t("同類 Top-K 平均 cosine", "同類前 K 名平均餘弦相似度"),
    other: t("最接近異類 Top-K 平均 cosine", "最相近異類前 K 名平均餘弦相似度"),
  };

  const unavailableReasons: Record<string, string> = {
    no_evaluation: "尚未上傳覆核資料",
    source_unverified: "未能確認來源資料",
    empty_e0: "覆核範圍沒有紀錄",
    ids_not_in_universe: "部分覆核紀錄不屬於這次分析",
    incomplete_binary_verdicts: "已覆核的紀錄缺少確認誤標或確認正確的判定",
    e_empty: "尚無可用的覆核判定",
  };
  const unavailableReason = evaluationPreview?.counts?.unavailable_reason;
  const statusName = (status: string) => t(status, ({
    ok: "可計分", unscorable: "無法計分", invalid: "資料無效",
  } as Record<string, string>)[status] || "無法計分");
  const activeThreshold = metric === "margin" && candidateMode === "threshold" ? threshold : null;
  const scatterItems = result?.scatter_items[metric].filter((item) => chartClasses.includes(item.label || "")) ?? [];

  return (
    <main className="class-similarity-workspace" data-testid="class-similarity-workspace" aria-labelledby="class-similarity-title">
      <header className="class-similarity-header">
        <div>
          <div className="eyebrow">{t("VISUALIZE · REVIEW EVIDENCE", "資料探索 · 覆核證據")}</div>
          <h1 id="class-similarity-title">類別相似度分布</h1>
          <p>以這次分析的原始高維特徵，比較同類與最相近異類的近鄰。若同類相似度較低，可優先覆核該筆標註。</p>
        </div>
        <button type="button" className="secondary-action" onClick={onReturn}>{t("Return to Visualize", "返回資料探索")}</button>
      </header>

      <section className="class-similarity-controls" aria-label={t("Class similarity settings", "類別相似度設定")}>
        <label><span>{t("Model", "模型")}</span><input aria-label={t("Class similarity model", "類別相似度模型")} value={modelId} readOnly /></label>
        <label><span>{t("Record type", "分析單位")}</span><input aria-label={t("Class similarity record type", "類別相似度分析單位")} value={unit === "object" ? t("Objects", "物件") : t("Images", "影像")} readOnly /></label>
        <label><span>{t("Analysis split", "分析分割")}</span>
          <select aria-label={t("Class similarity split", "類別相似度分割")} value={analysisSplit} onChange={(event) => setAnalysisSplit(event.target.value)} disabled={busy}>
            <option value="all">{t("All splits", "所有分割")}</option>
            {splits.map((split) => <option key={split} value={split}>{split}</option>)}
          </select>
        </label>
        <label><span>{t("Top-K per class", "每類前 K 個近鄰")}</span>
          <input aria-label={t("Class similarity K", "類別相似度近鄰數 K")} type="number" min={1} max={20} value={k} disabled={busy} onChange={(event) => setK(Math.max(1, Math.min(20, Number(event.target.value) || 1)))} />
        </label>
        <button type="button" className="primary-action" onClick={() => void calculate()} disabled={busy || !records.length}>{t("Calculate class similarity", "計算類別相似度")}</button>
        {busy && <button type="button" className="secondary-action" onClick={() => void cancel()}>{t("Cancel", "取消")}</button>}
      </section>

      {busy && <div className="class-similarity-progress" role="status">{t(`Calculating local feature similarities · ${progress}%`, `正在計算原始特徵相似度 · ${progress}%`)}</div>}
      {jobState === "cancelled" && <div className="class-similarity-progress" role="status">{t("Analysis cancelled.", "分析已取消。")}</div>}
      {error && <div className="class-similarity-error" role="alert">{error}</div>}

      {result && (
        <>
          <section className="class-similarity-summary" data-testid="class-similarity-summary" aria-label={t("Analysis summary", "分析摘要")}>
            <span><strong>{result.summary.valid_count.toLocaleString()}</strong> {t("eligible", "筆符合條件")}</span>
            <span><strong>{result.summary.excluded_count.toLocaleString()}</strong> {t("excluded", "筆排除")}</span>
            <span><strong>{result.summary.input_count.toLocaleString()}</strong> {t("analyzed", "筆分析紀錄")}</span>
            <span>{result.model_id} · K={result.k} · {result.unit === "object" ? t("object", "物件") : t("image", "影像")}</span>
          </section>

          <section className="class-similarity-chart-panel" aria-labelledby="class-similarity-chart-title">
            <div className="class-similarity-panel-heading">
              <div><h2 id="class-similarity-chart-title">依類別比較相似度</h2></div>
              <label><span>{t("Measure", "指標")}</span><select aria-label={t("Class similarity measure", "類別相似度指標")} value={metric} onChange={(event) => setMetric(event.target.value as ClassSimilarityMetric)}>
                {(Object.keys(metricLabels) as ClassSimilarityMetric[]).map((key) => <option value={key} key={key}>{metricLabels[key]}</option>)}
              </select></label>
            </div>
            <div className="class-similarity-chart-controls">
              <label><span>{t("Visible classes \u00b7 up to 10", "顯示類別（最多 10 個）")}</span><select aria-label={t("Visible classes", "顯示類別")} multiple size={Math.max(2, Math.min(6, classes.length))} value={visibleClasses} onChange={(event) => {
                const next = Array.from(event.currentTarget.selectedOptions).map((option) => option.value);
                setVisibleClasses(next.slice(0, 10));
              }}>{classes.map((label) => <option key={label} value={label}>{label}</option>)}</select></label>
              <label><span>{t("Y-axis range", "Y 軸範圍")}</span><select aria-label={t("Class similarity axis range", "類別相似度 Y 軸範圍")} value={axisMode} onChange={(event) => setAxisMode(event.target.value as "full" | "data")}>
                <option value="full">{t("Full metric range", "指標完整範圍")}</option><option value="data">{t("Visible data range", "依顯示資料縮放")}</option>
              </select></label>
              <button type="button" className="secondary-action" onClick={() => setAxisMode("full")}>{t("Reset full range", "重設完整範圍")}</button>
              <label><span>{t("Selection", "選取方式")}</span><select aria-label={t("Selection mode", "選取方式")} value={selectionMode} onChange={(event) => setSelectionMode(event.target.value as "box" | "lasso")}>
                <option value="box">{t("Box", "框選")}</option><option value="lasso">{t("Lasso", "套索")}</option>
              </select></label>
            </div>
            <p className="class-similarity-empty">{visibleClasses.length ? t(`Showing ${visibleClasses.length} class(es); analysis and candidate counts still use all records.`, `圖表顯示 ${visibleClasses.length} 個類別。分析與候選統計以全體紀錄計算。`) : t("No class filter is selected; showing every class.", "目前顯示所有類別。")}</p>
            <div className="class-similarity-chart-key">
              <span>箱型圖使用全量 · 散點顯示 {scatterItems.length.toLocaleString()}/{visibleMetricValues.length.toLocaleString()}</span>
              <span><i className="similarity-record-swatch" aria-hidden="true" />資料點</span>
              <span><i className="similarity-candidate-swatch" aria-hidden="true" />覆核候選</span>
            </div>
            {activeThreshold !== null && (activeThreshold < plotDomain[0] || activeThreshold > plotDomain[1]) &&
              <p className="class-similarity-threshold-outside" role="status">門檻 {activeThreshold.toFixed(6)} 在目前圖表範圍外。</p>}
            <ScatterPlot
              items={scatterItems}
              rows={result.summaries[metric]}
              labels={chartClasses}
              metric={metric}
              metricLabel={metricLabels[metric]}
              domain={plotDomain}
              threshold={activeThreshold}
              candidateIds={candidateIdSet}
              selectedIds={selectedIds}
              selectionMode={selectionMode}
              onInspect={(recordId) => setSelected(itemById.get(recordId) || null)}
              onBoxSelect={(recordIds) => setSelectedIds((current) => [...new Set([...current, ...recordIds])])}
            />
            <p className="class-similarity-chart-instructions">拖曳框選或套索可加入多個資料點。點一下可查看對應紀錄。</p>
            <details className="class-similarity-class-summary">
              <summary>{t("Per-class candidate summary", "各類候選摘要")}</summary>
              <table><thead><tr><th>{t("Class", "類別")}</th><th>{t("Records", "紀錄")}</th><th>{t("Scored", "有分數")}</th><th>{t("Candidates", "候選")}</th><th>{t("Candidate ratio", "候選比例")}</th></tr></thead>
                <tbody>{perClassSummary.map((row) => <tr key={row.label}><td>{row.label}</td><td>{row.total}</td><td>{row.scored}</td><td>{row.candidates}</td><td>{row.scored ? `${(row.candidates / row.scored * 100).toFixed(1)}%` : "—"}</td></tr>)}</tbody>
              </table>
            </details>
          </section>

          <section className="class-similarity-threshold-panel" aria-label={t("Threshold candidate preview", "依門檻預覽候選")}>
            <div className="class-similarity-panel-heading"><div><div className="eyebrow">{t("HUMAN REVIEW QUEUE", "人工覆核佇列")}</div><h2>{t("Threshold preview", "門檻預覽")}</h2></div><span>{heldoutLocked ? t("Heldout threshold is locked to the saved operating point.", "獨立驗證沿用已儲存的門檻。") : t("Precision / Recall unavailable without a verified review set.", "上傳並驗證覆核資料後，可查看精確率與召回率。")}</span></div>
            <div className="class-similarity-threshold-controls">
              <label><span>{t("Margin threshold", "相似度差值門檻")}</span><input aria-label={t("Class similarity threshold", "類別相似度門檻")} type="number" min={-2} max={2} step="any" value={threshold} disabled={candidateMode !== "threshold" || heldoutLocked} onChange={(event) => { const value = Number(event.target.value); if (Number.isFinite(value) && value >= -2 && value <= 2) setThreshold(value); }} /></label>
              <input aria-label={t("Class similarity threshold slider", "類別相似度門檻滑桿")} type="range" min={-2} max={2} step={0.01} value={threshold} disabled={candidateMode !== "threshold" || heldoutLocked} onChange={(event) => setThreshold(Number(event.target.value))} />
              <button type="button" className={candidateMode === "none" ? "active" : ""} onClick={() => setCandidateMode("none")} disabled={heldoutLocked}>{t("No candidates", "不選候選")}</button>
              <button type="button" className={candidateMode === "all_eligible" ? "active" : ""} onClick={() => setCandidateMode("all_eligible")} disabled={heldoutLocked}>{t("All scored", "選取全部可計分紀錄")}</button>
              <button type="button" className="secondary-action" onClick={() => { setCandidateMode("threshold"); setThreshold(0); }} disabled={heldoutLocked}>{t("Reset threshold", "重設門檻")}</button>
            </div>
            <p className="class-similarity-candidate-count" data-testid="class-similarity-candidate-count">
              {candidateIds.length.toLocaleString()} {t("candidates", "筆候選")} · {eligibleCount ? (candidateIds.length / eligibleCount * 100).toFixed(1) : "0.0"}% {t("of scored records", "的已計分紀錄")} · {result.items.length - eligibleCount} {t("unscored", "筆未計分")}
            </p>
            {metric !== "margin" && <p className="class-similarity-empty">{t(`Candidates still use margin < threshold; the selected plot shows ${metricLabels[metric]}.`, `候選依差值是否低於門檻判定。目前圖表顯示${metricLabels[metric]}。`)}</p>}
            <div className="class-similarity-selection-actions">
              <button type="button" className="secondary-action" onClick={() => setSelectedIds(candidateIds)}>{t(`Select current candidates (${candidateIds.length})`, `選取目前候選（${candidateIds.length}）`)}</button>
              <button type="button" className="secondary-action" onClick={() => setSelectedIds([])} disabled={!selectedIds.length}>{t(`Clear selection (${selectedIds.length})`, `清除選取（${selectedIds.length}）`)}</button>
              <button type="button" className="primary-action" onClick={() => void addSelectedToCuration()} disabled={!selectedIds.length || cartBusy}>{cartBusy ? t("Adding…", "加入中…") : t("Add selected to Curation", "將選取紀錄加入策展清單")}</button>
            </div>
            {cartMessage && <div className="class-similarity-progress" role="status">{cartMessage}</div>}
            <div className="class-similarity-selection-actions">
              <button type="button" className="secondary-action" onClick={syncSelectedToVisualize} disabled={!selectedIds.length}>{t(`Sync selected to Visualize (${selectedIds.length})`, `將選取紀錄加到資料探索（${selectedIds.length}）`)}</button>
              <button type="button" className="secondary-action" onClick={addCandidatesToVisualize} disabled={!candidateIds.length}>{t(`Add all candidates to Visualize selection (${candidateIds.length})`, `將所有候選加到資料探索（${candidateIds.length}）`)}</button>
              <button type="button" className="secondary-action" onClick={clearPanelSelection} disabled={!selectedIds.length && !selected}>{t("Clear panel selection", "清除此面板的選取")}</button>
            </div>
            {selectionMessage && <div className="class-similarity-progress" role="status">{selectionMessage}</div>}
          </section>

          <section className="class-similarity-workload-panel" aria-labelledby="class-similarity-workload-title">
            <div className="class-similarity-panel-heading"><div><div className="eyebrow">{t("REVIEW VOLUME", "覆核量")}</div><h2 id="class-similarity-workload-title">{t("Workload curve \u00b7 threshold to candidate count", "各門檻對應的候選數")}</h2></div><span>{eligibleCount.toLocaleString()} {t("scored records", "筆紀錄有分數")}</span></div>
            <WorkloadCurve points={workloadCurve} />
          </section>

          <section className="class-similarity-evaluation" aria-labelledby="class-similarity-evaluation-title">
            <div className="class-similarity-panel-heading">
              <div><div className="eyebrow">{t("VERIFIED HUMAN REVIEW", "人工覆核結果")}</div><h2 id="class-similarity-evaluation-title">{t("Evaluation and evidence export", "評估與證據匯出")}</h2></div>
              <span>{t("Review verdicts stay attached to this source snapshot.", "覆核結果會與這次的資料快照配對。")}</span>
            </div>
            <p>{t("Download a frozen JSON template, label each item as incorrect, correct, unresolved, or unreviewed, then upload it to measure review coverage and threshold Precision / Recall.", "下載固定範圍的 JSON 範本，將每筆標記為誤標、正確、待裁決或尚未覆核，然後上傳以計算覆核率、精確率與召回率。")}</p>
            <div className="class-similarity-evaluation-controls">
              <label><span>{t("Template population", "範本範圍")}</span><select aria-label={t("Evaluation template scope", "覆核範本範圍")} value={evaluationScope} onChange={(event) => setEvaluationScope(event.target.value as "all" | "selected")}>
                <option value="all">{t("All eligible records", "全部符合條件的紀錄")}</option><option value="selected">{t(`Selected records (${selectedIds.length})`, `選取的紀錄（${selectedIds.length}）`)}</option>
              </select></label>
              <label><span>{t("Review purpose", "覆核目的")}</span><select aria-label={t("Evaluation purpose", "評估目的")} value={evaluationPurpose} onChange={(event) => setEvaluationPurpose(event.target.value as "tuning" | "heldout")}>
                <option value="tuning">{t("Tune threshold", "調校門檻")}</option><option value="heldout">{t("Heldout verification", "以獨立資料驗證")}</option>
              </select></label>
              <button type="button" className="secondary-action" onClick={() => void downloadEvaluationTemplate()} disabled={evaluationBusy || (evaluationScope === "selected" && !selectedIds.length)}>{t("Download evaluation template", "下載覆核範本")}</button>
              <label className="class-similarity-file-input"><span>{t("Upload reviewed JSON", "上傳覆核結果 JSON")}</span><input aria-label={t("Upload class similarity evaluation JSON", "上傳類別相似度覆核結果 JSON")} type="file" accept="application/json,.json" disabled={evaluationBusy} onChange={(event) => { void importEvaluationFile(event.target.files?.[0]); event.currentTarget.value = ""; }} /></label>
              {heldoutLocked && <button type="button" className="secondary-action" disabled={evaluationBusy} onClick={() => void switchToTuning()}>將此覆核集用於門檻調校</button>}
              {evaluationPreview?.evaluation && <button type="button" className="secondary-action" onClick={() => void previewEvaluation()} disabled={evaluationBusy}>{evaluationBusy ? t("Calculating…", "計算中…") : t("Evaluate current threshold", "評估目前門檻")}</button>}
              {evaluationPreview?.evaluation?.purpose === "tuning" && <button type="button" className="secondary-action" onClick={() => void saveOperatingPoint()} disabled={evaluationBusy || evaluationPreview.counts?.status !== "ready"}>{t("Save operating point", "儲存目前門檻")}</button>}
              {evaluationPreview?.frozen_policy && <button type="button" className="secondary-action" onClick={() => void restoreOperatingPoint()} disabled={evaluationBusy}>{t("Restore saved operating point", "還原已儲存門檻")}</button>}
            </div>
            {evaluationMessage && <div className="class-similarity-progress" role="status">{evaluationMessage}</div>}
            {evaluationPreview?.evaluation && <div className="class-similarity-evaluation-results" data-testid="class-similarity-evaluation-results">
              <div className="class-similarity-evaluation-metrics">
                <span><strong>{evaluationPreview.evaluation.pending_n}</strong> {t("pending", "筆待覆核")} / {evaluationPreview.evaluation.frozen_ids.length} {t("frozen", "筆固定紀錄")}</span>
                <span><strong>{evaluationPreview.summary.candidate_n}</strong> {t("candidates", "筆候選")} / {evaluationPreview.summary.eligible_n} {t("scored", "筆可計分")}</span>
                <span><strong>{evaluationPreview.counts?.coverage === null || evaluationPreview.counts?.coverage === undefined ? "—" : `${(evaluationPreview.counts.coverage * 100).toFixed(1)}%`}</strong> {t("review coverage", "覆核率")}</span>
                <span><strong>{evaluationPreview.counts?.precision === null || evaluationPreview.counts?.precision === undefined ? "—" : evaluationPreview.counts.precision.toFixed(3)}</strong> {t("precision", "精確率")}</span>
                <span><strong>{evaluationPreview.counts?.recall === null || evaluationPreview.counts?.recall === undefined ? "—" : evaluationPreview.counts.recall.toFixed(3)}</strong> {t("recall", "召回率")}</span>
              </div>
              {pendingItems.length > 0 && <div aria-label="待覆核紀錄">
                <strong>待覆核紀錄（最多顯示 20 筆）</strong>
                {pendingItems.map((item) => <button type="button" className="secondary-action" key={item.record_id} onClick={() => {
                  setSelected(item);
                  document.getElementById("class-similarity-selected-evidence")?.scrollIntoView({ behavior: "smooth", block: "start" });
                }}>{item.filename}{unit === "object" && item.obj_index !== null ? ` · 物件 ${item.obj_index + 1}` : ""}</button>)}
              </div>}
              {evaluationPreview.counts?.status === "ready" ? <div className="class-similarity-confusion-drill" aria-label={t("Filter records by confusion category", "依真陽性、偽陽性、偽陰性或真陰性篩選")}>{(["tp", "fp", "fn", "tn"] as const).map((key) => <button type="button" className={confusionFilter === key ? "active" : ""} key={key} onClick={() => setConfusionFilter((current) => current === key ? null : key)}>{key.toUpperCase()} {evaluationPreview.counts?.[key]}</button>)}<span>{evaluationPreview.evaluation.purpose === "heldout" ? t("heldout", "獨立驗證") : t("tuning", "門檻調校")}</span></div> : <p className="class-similarity-empty">{t(`Precision / Recall unavailable: ${unavailableReason || "review enough frozen items first"}.`, `暫無精確率與召回率。${unavailableReasons[unavailableReason || ""] || "請先完成足夠的人工覆核"}。`)}</p>}
              {evaluationPreview.evaluation.purpose === "tuning" && <div className="class-similarity-pr-panel">
                <h3>PR 曲線（找出誤標）</h3>
                <PrecisionRecallPlot points={evaluationPreview.precision_recall_curve} operatingPoint={evaluationPreviewIsCurrent ? evaluationPreview.counts : null} />
                {evaluationPreviewIsCurrent && evaluationPreview.counts?.recall != null && evaluationPreview.counts.precision != null &&
                  <p className="class-similarity-chart-instructions"><i className="similarity-operating-swatch" aria-hidden="true" />{t("目前門檻的 Precision／Recall", "目前門檻的精確率與召回率")}</p>}
              </div>}
              {!evaluationPreviewIsCurrent && <p className="class-similarity-empty">{t("The threshold changed. Evaluate again to update these metrics.", "門檻已變更，請重新評估以更新指標。")}</p>}
            </div>}
            <div className="class-similarity-export-controls" aria-label={t("Export class similarity evidence", "匯出類別相似度證據")}>
              <span>{t("Export current analysis", "匯出目前分析")}</span>
              {(["all", "candidates", "selected"] as const).map((scope) => <div key={scope}>
                <strong>{scope === "all" ? t("All", "全部") : scope === "candidates" ? t(`Candidates (${candidateIds.length})`, `候選（${candidateIds.length}）`) : t(`Selected (${selectedIds.length})`, `已選（${selectedIds.length}）`)}</strong>
                <button type="button" className="secondary-action" onClick={() => void exportReport(scope, "csv")} disabled={reportBusy || (scope === "selected" && !selectedIds.length)}>CSV</button>
                <button type="button" className="secondary-action" onClick={() => void exportReport(scope, "json")} disabled={reportBusy || (scope === "selected" && !selectedIds.length)}>JSON</button>
              </div>)}
            </div>
          </section>

          <div className="class-similarity-results-grid">
            <section className="class-similarity-table-panel" aria-labelledby="class-similarity-table-title">
              <div className="class-similarity-panel-heading"><div><div className="eyebrow">{t("RECORDS", "紀錄清單")}</div><h2 id="class-similarity-table-title">{t("Ranked evidence", "依分數排序的紀錄")}</h2></div><span>{rows.length.toLocaleString()} {t("rows", "筆紀錄")}</span></div>
              <div className="class-similarity-table-controls">
                <label><input type="checkbox" checked={onlyCandidates} onChange={(event) => setOnlyCandidates(event.target.checked)} /><span>{t("Only candidates", "只顯示候選")}</span></label>
                <label><input type="checkbox" checked={onlyNegative} onChange={(event) => setOnlyNegative(event.target.checked)} /><span>{t("Only margin < 0", "只顯示負差值")}</span></label>
                {confusionFilter && <button type="button" className="secondary-action" onClick={() => setConfusionFilter(null)}>{t(`Clear ${confusionFilter.toUpperCase()} filter`, `清除 ${confusionFilter.toUpperCase()} 篩選`)}</button>}
              </div>
              <div className="class-similarity-table-scroll">
                <table>
                  <thead><tr><th>{t("Image / object", "影像／物件")}</th><th>{t("Class", "類別")}</th><th>{t("Same", "同類")}</th><th>{t("Rival", "最相近異類")}</th><th>{t("Margin", "差值")}</th><th>{t("Status", "狀態")}</th></tr></thead>
                  <tbody>{rows.slice((Math.min(page, Math.max(1, Math.ceil(rows.length / 50))) - 1) * 50, Math.min(page, Math.max(1, Math.ceil(rows.length / 50))) * 50).map((item) => (
                    <tr key={item.record_id} data-testid="class-similarity-row" data-index={item.index} className={selected?.record_id === item.record_id ? "selected" : ""}>
                      <td><input type="checkbox" aria-label={t(`Select ${item.filename}`, `選取 ${item.filename}`)} checked={selectedIds.includes(item.record_id)} onChange={(event) => setSelectedIds((current) => event.target.checked ? (current.includes(item.record_id) ? current : [...current, item.record_id]) : current.filter((id) => id !== item.record_id))} /><button type="button" className="class-similarity-record-link" onClick={() => setSelected(item)}>{item.filename}{unit === "object" && item.obj_index !== null ? t(` · object ${item.obj_index + 1}`, ` · 物件 ${item.obj_index + 1}`) : ""}</button></td>
                      <td>{item.label || "—"}</td>
                      <td>{item.same === null ? "—" : item.same.toFixed(4)}</td>
                      <td>{item.other === null ? "—" : item.other.toFixed(4)}</td>
                      <td>{item.margin === null ? "—" : item.margin.toFixed(4)}</td>
                      <td>{statusName(item.status)}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
              {rows.length > 50 && <label>頁碼 <input aria-label="類別相似度頁碼" type="number" min={1} max={Math.ceil(rows.length / 50)} value={Math.min(page, Math.ceil(rows.length / 50))} onChange={(event) => setPage(Math.max(1, Math.min(Math.ceil(rows.length / 50), Number(event.target.value) || 1)))} /> / {Math.ceil(rows.length / 50)}（每頁 50 筆）</label>}
            </section>

            <aside id="class-similarity-selected-evidence" className="class-similarity-evidence" aria-label={t("Selected similarity evidence", "所選紀錄的相似度證據")}>
              {selected ? (
                <>
                  <div className="eyebrow">{t("SELECTED RECORD", "已選紀錄")}</div>
                  <h2>{selected.filename}</h2>
                  <div className="class-similarity-image-pair">
                    {unit === "object" && <div><strong>物件裁圖</strong><img className="class-similarity-preview" data-testid="class-similarity-crop" src={localApiUrl(`/api/v1/runs/${encodeURIComponent(runId)}/images/${selected.index}/crop`)} alt={`${selected.filename} 物件裁圖`} /></div>}
                    <div><strong>{unit === "object" ? "來源原圖" : "影像"}</strong><img className="class-similarity-preview" data-testid="class-similarity-preview" src={localApiUrl(`/api/v1/runs/${encodeURIComponent(runId)}/images/${selected.index}`)} alt={selected.filename} /></div>
                  </div>
                  <p>{selected.label || t("Unlabeled", "未標註")} · {selected.split || t("No split", "無分割")} · {statusName(selected.status)}</p>
                  {selected.rival_class && <p>{t("Closest rival class:", "最相近異類")} <strong>{selected.rival_class}</strong></p>}
                  {selected.tied_rival_count > 1 && <p>同分異類：{selected.tied_rival_classes.join("、")}</p>}
                  <button type="button" className="secondary-action" onClick={() => onOpenRecord(selected.index)}>{t("Open record in Visualize", "在資料探索檢視")}</button>
                  <div className="class-similarity-neighbors">
                    <h3>{t("Same-class neighbors", "同類近鄰")}</h3>
                    {selected.same_neighbors.map((neighbor) => <button type="button" className="class-similarity-neighbor" key={`${neighbor.index}-same`} onClick={() => { const item = (result?.items || []).find((row) => row.index === neighbor.index); if (item) setSelected(item); else onOpenRecord(neighbor.index); }}><img src={localApiUrl(`/api/v1/runs/${encodeURIComponent(runId)}/images/${neighbor.index}/${unit === "object" ? "crop" : "thumbnail"}`)} alt="" /><span>{neighbor.filename}<small>{neighbor.label} · {t("cosine", "餘弦相似度")} {neighbor.cosine.toFixed(4)}</small></span></button>)}
                    <h3>{t("Rival-class neighbors", "最相近異類的近鄰")}</h3>
                    {selected.rival_neighbors.map((neighbor) => <button type="button" className="class-similarity-neighbor" key={`${neighbor.index}-rival`} onClick={() => { const item = (result?.items || []).find((row) => row.index === neighbor.index); if (item) setSelected(item); else onOpenRecord(neighbor.index); }}><img src={localApiUrl(`/api/v1/runs/${encodeURIComponent(runId)}/images/${neighbor.index}/${unit === "object" ? "crop" : "thumbnail"}`)} alt="" /><span>{neighbor.filename}<small>{neighbor.label} · {t("cosine", "餘弦相似度")} {neighbor.cosine.toFixed(4)}</small></span></button>)}
                  </div>
                </>
              ) : <p>{t("Select a row to inspect its original image and Top-K neighbor evidence.", "點選一筆紀錄即可查看原圖與前 K 個近鄰。")}</p>}
            </aside>
          </div>
        </>
      )}
    </main>
  );
}

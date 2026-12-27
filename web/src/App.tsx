import { objectConfidenceLabel, stepObjectConfidence } from "./objectFilters";
import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { useViewerSync } from "./useViewerSync";
import {useDatasetCenter, useDatasetPosition} from "./nativeDataset";

import { createPortal } from "react-dom";
import {
  api,
  localApiUrl,
  type EmbeddingPoint,
  type KMeansBlocks,
  type ComparisonObjectPolicy,
  type DiagnosticAttributionMethod,
  type DiagnosticExplanationInput,
  type DiagnosticExplanationResult,
  type DiagnosticHeadStatus,
  type DiagnosticReference,
  type DiagnosticResolution,
  type DiagnosticScope,
  type DuplicateScanInput,
  type DuplicateScanResult,
  type DuplicateLabelingHandoffResult,
  type ActiveLearningRound,
  type JobStatus,
  type LabelDisagreementView,
  type ModelOption,
  type ObjectPolicyAutotuneResult,
  type ObjectPolicyProfileMatch,
  type ProjectionMethod,
  type RankingMetric,
  type RankingResult,
  type SimilarSearchResult,
  type TextSearchResult,
  type VisualizeSetupFolder,
  type VisualizeSetupPreferences,
  type VisualizeUnit,
  type VisualizationRun,
} from "./api";
import SourceImagePreview from "./SourceImagePreview";
import SelectedImageActions from "./SelectedImageActions";
import DiagnosticImagePreview, { defaultDiagnosticOpacity, exportDiagnosticOverlay } from "./DiagnosticImagePreview";
import VisualizeReviewTools, { type ReviewTool, VisualizeViewsHtmlExport } from "./VisualizeReviewTools";
import VisualizeExportList from "./VisualizeExportList";
import VisualizeLabelingAction from "./VisualizeLabelingAction";
import SelectionGallery, { useSelectionGallery } from "./SelectionGallery";
import { useUiLanguage } from "./UiLanguage";
import type { FalsePositiveCaseLink } from "./FalsePositiveCaseWorkspace";
import type { DetectorCaseSection } from "./DetectorDiagnosticsWorkspace";
import CurationJournal from "./CurationJournal";
import WorkspaceNavigation, { type WorkerStatus, type Workspace } from "./WorkspaceNavigation";
import { disagreementColor, disagreementColorscale, projectionAxis, splitSymbol, visibleDisagreementPairs, visualizeAxisTitles, visualizeClassPalette, visualizeSceneTitles } from "./visualizeChartPresentation";
import { boxProjectionViewport, clampPlotPosition, isUsableProjectionViewport, panProjectionViewport, zoomProjectionViewport,
  type PlotPosition, type ProjectionViewport } from "./projectionViewport";
import { useChartWidth } from "./useChartWidth";
import "./chartParity.css";
const LazyScatterPlot2D = lazy(() => import("./ScatterPlot2D"));
const LazyScatterPlot3D = lazy(() => import("./ScatterPlot3D"));
const LazyCompareDistributions = lazy(() => import("./CompareDistributions"));
const LazyClassSimilarityWorkspace = lazy(() => import("./ClassSimilarityWorkspace"));
const LazyCurationWorkspace = lazy(() => import("./CurationWorkspace"));
const LazyEvaluationWorkspace = lazy(() => import("./EvaluationWorkspace"));
const LazyFalsePositiveCaseWorkspace = lazy(() => import("./FalsePositiveCaseWorkspace"));
const LazyDetectorDiagnosticsWorkspace = lazy(() => import("./DetectorDiagnosticsWorkspace"));
const LazyLabelQualityWorkspace = lazy(() => import("./LabelQualityWorkspace"));
const LazyGroupDiffWorkspace = lazy(() => import("./GroupDiffWorkspace"));
const dinoDiagnosticHeads: Record<string, number> = { dinov2_vits14: 6, dinov2_vitb14: 12, dinov2_vitl14: 16, dinov2_vitg14: 24 };
const LazyCoverageWorkspace = lazy(() => import("./CoverageWorkspace"));
const LazyAnomalyBankWorkspace = lazy(() => import("./AnomalyBankWorkspace"));
const LazyFewshotSampleBankWorkspace = lazy(() => import("./FewshotSampleBankWorkspace"));
const compactSetupQuery = "(max-width: 768px)";
const retainedWorkspaces = new Set<Workspace>(["compare", "coverage", "groupdiff", "anomaly", "fewshot", "curation", "feedback"]);

function readInitialCaseLink(): FalsePositiveCaseLink | null {
  const search = new URLSearchParams(window.location.search);
  const readId = (key: string, pattern: RegExp) => {
    const value = search.get(key);
    return value && pattern.test(value) ? value : undefined;
  };
  const casePattern = /^case_[a-f0-9]{16}$/;
  const regionPattern = /^i_[a-f0-9]{12}$/;
  const diagnosticCase = readId("diagnostic_case", casePattern);
  const caseId = diagnosticCase ?? readId("inv_case", casePattern);
  if (!caseId) return null;
  return {
    caseId,
    sourceId: readId("inv_source", /^s_[a-f0-9]{12}$/),
    regionId: (diagnosticCase ? readId("diagnostic_item", regionPattern) : undefined)
      ?? readId("inv_item", regionPattern),
    diagnostic: Boolean(diagnosticCase),
  };
}

function replaceCaseLocation(selection: FalsePositiveCaseLink | null) {
  const url = new URL(window.location.href);
  for (const [key, value] of [
    ["inv_case", selection?.caseId], ["inv_source", selection?.sourceId], ["inv_item", selection?.regionId],
    ["diagnostic_case", selection?.diagnostic ? selection.caseId : undefined],
    ["diagnostic_item", selection?.diagnostic ? selection.regionId : undefined],
  ] as const) {
    if (value) url.searchParams.set(key, value);
    else url.searchParams.delete(key);
  }
  if (url.href !== window.location.href) window.history.replaceState(window.history.state, "", url);
}

function traditionalRunWarning(warning: string) {
  return warning
    .replace(/^Skipped (\d+) unreadable image\(s\)\.$/, "已略過 $1 張無法讀取的影像。")
    .replace("skipped because at least four images are required.", "至少需要四張影像，已略過此投影。")
    .replace("skipped because at least two classes are required.", "至少需要兩種類別，已略過此投影。")
    .replace("skipped because the labels have one class.", "目前只有一種類別，已略過此投影。")
    .replace("did not return one coordinate row per image.", "未為每張影像產生對應座標。")
    .replace("returned invalid coordinates.", "產生了無效座標。")
    .replace("is unavailable in this local runtime.", "在目前的本機環境無法使用。")
    .replace("could not be computed: ", "無法計算投影。詳細資訊：")
    .replace("PCA was used because none of the selected projections were available.", "選取的投影方式皆無法執行，已改用 PCA。");
}

function WorkspaceLoading({ title }: { title: string }) {
  const { t } = useUiLanguage();
  return <main className="workspace-loading" aria-busy="true">
    <h1>{title}</h1><p role="status">{t("Loading workspace…", "正在載入工具…")}</p>
  </main>;
}

function NumberedPointSelection({ recordCount, onAdd }: { recordCount: number; onAdd: (indices: number[]) => void }) {
  const { t } = useUiLanguage();
  const [draft, setDraft] = useState("");
  const [invalid, setInvalid] = useState(false);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const tokens = draft.split(/[,，]/).map((value) => value.trim().replace(/^#/, "")).filter(Boolean);
    const indices = tokens.every((value) => /^[+-]?\d+$/.test(value))
      ? tokens.map(Number).filter((index) => index >= 0 && index < recordCount) : [];
    setInvalid(!indices.length);
    if (indices.length) onAdd(indices);
  }

  return <details className="visualize-advanced-settings">
    <summary>{t("Add to selection by point number", "依編號加選資料點")}</summary>
    <form className="visualize-point-number-form" onSubmit={submit}>
      <label className="field-label" htmlFor="visualize-point-numbers">{t("Point numbers", "資料點編號")}</label>
      <input id="visualize-point-numbers" placeholder="#12, #45, #88" maxLength={4096} value={draft}
        onChange={(event) => { setDraft(event.target.value); setInvalid(false); }} />
      <button className="workspace-secondary" type="submit">{t("Add points", "加選資料點")}</button>
      {invalid && <p className="alert alert-error" role="alert">{t("No valid point numbers.", "沒有有效的資料點編號。")}</p>}
    </form>
  </details>;
}

const projectionOptions: { value: ProjectionMethod; label: string; zhLabel?: string }[] = [
  { value: "pca", label: "PCA" },
  { value: "tsne", label: "t-SNE" },
  { value: "umap", label: "UMAP" },
  { value: "lda", label: "LDA (supervised)", zhLabel: "LDA（監督式）" },
  { value: "sumap", label: "Supervised UMAP", zhLabel: "監督式 UMAP" },
];

function MultiSelectDropdown({ label, testId, options, selected, disabled, onToggle }: {
  label: string;
  testId: string;
  options: { value: string; label: string; testId?: string }[];
  selected: string[];
  disabled: boolean;
  onToggle: (value: string) => void;
}) {
  const chosen = selected.map((value) => options.find((option) => option.value === value)?.label ?? value);
  return <details className="visualize-multiselect" data-testid={testId} data-disabled={disabled || undefined}>
    <summary aria-label={label}>
      {chosen.length
        ? <span className="visualize-multiselect-tags">{chosen.map((value) => <span className="visualize-multiselect-tag" key={value}>{value}</span>)}</span>
        : <span className="visualize-multiselect-placeholder">選取項目…</span>}
    </summary>
    <div className="visualize-multiselect-options" role="group" aria-label={label}>
      {options.map((option) => <label key={option.value}>
        <input type="checkbox" data-testid={option.testId} aria-label={option.label}
          checked={selected.includes(option.value)} disabled={disabled} onChange={() => onToggle(option.value)} />
        <span>{option.label}</span>
      </label>)}
    </div>
  </details>;
}

function pause(ms: number) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

function objectPolicyLabel(policy: ComparisonObjectPolicy) {
  return "pad" + Math.round(policy.pad * 100) + "_r" + policy.target_res + "_" + policy.head;
}

function evidenceGridColor(value: number, scoreMode: DiagnosticExplanationResult["score_mode"]) {
  const alpha = 0.08 + Math.abs(value) * 0.82;
  if (scoreMode !== "signed") return `rgba(204, 54, 45, ${alpha})`;

  const endpoint: [number, number, number] = value < 0 ? [42, 99, 183] : [204, 54, 45];
  const strength = Math.abs(value);
  const [red, green, blue] = endpoint.map((channel) => Math.round(255 - (255 - channel) * strength));
  return `rgba(${red}, ${green}, ${blue}, ${alpha})`;
}

function DiagnosticEvidenceGrid({ result }: { result: DiagnosticExplanationResult }) {
  const { t } = useUiLanguage();
  const [rows, columns] = result.grid;
  return <div
    className="diagnostic-evidence-grid"
    data-testid="diagnostic-evidence-grid"
    role="img"
    aria-label={t(`${result.method === "gradcam" ? "Signed Grad-CAM" : "DINO attention"} patch evidence, ${rows} by ${columns}`, `${result.method === "gradcam" ? "Grad-CAM" : "DINO Attention"} 區塊歸因，${rows} 列、${columns} 欄`)}
    style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}
  >
    {result.display_scores.flatMap((line, row) => line.map((score, column) => {
      const value = Number.isFinite(score) ? Math.max(-1, Math.min(1, score)) : 0;
      return <span
        key={`${row}-${column}`}
        title={t(`Patch ${row + 1}, ${column + 1}: ${value.toFixed(4)}`, `區塊第 ${row + 1} 列、第 ${column + 1} 欄，分數 ${value.toFixed(4)}`)}
        style={{ backgroundColor: evidenceGridColor(value, result.score_mode) }}
      />;
    }))}
  </div>;
}

function DiagnosticGradcamChecks({ result }: { result: DiagnosticExplanationResult }) {
  const { t } = useUiLanguage();
  const head = result.head_diagnostics;
  const sample = result.sample_oof;
  const perClass = head?.per_class as Record<string, Record<string, number>> | undefined;
  const targetMetrics = result.target_class ? perClass?.[result.target_class] : undefined;
  const faithfulness = result.faithfulness;
  const marginDrops = faithfulness?.margin_drops as Record<string, unknown> | undefined;
  const percent = (value: unknown) => typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "—";
  const score = (value: unknown) => typeof value === "number" ? value.toFixed(4) : "—";
  return <section className="diagnostic-checks" aria-label={t("Model improvement evidence", "模型改善判讀")}>
    {result.runner_up_class && <p>{t("Runner-up", "次高分")} {result.runner_up_class} {percent(result.runner_up_probability)} · {t("Probability gap", "機率差")} {percent(result.probability_margin)}</p>}
    {head?.available === true && <p>{t("Classifier OOF", "分類頭交叉驗證（OOF）")} · {t("Balanced accuracy", "平衡準確率")} {percent(head.balanced_accuracy)} · macro-F1 {percent(head.macro_f1)} · {String(head.n_splits ?? "—")} {t("folds", "折")}</p>}
    {targetMetrics && <p>{result.target_class} · precision {percent(targetMetrics.precision)} · recall {percent(targetMetrics.recall)} · F1 {percent(targetMetrics.f1)} · support {targetMetrics.support}</p>}
    {result.probability_calibrated !== undefined && <p>{t("Probability", "機率")} · {result.probability_calibrated ? t("calibrated", "已校準") : t("uncalibrated", "未校準")}</p>}
    {sample && <p>{t("Selected image OOF", "本影像交叉驗證（OOF）")} · {t("Actual", "標註類別")} {String(sample.actual ?? "—")} · {t("Predicted", "預測類別")} {String(sample.predicted ?? "—")} · {percent(sample.confidence)}</p>}
    {faithfulness && <p className="diagnostic-faithfulness" data-testid="diagnostic-faithfulness">
      {t("Occlusion faithfulness:", "遮罩驗證")} {t(String(faithfulness.status || "not available"), faithfulness.status === "supported" ? "通過" : faithfulness.status === "weak" ? "證據偏弱" : "未能驗證")}
      {marginDrops && <> · {t("Highest red / random / lowest blue margin drops", "最紅區塊／隨機／最藍區塊的分數差降幅")} {score(marginDrops.top)} / {score(marginDrops.random)} / {score(marginDrops.bottom)}</>}
    </p>}
    <h3>{t("Model improvement guidance", "模型改善判讀")}</h3>
    <ul>
      {result.is_predicted_target === false && <li>{t("The selected class is a counterfactual hypothesis. Select the actual top-1 class to explain the recorded decision.", "目前目標是反事實假說。若要解釋模型這次的實際決策，請選擇最高分類別。")}</li>}
      {typeof result.probability_margin === "number" && result.probability_margin < 0.05 && <li>{t("The two top classes are close. Review boundary samples, labels, and class definitions for both classes.", "前兩個類別的分數接近。先覆核兩類的邊界樣本、標註與類別定義。")}</li>}
      {head?.available === true && typeof head.balanced_accuracy === "number" && head.balanced_accuracy < 0.60 && <li>{t("Classifier generalization is weak. Review class balance, near-duplicates, and held-out acquisition groups.", "分類頭的泛化表現偏弱。先檢查類別平衡、近重複，並以不同取得來源的獨立資料驗證。")}</li>}
      {typeof sample?.predicted === "string" && sample.predicted !== result.predicted_class && <li>{t("The prediction changed when this image was held out. The explanation is unstable.", "排除這張圖後，預測類別改變。這次歸因的穩定性偏低。")}</li>}
      <li>{faithfulness?.status === "supported"
        ? t("The local occlusion check supports the highlighted patches. Check whether they represent a meaningful signal or a background cue.", "局部遮罩驗證支持這些熱點。可檢查它們是否對應有意義的影像訊號，或只是背景線索。")
        : t("The highlighted patches need further validation before using the map to guide model changes.", "先用其他樣本確認熱點的判讀，再據此調整模型。")}</li>
    </ul>
  </section>;
}

type ScatterMode = "pan" | "zoom" | "box" | "lasso";

function MainScatterPlot2D({ points, classColors, disagreement, selectedIndices, onToggleSelection, onPointerSelect, onSelectArea }: {
  points: EmbeddingPoint[];
  classColors: ReadonlyMap<string, string>;
  disagreement?: LabelDisagreementView;
  selectedIndices: number[];
  onToggleSelection: (index: number) => void;
  onPointerSelect: (index: number, additive: boolean) => void;
  onSelectArea: (indices: number[]) => void;
}) {
  const { language, t } = useUiLanguage();
  const axisTitles = visualizeAxisTitles[language];
  const clipId = useId();
  const [mode, setMode] = useState<ScatterMode>(disagreement ? "box" : "pan");
  const [viewport, setViewport] = useState<ProjectionViewport | null>(null);
  const [drag, setDrag] = useState<{ start: PlotPosition; current: PlotPosition; path: PlotPosition[] } | null>(null);
  const pointer = useRef<{ id: number; mode: ScatterMode; start: PlotPosition; viewport: ProjectionViewport; path: PlotPosition[] } | null>(null);
  const panned = useRef(false);
  const { ref: plotRef, width } = useChartWidth(720);
  const [keyboardIndex, setKeyboardIndex] = useState<number | null>(null);
  const height = Math.max(310, Math.min(420, Math.round(width * 0.69)));
  const left = 65, right = width - 18, top = 16, bottom = height - 55;
  const plotBounds = { left, right, top, bottom };
  const xTickCount = width < 450 ? 4 : 6;
  const fittedX = useMemo(() => projectionAxis(points.map((point) => point.x), xTickCount), [points, xTickCount]);
  const fittedY = useMemo(() => projectionAxis(points.map((point) => point.y)), [points]);
  const xAxis = viewport ? projectionAxis([], xTickCount, viewport.x) : fittedX;
  const yAxis = viewport ? projectionAxis([], 5, viewport.y) : fittedY;
  const xAt = (value: number) => left + ((value - xAxis.min) / (xAxis.max - xAxis.min)) * (right - left);
  const yAt = (value: number) => bottom - ((value - yAxis.min) / (yAxis.max - yAxis.min)) * (bottom - top);
  const visiblePoints = useMemo(() => viewport ? points.filter((point) =>
    point.x >= viewport.x.min && point.x <= viewport.x.max && point.y >= viewport.y.min && point.y <= viewport.y.max) : points, [points, viewport]);
  const tabbableIndex = visiblePoints.some((point) => point.index === keyboardIndex) ? keyboardIndex : visiblePoints[0]?.index;
  const selected = useMemo(() => new Set(selectedIndices), [selectedIndices]);
  const neighborEdges = useMemo(() => disagreement ? visibleDisagreementPairs(points, disagreement.pairs) : [], [points, disagreement]);

  function focusPoint(index: number) {
    plotRef.current?.querySelector<SVGGElement>(`[data-index="${index}"]`)?.focus();
  }

  function downloadPlot() {
    const svg = plotRef.current;
    if (!svg) return;
    const copy = svg.cloneNode(true) as SVGSVGElement;
    const originals = [svg, ...Array.from(svg.querySelectorAll("*"))];
    const copies = [copy, ...Array.from(copy.querySelectorAll("*"))];
    originals.forEach((element, index) => {
      const style = window.getComputedStyle(element);
      const target = copies[index] as SVGElement;
      for (const property of ["fill", "stroke", "stroke-width", "opacity", "font-family", "font-size", "font-weight", "text-anchor"]) {
        target.style.setProperty(property, style.getPropertyValue(property));
      }
    });
    copy.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    copy.setAttribute("width", String(width));
    copy.setAttribute("height", String(height));
    const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(copy)], { type: "image/svg+xml;charset=utf-8" }));
    const image = new Image();
    image.onload = () => {
      const canvas = document.createElement("canvas");
      const series = [...new Map(visiblePoints.map((point) => [
        JSON.stringify([point.label, point.split]), { label: point.label, split: point.split },
      ])).values()].sort((a, b) => a.label.localeCompare(b.label) || a.split.localeCompare(b.split));
      const columns = Math.max(1, Math.floor(width / 210));
      const legendHeight = disagreement ? 62 : 30 + Math.ceil(series.length / columns) * 22;
      canvas.width = Math.ceil(width * 2);
      canvas.height = Math.ceil((height + legendHeight) * 2);
      const context = canvas.getContext("2d");
      if (context) {
        context.fillStyle = "white";
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.scale(2, 2);
        context.drawImage(image, 0, 0, width, height);
        context.font = "13px sans-serif";
        context.fillStyle = "#17263e";
        if (disagreement) {
          context.fillText(t("Label disagreement", "標籤分歧"), 12, height + 17);
          const ramp = context.createLinearGradient(110, 0, 250, 0);
          disagreementColorscale.forEach(([position, color]) => ramp.addColorStop(position, color));
          context.fillStyle = ramp;
          context.fillRect(110, height + 5, 140, 12);
          context.fillStyle = "#17263e";
          context.fillText("0", 110, height + 35);
          context.fillText("1", 244, height + 35);
          context.fillStyle = "#c94747";
          context.fillRect(280, height + 10, 24, 2);
          context.fillStyle = "#17263e";
          context.fillText(t("Different-class neighbors", "相鄰異類"), 310, height + 17, Math.max(0, width - 320));
        } else {
          context.fillText(t("Class and split", "類別與資料分割"), 12, height + 17);
          const columnWidth = (width - 24) / columns;
          series.forEach(({ label, split }, index) => {
            const x = 12 + (index % columns) * columnWidth;
            const y = height + 36 + Math.floor(index / columns) * 22;
            context.fillStyle = classColors.get(label) ?? visualizeClassPalette[0];
            const symbol = splitSymbol(split);
            if (symbol === "square") context.fillRect(x, y - 5, 10, 10);
            else if (symbol === "diamond") {
              context.beginPath();
              context.moveTo(x + 5, y - 6);
              context.lineTo(x + 11, y);
              context.lineTo(x + 5, y + 6);
              context.lineTo(x - 1, y);
              context.closePath();
              context.fill();
            } else {
              context.beginPath();
              context.arc(x + 5, y, 5, 0, Math.PI * 2);
              context.fill();
            }
            context.fillStyle = "#17263e";
            context.fillText(`${label || t("Unlabeled", "未標註")} (${split || t("Unspecified", "未指定")})`, x + 16, y + 5, columnWidth - 20);
          });
        }
        const link = document.createElement("a");
        link.href = canvas.toDataURL("image/png");
        link.download = "embedding.png";
        link.click();
      }
      URL.revokeObjectURL(url);
    };
    image.onerror = () => URL.revokeObjectURL(url);
    image.src = url;
  }

  function onPointKeyDown(event: ReactKeyboardEvent<SVGGElement>, position: number) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onToggleSelection(visiblePoints[position].index);
      return;
    }
    let next: number;
    switch (event.key) {
      case "ArrowRight":
      case "ArrowDown": next = Math.min(visiblePoints.length - 1, position + 1); break;
      case "ArrowLeft":
      case "ArrowUp": next = Math.max(0, position - 1); break;
      case "Home": next = 0; break;
      case "End": next = visiblePoints.length - 1; break;
      default: return;
    }
    event.preventDefault();
    focusPoint(visiblePoints[next].index);
  }

  function position(event: ReactMouseEvent<SVGSVGElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    return {
      x: (event.clientX - bounds.left) * width / bounds.width,
      y: (event.clientY - bounds.top) * height / bounds.height,
    };
  }

  function selectPoint(event: ReactMouseEvent<SVGSVGElement>) {
    if (mode !== "pan" || !(event.target instanceof SVGElement)) return;
    const target = event.target.closest<SVGGElement>("[data-index]");
    if (!target) return;
    const targetIndex = Number(target.dataset.index);
    if (!event.detail) {
      onToggleSelection(targetIndex);
      return;
    }
    if (panned.current) return;
    const cursor = position(event);
    let nearestIndex = targetIndex;
    let nearestDistance = Infinity;
    for (const point of visiblePoints) {
      const distance = Math.hypot(cursor.x - xAt(point.x), cursor.y - yAt(point.y));
      if (distance < nearestDistance || (distance === nearestDistance && point.index === targetIndex)) {
        nearestIndex = point.index;
        nearestDistance = distance;
      }
    }
    focusPoint(nearestIndex);
    onPointerSelect(nearestIndex, event.shiftKey);
  }

  function updateViewport(next: ProjectionViewport) {
    if (isUsableProjectionViewport(next, { x: fittedX, y: fittedY })) setViewport(next);
  }

  function zoomBy(factor: number) {
    updateViewport(zoomProjectionViewport({ x: xAxis, y: yAxis }, factor));
  }

  function startDrag(event: ReactPointerEvent<SVGSVGElement>) {
    if (event.button !== 0 || !event.isPrimary) return;
    panned.current = false;
    const point = position(event);
    const start = mode === "zoom" ? clampPlotPosition(point, plotBounds) : point;
    pointer.current = { id: event.pointerId, mode, start, viewport: { x: xAxis, y: yAxis }, path: [start] };
    if (mode === "pan") return; // Keep short point clicks on their original marker.
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    setDrag({ start, current: start, path: [start] });
  }

  function moveDrag(event: ReactPointerEvent<SVGSVGElement>) {
    const active = pointer.current;
    if (!active || active.id !== event.pointerId) return;
    const point = position(event);
    if (active.mode === "pan") {
      const dx = point.x - active.start.x, dy = point.y - active.start.y;
      if (!panned.current) {
        if (Math.hypot(dx, dy) < 4) return;
        panned.current = true;
        event.currentTarget.setPointerCapture(event.pointerId);
      }
      updateViewport(panProjectionViewport(active.viewport, plotBounds, active.start, point));
      return;
    }
    if (active.mode === "lasso") active.path.push(point);
    setDrag({ start: active.start, current: active.mode === "zoom" ? clampPlotPosition(point, plotBounds) : point, path: [...active.path] });
  }

  function cancelDrag() {
    pointer.current = null;
    setDrag(null);
  }

  function finishDrag(event: ReactPointerEvent<SVGSVGElement>) {
    const active = pointer.current;
    if (!active || active.id !== event.pointerId) return;
    cancelDrag();
    if (active.mode === "pan") return;
    const end = position(event);
    if (active.mode === "zoom") {
      const next = boxProjectionViewport(active.viewport, plotBounds, active.start, end);
      if (next) updateViewport(next);
      return;
    }
    const path = [...active.path, end];
    const insidePolygon = (x: number, y: number) => {
      let inside = false;
      for (let i = 0, j = path.length - 1; i < path.length; j = i++) {
        const a = path[i];
        const b = path[j];
        if ((a.y > y) !== (b.y > y) &&
            x < ((b.x - a.x) * (y - a.y)) / (b.y - a.y) + a.x) inside = !inside;
      }
      return inside;
    };
    const picked = visiblePoints.filter((point) => {
      const x = xAt(point.x);
      const y = yAt(point.y);
      if (active.mode === "lasso") return path.length >= 3 && insidePolygon(x, y);
      return x >= Math.min(active.start.x, end.x) && x <= Math.max(active.start.x, end.x) &&
        y >= Math.min(active.start.y, end.y) && y <= Math.max(active.start.y, end.y);
    }).map((point) => point.index);
    if (picked.length) onSelectArea(picked);
  }

  return (
    <div className="plot-frame visualize-plot-frame" data-testid="embedding-plot">
      <div className="selection-mode visualize-2d-controls" role="group" aria-label={t("2D chart controls", "2D 圖表操作")}>
        <button type="button" aria-pressed={mode === "pan"} onClick={() => setMode("pan")}>{t("Pan", "平移")}</button>
        <button type="button" aria-pressed={mode === "zoom"} onClick={() => setMode("zoom")}>{t("Zoom to area", "框選縮放")}</button>
        <button type="button" data-testid="embedding-selection-mode-box" aria-pressed={mode === "box"} onClick={() => setMode(mode === "box" ? "pan" : "box")}>{t("Box select", "框選")}</button>
        <button type="button" data-testid="embedding-selection-mode-lasso" aria-pressed={mode === "lasso"} onClick={() => setMode(mode === "lasso" ? "pan" : "lasso")}>{t("Lasso", "套索")}</button>
        <button type="button" aria-label={t("Zoom in", "放大")} title={t("Zoom in", "放大")} onClick={() => zoomBy(0.5)}>+</button>
        <button type="button" aria-label={t("Zoom out", "縮小")} title={t("Zoom out", "縮小")} onClick={() => zoomBy(2)}>−</button>
        <button type="button" onClick={() => setViewport(null)}>{t("Reset axes", "重設座標軸")}</button>
        <button type="button" onClick={downloadPlot}>{t("Download PNG", "下載 PNG")}</button>
      </div>
      <p className="chart-sr-only" id="embedding-plot-keyboard-help">{t("Use the arrow keys to move between points. Press Enter or Space to select one.", "使用方向鍵移動，按 Enter 或空白鍵選取資料點。")}</p>
      <svg
        ref={plotRef}
        className={`scatter visualize-scatter ${mode === "pan" ? "scatter-pannable" : "scatter-selecting"}`}
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        role="group"
        aria-label={t("Image embedding scatter plot", "影像特徵散點圖")}
        aria-describedby="embedding-plot-keyboard-help"
        onClick={selectPoint}
        onDoubleClick={(event) => {
          if (event.target instanceof SVGElement && !event.target.closest("[data-index]")) setViewport(null);
        }}
        onPointerDown={startDrag}
        onPointerMove={moveDrag}
        onPointerUp={finishDrag}
        onPointerCancel={cancelDrag}
        onPointerLeave={(event) => {
          if (!event.currentTarget.hasPointerCapture(event.pointerId)) cancelDrag();
        }}
      >
        <defs><clipPath id={clipId}><rect x={left} y={top} width={right - left} height={bottom - top} /></clipPath></defs>
        <rect x={left} y={top} width={right - left} height={bottom - top} className="visualize-plot-background" />
        {xAxis.ticks.map((tick) => <g key={tick} aria-hidden="true">
          <line x1={xAt(tick)} x2={xAt(tick)} y1={top} y2={bottom} className={tick === 0 ? "visualize-zero-line" : "visualize-grid-line"} />
          <text x={xAt(tick)} y={bottom + 19} textAnchor="middle" className="visualize-tick">{xAxis.format(tick)}</text>
        </g>)}
        {yAxis.ticks.map((tick) => <g key={tick} aria-hidden="true">
          <line x1={left} x2={right} y1={yAt(tick)} y2={yAt(tick)} className={tick === 0 ? "visualize-zero-line" : "visualize-grid-line"} />
          <text x={left - 8} y={yAt(tick) + 4} textAnchor="end" className="visualize-tick">{yAxis.format(tick)}</text>
        </g>)}
        <text x={(left + right) / 2} y={height - 12} textAnchor="middle" className="visualize-axis-title">{axisTitles[0]}</text>
        <text x={0} y={0} transform={`translate(15 ${(top + bottom) / 2}) rotate(-90)`} textAnchor="middle" className="visualize-axis-title">{axisTitles[1]}</text>
        <g clipPath={`url(#${clipId})`}>
          {neighborEdges.map(([a, b]) => <line key={`${a.index}:${b.index}`} data-testid="visualize-disagreement-pair"
            data-left-index={a.index} data-right-index={b.index} className="visualize-disagreement-edge" aria-hidden="true"
            x1={xAt(a.x)} x2={xAt(b.x)} y1={yAt(a.y)} y2={yAt(b.y)} />)}
          {visiblePoints.map((point, position) => {
            const x = xAt(point.x);
            const y = yAt(point.y);
            const score = disagreement?.scores[point.index];
            const color = score === undefined ? classColors.get(point.label) ?? visualizeClassPalette[0] : disagreementColor(score);
            const active = selected.has(point.index);
            const symbol = disagreement ? "circle" : splitSymbol(point.split);
            const shape = symbol === "square" ? (
              <rect x={-4} y={-4} width={8} height={8} fill={color} />
            ) : symbol === "diamond" ? (
              <path d="M 0 -5 L 5 0 L 0 5 L -5 0 Z" fill={color} />
            ) : (
              <circle r={4.2} fill={color} />
            );
            return (
              <g
                key={point.index}
                role="button"
                tabIndex={tabbableIndex === point.index ? 0 : -1}
                aria-label={t(
                  `Select ${point.filename}${point.obj_index == null ? "" : `, object ${point.obj_index + 1}`}, ${point.label}, ${point.split}${score === undefined ? "" : `, label disagreement ${score.toFixed(2)}`}`,
                  `選取 ${point.filename}${point.obj_index == null ? "" : `，物件 ${point.obj_index + 1}`}，類別 ${point.label || "未標註"}，資料分割 ${point.split || "未指定"}${score === undefined ? "" : `，標籤分歧 ${score.toFixed(2)}`}`,
                )}
                aria-pressed={active}
                data-testid="embedding-point"
                data-index={point.index}
                data-symbol={symbol}
                className={`point ${active ? "point-active" : ""}`}
                transform={`translate(${x} ${y})`}
                onFocus={() => setKeyboardIndex(point.index)}
                onKeyDown={(event) => onPointKeyDown(event, position)}
              >
                <title>{score === undefined
                  ? t(`${point.filename}\nLabel: ${point.label}\nSplit: ${point.split}\n#${point.index}`,
                    `${point.filename}\n類別：${point.label || "未標註"}\n資料分割：${point.split || "未指定"}\n#${point.index}`)
                  : t(`${point.filename}\nLabel disagreement: ${score.toFixed(2)}\n#${point.index}`,
                    `${point.filename}\n分歧：${score.toFixed(2)}\n#${point.index}`)}</title>
                <circle r={9} fill="transparent" className="point-hit-area" />
                {active && <circle r={8.5} className="point-selection-ring" />}
                {shape}
              </g>
            );
          })}
        </g>
        {drag && (mode === "box" || mode === "zoom") && (
          <rect
            className="scatter-selection-box"
            x={Math.min(drag.start.x, drag.current.x)}
            y={Math.min(drag.start.y, drag.current.y)}
            width={Math.abs(drag.current.x - drag.start.x)}
            height={Math.abs(drag.current.y - drag.start.y)}
          />
        )}
        {drag && mode === "lasso" && (
          <polyline className="scatter-selection-lasso" points={drag.path.map((point) => `${point.x},${point.y}`).join(" ")} />
        )}
      </svg>
    </div>
  );
}

function ScatterPlot({ points, classColors, disagreement, selectedIndices, inspectedIndex, onToggleSelection, onPointerSelect, onSelectArea, dimension, viewKey, clusterCenters, testIdPrefix }: {
  points: EmbeddingPoint[];
  classColors: ReadonlyMap<string, string>;
  disagreement?: LabelDisagreementView;
  selectedIndices: number[];
  inspectedIndex?: number | null;
  onToggleSelection: (index: number) => void;
  onPointerSelect?: (index: number, additive: boolean) => void;
  onSelectArea: (indices: number[]) => void;
  dimension: 2 | 3;
  viewKey: string;
  clusterCenters?: KMeansBlocks["centers"];
  testIdPrefix?: string;
}) {
  const { language, t } = useUiLanguage();
  if (dimension === 3) {
    return (
      <Suspense fallback={<div className="plot-frame plot-loading" role="status">{t("Loading 3D plot…", "正在載入 3D 圖…")}</div>}>
        <LazyScatterPlot3D
          points={points}
          selectedIndices={selectedIndices}
          inspectedIndex={inspectedIndex}
          onToggleSelection={onToggleSelection}
          onPointerSelect={onPointerSelect}
          viewKey={viewKey}
          clusterCenters={clusterCenters}
          axisTitles={visualizeSceneTitles}
          visualizeClassColors={classColors}
          visualizeDisagreement={disagreement}
        />
      </Suspense>
    );
  }
  const largeDataset = testIdPrefix !== "block" && points.length > 2000;
  if (testIdPrefix !== "block" && !largeDataset) {
    return <MainScatterPlot2D key={viewKey} points={points} classColors={classColors} disagreement={disagreement}
      selectedIndices={selectedIndices} onToggleSelection={onToggleSelection}
      onPointerSelect={onPointerSelect ?? onToggleSelection} onSelectArea={onSelectArea} />;
  }
  return (
    <Suspense fallback={<div className="plot-frame plot-loading" role="status">{t("Loading 2D plot…", "正在載入 2D 圖…")}</div>}>
      {largeDataset && <p className="chart-projection-note">{t("WebGL acceleration is active. Box and lasso selection remain available.", "已使用 WebGL 加速繪圖，仍可使用框選與套索。")}</p>}
      <LazyScatterPlot2D
        points={points}
        selectedIndices={selectedIndices}
        onToggleSelection={onToggleSelection}
        onPointerSelect={onPointerSelect}
        onAddSelection={onSelectArea}
        viewKey={viewKey}
        testIdPrefix={testIdPrefix}
        axisTitles={visualizeAxisTitles[language]}
        classColors={classColors}
        visualizeMain={largeDataset}
        visualizeDisagreement={largeDataset ? disagreement : undefined}
      />
    </Suspense>
  );
}

type VisualizeSetup = {
  mode: "classifier" | "detector"; unit: VisualizeUnit; folders: string[]; folderDraft: string;
  classNames: string; models: string[]; methods: ProjectionMethod[]; predictionFolder: string;
  objectPolicy: ComparisonObjectPolicy; umapReference: boolean;
  classFile: { name: string; names: string[] } | null;
};
const visualizeSetupKey = "lv.visualize.setup";

function loadVisualizeSetup(): VisualizeSetup {
  const defaults: VisualizeSetup = {
    mode: "detector", unit: "object", folders: [], folderDraft: "", classNames: "apple,banana,orange",
    models: [], methods: ["sumap"], predictionFolder: "",
    objectPolicy: { pad: 0.12, target_res: 224, head: "cls" }, umapReference: false,
    classFile: null,
  };
  try {
    const saved = localStorage.getItem(visualizeSetupKey) ?? sessionStorage.getItem(visualizeSetupKey);
    const restored = { ...defaults, ...JSON.parse(saved || "{}") };
    if (typeof restored.classNames !== "string" || !restored.classNames.trim()) {
      restored.classNames = defaults.classNames;
    }
    return restored;
  } catch {
    return defaults;
  }
}

function setupFolder(selection: string): VisualizeSetupFolder {
  return { name: api.folderName(selection), selection, grant_id: api.folderGrantIds([selection])[0] };
}

export default function App() {
  const { t } = useUiLanguage();
  const projectionLabel = (method: ProjectionMethod) => {
    const option = projectionOptions.find(({ value }) => value === method);
    return option ? t(option.label, option.zhLabel ?? option.label) : method.toUpperCase();
  };
  const cropDatasetSummary = (fingerprint: ObjectPolicyAutotuneResult["fingerprint"]) => {
    const objects = fingerprint.n_objects.toLocaleString();
    const shortSide = Math.round(fingerprint.size_q[1] || 0);
    return t(`${objects} labeled objects · ${fingerprint.n_classes} classes · median short side ${shortSide} px`,
      `${objects} 個已標註物件 · ${fingerprint.n_classes} 個類別 · 原圖短邊中位數 ${shortSide} px`);
  };
  const [savedSetup] = useState(loadVisualizeSetup);
  const [analysisMode, setAnalysisMode] = useState<"classifier" | "detector">(savedSetup.mode);
  const [analysisUnit, setAnalysisUnit] = useState<VisualizeUnit>(savedSetup.unit);
  const [objectPolicy, setObjectPolicy] = useState<ComparisonObjectPolicy>(savedSetup.objectPolicy);
  const [objectPolicySubmitting, setObjectPolicySubmitting] = useState(false);
  const [objectPolicyJob, setObjectPolicyJob] = useState<JobStatus | null>(null);
  const [objectPolicyTuneResult, setObjectPolicyTuneResult] = useState<{
    jobId: string;
    scope: string;
    result: ObjectPolicyAutotuneResult;
  } | null>(null);
  const [objectPolicyProfileMatch, setObjectPolicyProfileMatch] = useState<{
    scope: string;
    match: ObjectPolicyProfileMatch;
  } | null>(null);
  const [objectPolicyProfileMatching, setObjectPolicyProfileMatching] = useState(false);
  const [objectPolicyProfileName, setObjectPolicyProfileName] = useState("");
  const [classNamesDraft, setClassNamesDraft] = useState(savedSetup.classNames);
  const [classFile, setClassFile] = useState(savedSetup.classFile);
  const [predictionFolder, setPredictionFolder] = useState(savedSetup.predictionFolder);
  const [initialCaseLink, setInitialCaseLink] = useState(readInitialCaseLink);
  const [detectorCaseLink, setDetectorCaseLink] = useState(initialCaseLink?.diagnostic ? initialCaseLink : null);
  const [activeTool, setActiveTool] = useState<Workspace>(detectorCaseLink ? "diagnostics" : initialCaseLink || new URLSearchParams(window.location.search).has("inv_workspace") || new URLSearchParams(window.location.search).get("inv_view") === "cases" ? "false_positive" : "visualize");
  const [feedbackRequest, setFeedbackRequest] = useState(0);
  const [labelQualityOpen, setLabelQualityOpen] = useState(false);
  const [labelQualityMounted, setLabelQualityMounted] = useState(false);
  const [mountedWorkspaces, setMountedWorkspaces] = useState<Set<Workspace>>(() => new Set());
  const groupDiffScrollPosition = useRef(0);
  const labelQualityDisclosure = useRef<HTMLDetailsElement>(null);
  const [models, setModels] = useState<ModelOption[]>([]);
  const [selectedModelIds, setSelectedModelIds] = useState<string[]>(savedSetup.models);
  const [selectedMethods, setSelectedMethods] = useState<ProjectionMethod[]>(savedSetup.methods);
  const [umapReferenceEnabled, setUmapReferenceEnabled] = useState(savedSetup.umapReference);
  const [umapRebuildRequested, setUmapRebuildRequested] = useState(false);
  const [activeModelId, setActiveModelId] = useState("");
  const cleanlabState = useRef({ dirty: false, saving: false });
  const updateCleanlabState = useCallback((dirty: boolean, saving: boolean) => {
    cleanlabState.current = { dirty, saving };
  }, []);
  const [pendingCleanlabLeave, setPendingCleanlabLeave] = useState<(() => void) | null>(null);
  const [activeMethod, setActiveMethod] = useState<ProjectionMethod>("sumap");
  const [dimension, setDimension] = useState<2 | 3>(2);
  const [folders, setFolders] = useState<string[]>(savedSetup.folders);
  const [folderDraft, setFolderDraft] = useState(savedSetup.folderDraft);
  const [rememberedFolderNames, setRememberedFolderNames] = useState<string[]>([]);
  const [rememberedPredictionName, setRememberedPredictionName] = useState("");
  const [setupStorageMode, setSetupStorageMode] = useState<"managed" | "standalone" | null>(null);
  const setupRevision = useRef(0);
  const setupWrite = useRef<Promise<unknown>>(Promise.resolve());
  const setupRead = useRef(false);
  const [workerStatus, setWorkerStatus] = useState<WorkerStatus>("connecting");
  const [releaseCommit, setReleaseCommit] = useState<string>();
  const [workerAttempt, setWorkerAttempt] = useState(0);
  const [workerInstanceId, setWorkerInstanceId] = useState<string | null>(null);
  const connected = workerStatus === "connected";
  const [setupOpen, setSetupOpen] = useState(() => !window.matchMedia(compactSetupQuery).matches);
  const folderPathInput = useRef<HTMLInputElement>(null);
  const modelSetupTitle = useRef<HTMLHeadingElement>(null);
  const visualizeHeading = useRef<HTMLHeadingElement>(null);
  const [loadingModels, setLoadingModels] = useState(true);
  const [busy, setBusy] = useState(false);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [run, setRun] = useState<VisualizationRun | null>(null);
  const [currentRunId, setCurrentRunId] = useState<string | null>(null);
  const [lastRunSetup, setLastRunSetup] = useState<{ key: string; folders: string[] } | null>(null);
  const pendingVisualization = useRef<{
    mode: "classifier" | "detector";
    folders: string[];
    showResult: boolean;
  } | null>(null);
  const [plotColorBy, setPlotColorBy] = useState<"class" | "disagreement">("class");
  const [disagreementResponse, setDisagreementResponse] = useState<{ key: string; result: LabelDisagreementView | null } | null>(null);
  const [diagnosticReference, setDiagnosticReference] = useState<DiagnosticReference | null>(null);
  const [closedDiagnosticKey, setClosedDiagnosticKey] = useState<string | null>(null);
  const [inlineDiagnosticError, setInlineDiagnosticError] = useState<{ key: string; message: string } | null>(null);
  const [diagnosticResolution, setDiagnosticResolution] = useState<DiagnosticResolution>(224);
  const [diagnosticHeadStatus, setDiagnosticHeadStatus] = useState<DiagnosticHeadStatus | null>(null);
  const [diagnosticHeadLoading, setDiagnosticHeadLoading] = useState(false);
  const [diagnosticHeadError, setDiagnosticHeadError] = useState("");
  const [diagnosticMethod, setDiagnosticMethod] = useState<"attention" | "gradcam">("attention");
  const [diagnosticScope, setDiagnosticScope] = useState<DiagnosticScope>("whole_image");
  const [diagnosticAttentionMethod, setDiagnosticAttentionMethod] = useState<DiagnosticExplanationInput["attention_method"]>("last_layer_head_mean");
  const [diagnosticHeadIndex, setDiagnosticHeadIndex] = useState(0);
  const [diagnosticTargetClass, setDiagnosticTargetClass] = useState("");
  const [diagnosticAttributionMethod, setDiagnosticAttributionMethod] = useState<DiagnosticAttributionMethod>("global_channel");
  const [diagnosticDisplayMode, setDiagnosticDisplayMode] = useState<"signed" | "positive">("signed");
  const [savedDiagnosticExplanation, setDiagnosticExplanation] = useState<DiagnosticExplanationResult | null>(null);
  const currentDiagnosticExplanation = savedDiagnosticExplanation?.method === "gradcam"
    && (savedDiagnosticExplanation.attribution_method ?? "global_channel") !== diagnosticAttributionMethod
    ? null : savedDiagnosticExplanation;
  const alternateDiagnosticView = currentDiagnosticExplanation?.alternate_view;
  const diagnosticExplanation = currentDiagnosticExplanation && alternateDiagnosticView?.score_mode === diagnosticDisplayMode
    ? { ...currentDiagnosticExplanation, ...alternateDiagnosticView }
    : currentDiagnosticExplanation;
  const [diagnosticExplanationLoading, setDiagnosticExplanationLoading] = useState(false);
  const [diagnosticExplanationError, setDiagnosticExplanationError] = useState("");
  const [diagnosticOpacity, setDiagnosticOpacity] = useState(defaultDiagnosticOpacity);
  const [diagnosticShowGrid, setDiagnosticShowGrid] = useState(false);
  const diagnosticRequest = useRef(0);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [visualizeAsideTab, setVisualizeAsideTab] = useState<"selection" | "similar" | "duplicate" | "sampling" | "prediction" | "health" | "bucket" | "export">("selection");
  const [searchPanelMount, setSearchPanelMount] = useState<HTMLDivElement | null>(null);
  const [rankingPanelMount, setRankingPanelMount] = useState<HTMLDivElement | null>(null);
  const [failedPreviewUrl, setFailedPreviewUrl] = useState<string | null>(null);
  const [selectedIndices, setSelectedIndices] = useState<number[]>([]);
  const [rankedViewerContext, setRankedViewerContext] = useState<number[] | null>(null);
  const [rankingMetric, setRankingMetric] = useState<RankingMetric>("outlier");
  const [rankingResponse, setRankingResponse] = useState<{ key: string; result: RankingResult } | null>(null);
  const [rankingLoading, setRankingLoading] = useState(false);
  const [rankingError, setRankingError] = useState("");
  const [rankingVisibleCount, setRankingVisibleCount] = useState(24);
  const [showAnnotationOverlay, setShowAnnotationOverlay] = useState(true);
  const [objectImageView, setObjectImageView] = useState<"crop" | "source">("crop");
  const [similarChain, setSimilarChain] = useState<number[]>([]);
  const [similarK, setSimilarK] = useState(9);
  const [similarResponse, setSimilarResponse] = useState<{ key: string; result: SimilarSearchResult } | null>(null);
  const [similarLoading, setSimilarLoading] = useState(false);
  const [similarError, setSimilarError] = useState("");
  const similarRequest = useRef(0);
  const [textQuery, setTextQuery] = useState("");
  const [textResultCount, setTextResultCount] = useState(9);
  const [textResults, setTextResults] = useState<TextSearchResult | null>(null);
  const [textSearchInput, setTextSearchInput] = useState<{ model_id: string; query: string; k: number } | null>(null);
  const [textLoading, setTextLoading] = useState(false);
  const [textError, setTextError] = useState("");
  const textRequest = useRef(0);
  const textSearchSignature = useRef("");
  const [duplicateMethod, setDuplicateMethod] = useState<"phash" | "embedding">("phash");
  const [duplicateCrossSplit, setDuplicateCrossSplit] = useState(false);
  const [duplicateHamming, setDuplicateHamming] = useState(4);
  const [duplicateDistance, setDuplicateDistance] = useState(0.05);
  const [duplicateResults, setDuplicateResults] = useState<DuplicateScanResult | null>(null);
  const [duplicateScanUsed, setDuplicateScanUsed] = useState<DuplicateScanInput | null>(null);
  const duplicateMatchesModel = !duplicateResults || duplicateResults.method !== "embedding"
    || duplicateResults.model_id === activeModelId;
  const [duplicateHandoff, setDuplicateHandoff] = useState<DuplicateLabelingHandoffResult | null>(null);
  const [duplicateIncludeHandled, setDuplicateIncludeHandled] = useState(false);
  const [duplicateNewRound, setDuplicateNewRound] = useState(true);
  const [duplicateRounds, setDuplicateRounds] = useState<ActiveLearningRound[]>([]);
  const [duplicateRoundId, setDuplicateRoundId] = useState("");
  const [duplicateHandoffLoading, setDuplicateHandoffLoading] = useState(false);
  const [duplicateLoading, setDuplicateLoading] = useState(false);
  const [duplicateError, setDuplicateError] = useState("");
  const duplicateRequest = useRef(0);
  const duplicateHandoffRequest = useRef(0);
  const rankingRequest = useRef(0);
  const [blockCount, setBlockCount] = useState(12);
  const [selectedBlock, setSelectedBlock] = useState<number | null>(null);
  const [blockData, setBlockData] = useState<KMeansBlocks | null>(null);
  const [blockLoading, setBlockLoading] = useState(false);
  const blockRequest = useRef(0);
  const [labelFilter, setLabelFilter] = useState("all");
  const [splitFilter, setSplitFilter] = useState("all");
  const [objectMinShortPx, setObjectMinShortPx] = useState(0);
  const [objectConfidenceMin, setObjectConfidenceMin] = useState(0);
  const [objectConfidenceMax, setObjectConfidenceMax] = useState(1);
  const objectBlockFilterKey = JSON.stringify([objectMinShortPx, objectConfidenceMin, objectConfidenceMax]);
  const previousObjectBlockFilterKey = useRef(objectBlockFilterKey);
  useLayoutEffect(() => {
    if (previousObjectBlockFilterKey.current === objectBlockFilterKey) return;
    previousObjectBlockFilterKey.current = objectBlockFilterKey;
    blockRequest.current += 1;
    setBlockData(null);
    setSelectedBlock(null);
  }, [objectBlockFilterKey]);
  const [hiddenLegendSeries, setHiddenLegendSeries] = useState<Set<string>>(() => new Set());
  const rankingKey = JSON.stringify([currentRunId, activeModelId, rankingMetric, labelFilter, splitFilter]);
  const rankingResults = rankingResponse?.key === rankingKey ? rankingResponse.result : null;
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [curationCount, setCurationCount] = useState<number | null>(null);
  const [addingToCuration, setAddingToCuration] = useState(false);
  const [modeSwitching, setModeSwitching] = useState(false);
  const [modeSnapshotId, setModeSnapshotId] = useState<string | null>(null);
  const [modeUndo, setModeUndo] = useState<(() => void) | null>(null);
  const restoringView = useRef(false);

  useEffect(() => {
    setupRevision.current += 1;
    const generatedPrediction = predictionFolder.startsWith("lv-anomaly-predictions:");
    const setup: VisualizeSetup = {
      mode: analysisMode, unit: analysisUnit,
      folders: setupStorageMode === "managed" ? [] : folders.filter((folder) => !api.folderGrantIds([folder])[0]),
      folderDraft: setupStorageMode === "managed" ? "" : folderDraft, classNames: classNamesDraft,
      models: selectedModelIds, methods: selectedMethods,
      predictionFolder: (setupStorageMode === "managed" && !generatedPrediction) || api.folderGrantIds([predictionFolder])[0]
        ? "" : predictionFolder,
      objectPolicy, umapReference: umapReferenceEnabled, classFile,
    };
    try { localStorage.setItem(visualizeSetupKey, JSON.stringify(setup)); } catch { /* storage is optional */ }

    if (!setupStorageMode) return;
    const serverFolders = folders.map(setupFolder);
    const seen = [...serverFolders];
    const pending = rememberedFolderNames.filter((name) => {
      const current = seen.findIndex((folder) => folder.name === name && folder.grant_id);
      if (current < 0) return true;
      seen.splice(current, 1);
      return false;
    });
    const predict = predictionFolder && !generatedPrediction ? setupFolder(predictionFolder) : null;
    const pendingPrediction = predict?.grant_id || generatedPrediction ? "" : rememberedPredictionName;
    if (pending.length !== rememberedFolderNames.length) setRememberedFolderNames(pending);
    if (pendingPrediction !== rememberedPredictionName) setRememberedPredictionName(pendingPrediction);
    const prefs: VisualizeSetupPreferences = {
      mode: analysisMode, unit: analysisUnit, models: selectedModelIds, methods: selectedMethods,
      object_policy: objectPolicy, umap_reference: umapReferenceEnabled, class_file: classFile, class_names: classNamesDraft,
      folders: [...serverFolders, ...pending.map((name) => ({ name }))],
      folder_draft: setup.folderDraft,
      prediction_folder: predict ?? (pendingPrediction ? { name: pendingPrediction } : null),
    };
    const timer = window.setTimeout(() => {
      setupWrite.current = setupWrite.current.then(() => api.saveVisualizeSetup(prefs)).catch(() => undefined);
    }, 100);
    return () => window.clearTimeout(timer);
  }, [analysisMode, analysisUnit, folders, folderDraft, classNamesDraft, selectedModelIds,
    selectedMethods, predictionFolder, objectPolicy, umapReferenceEnabled, classFile,
    setupStorageMode, rememberedFolderNames, rememberedPredictionName]);

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 6500);
    async function connect() {
      const revision = setupRevision.current;
      setReleaseCommit(undefined);
      try {
        const health = await api.health(controller.signal);
        if (!active) return;
        if (!health?.ok) {
          setWorkerStatus("offline");
          return;
        }
        if (health.api_version !== "1") {
          setWorkerStatus("incompatible");
          return;
        }
        setWorkerInstanceId(health.worker_instance_id);
        setReleaseCommit(health.release_commit);
        const [response, settings] = await Promise.all([
          api.models(controller.signal),
          setupRead.current ? null : api.visualizeSetup(controller.signal).catch(() => null),
        ]);
        if (!active) return;
        const available = response.items.filter((item) => item.available);
        const restored = settings?.setup;
        const restore = restored && setupRevision.current === revision;
        if (restore) {
          setAnalysisMode(restored.mode);
          setAnalysisUnit(restored.unit);
          setObjectPolicy(restored.object_policy);
          setUmapReferenceEnabled(restored.umap_reference);
          setSelectedMethods(restored.methods);
          setClassNamesDraft(restored.class_names);
          setClassFile(restored.class_file);
          setFolders(restored.folders.map(api.restoreVisualizeFolder).filter(Boolean));
          setFolderDraft(restored.folder_draft);
          setRememberedFolderNames(restored.folders.filter((folder) => !folder.selection).map((folder) => folder.name));
          if (restored.prediction_folder) setPredictionFolder(api.restoreVisualizeFolder(restored.prediction_folder));
          else setPredictionFolder((current) => current.startsWith("lv-anomaly-predictions:") ? current : "");
          setRememberedPredictionName(restored.prediction_folder && !restored.prediction_folder.selection ? restored.prediction_folder.name : "");
        }
        if (settings) {
          setupRead.current = true;
          setSetupStorageMode(settings.managed ? "managed" : "standalone");
        }
        setModels(available);
        setSelectedModelIds((current) => {
          const stillAvailable = (restore ? restored.models : current).filter((id) => available.some((item) => item.model_id === id));
          if (stillAvailable.length) return stillAvailable;
          const preferred = available.find((item) => item.model_id === "dinov2_vits14") || available[0];
          return preferred ? [preferred.model_id] : [];
        });
        setWorkerStatus("connected");
      } catch {
        if (active) setWorkerStatus("offline");
      } finally {
        window.clearTimeout(timeout);
        if (active) setLoadingModels(false);
      }
    }
    void connect();
    return () => { active = false; window.clearTimeout(timeout); controller.abort(); };
  }, [workerAttempt]);

  useEffect(() => {
    if (!connected || !workerInstanceId) return;
    let active = true;
    let checking = false;
    const timer = window.setInterval(() => {
      if (checking) return;
      checking = true;
      void api.health().then((health) => {
        if (!active || !health.ok || health.api_version !== "1") return;
        if (health.worker_instance_id !== workerInstanceId) {
          setCurationCount(0);
          setWorkerStatus("connecting");
          setLoadingModels(true);
          setWorkerAttempt((attempt) => attempt + 1);
        }
      }).catch(() => {}).finally(() => { checking = false; });
    }, 4000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [connected, workerInstanceId]);

  useEffect(() => {
    if (!connected) return;
    let active = true;
    api.curationItems().then((response) => {
      if (active) setCurationCount(response.total);
    }).catch(() => {
      if (active) setCurationCount(null);
    });
    return () => { active = false; };
  }, [connected, workerInstanceId]);

  useEffect(() => {
    if (!connected || analysisMode !== "detector" || analysisUnit !== "object") {
      setObjectPolicyProfileMatch(null);
      setObjectPolicyProfileMatching(false);
      return;
    }
    const selectedFolders = effectiveFolders();
    if (!selectedFolders.length) {
      setObjectPolicyProfileMatch(null);
      setObjectPolicyProfileMatching(false);
      return;
    }
    let active = true;
    const classNames = detectorClassNames();
    const scope = objectPolicyProfileScope(selectedFolders);
    setObjectPolicyProfileMatch(null);
    setObjectPolicyProfileMatching(true);
    api.matchObjectPolicyProfile({
      folders: selectedFolders,
      folderGrantIds: api.folderGrantIds(selectedFolders),
      classNames,
      preferClassNames: Boolean(classFile),
    }).then((match) => {
      if (active) setObjectPolicyProfileMatch({ scope, match });
    }).catch(() => {
      if (active) setObjectPolicyProfileMatch(null);
    }).finally(() => {
      if (active) setObjectPolicyProfileMatching(false);
    });
    return () => { active = false; };
  }, [connected, analysisMode, analysisUnit, folders, folderDraft, classNamesDraft, classFile]);

  useEffect(() => {
    if (!run) return;
    if (restoringView.current) {
      restoringView.current = false;
      return;
    }
    const preferredModel = run.models.includes(activeModelId) ? activeModelId
      : run.models.includes("dinov2_vitb14") ? "dinov2_vitb14" : run.models[0];
    const availableForModel = run.views.filter((view) => view.model_id === preferredModel);
    const preferredMethod = availableForModel.find((view) => view.method === activeMethod)
      ?? availableForModel.find((view) => view.method === "sumap") ?? availableForModel[0];
    setActiveModelId(preferredModel || "");
    setActiveMethod(preferredMethod?.method || "pca");
  }, [run]);

  const activeViews = useMemo(
    () => run?.views.filter((view) => view.model_id === activeModelId) || [],
    [run, activeModelId],
  );
  const currentView = useMemo(
    () => activeViews.find((view) => view.method === activeMethod) || activeViews[0] || null,
    [activeViews, activeMethod],
  );
  const currentRecords = useMemo(() => {
    if (!currentView) return [];
    return currentView.points.filter((point) =>
      (labelFilter === "all" || point.label === labelFilter) &&
      (splitFilter === "all" || point.split === splitFilter) &&
      (run?.unit !== "object" || (
        (point.short_px == null || point.short_px >= objectMinShortPx) &&
        (point.score == null || (point.score >= objectConfidenceMin && point.score <= objectConfidenceMax))
      )),
    );
  }, [currentView, labelFilter, splitFilter, run?.unit, objectMinShortPx, objectConfidenceMin, objectConfidenceMax]);
  const hasObjectConfidence = useMemo(() => run?.unit === "object" && run.records.some((record) => record.score != null), [run]);
  const labels = useMemo(() => [...new Set(run?.records.map((record) => record.label) || [])].sort(), [run]);
  const plotLabels = useMemo(() => [...new Set(currentRecords.map((record) => record.label))].sort(), [currentRecords]);
  const plotSplits = useMemo(() => [...new Set(currentRecords.map((record) => record.split))].sort(), [currentRecords]);
  const legendSeries = useMemo(() => {
    const available = new Set(currentRecords.map((record) => JSON.stringify([record.label, record.split])));
    return plotLabels.flatMap((label) => plotSplits
      .filter((split) => available.has(JSON.stringify([label, split])))
      .map((split) => ({ label, split, key: JSON.stringify([label, split]) })));
  }, [currentRecords, plotLabels, plotSplits]);
  const plotClassColors = useMemo(() => new Map(plotLabels.map((label, index) => [label, visualizeClassPalette[index % visualizeClassPalette.length]])), [plotLabels]);
  const canShowDisagreement = Boolean(currentRunId && activeModelId && (run?.records.length ?? 0) >= 3 && labels.length > 1);
  const disagreementKey = currentRunId && activeModelId ? `${currentRunId}:${activeModelId}` : null;
  const useDisagreement = canShowDisagreement && plotColorBy === "disagreement";
  const plottedRecords = useMemo(() => useDisagreement || hiddenLegendSeries.size === 0
    ? currentRecords : currentRecords.filter((point) => !hiddenLegendSeries.has(JSON.stringify([point.label, point.split]))),
  [currentRecords, hiddenLegendSeries, useDisagreement]);
  const currentDisagreement = disagreementResponse?.key === disagreementKey ? disagreementResponse : null;
  const disagreement = useDisagreement ? currentDisagreement?.result ?? undefined : undefined;
  const splits = useMemo(() => [...new Set(run?.records.map((record) => record.split) || [])].sort(), [run]);
  useEffect(() => {
    setHiddenLegendSeries(new Set());
  }, [currentRunId, activeModelId, currentView?.method, splitFilter, labelFilter, dimension, useDisagreement,
    objectMinShortPx, objectConfidenceMin, objectConfidenceMax]);
  const selectedRecord = selectedIndex === null ? null : run?.records[selectedIndex] || null;
  const selectedDiagnosticKey = currentRunId && activeModelId && selectedRecord
    ? JSON.stringify([currentRunId, activeModelId, selectedRecord.index]) : null;
  const inlineDiagnosticOpen = selectedDiagnosticKey !== null && closedDiagnosticKey !== selectedDiagnosticKey;
  const inlineDiagnosticSupported = activeModelId.startsWith("dinov2");
  const diagnosticMatchesSelection = Boolean(diagnosticReference && selectedDiagnosticKey === JSON.stringify([
    diagnosticReference.run_id, diagnosticReference.model_id, diagnosticReference.record_index,
  ]));
  const diagnosticsVisible = activeTool === "diagnostics"
    || (activeTool === "visualize" && inlineDiagnosticOpen && inlineDiagnosticSupported && diagnosticMatchesSelection);
  const sharedGalleryMetric = labelFilter === "all" && splitFilter === "all" ? rankingMetric : null;
  const selectionGallery = useSelectionGallery({
    runId: currentRunId, modelId: activeModelId, selection: selectedIndices, records: run?.records,
    points: currentView?.points, split: splitFilter,
    sharedRanking: sharedGalleryMetric ? rankingResults : null, sharedMetric: sharedGalleryMetric, sharedLoading: rankingLoading,
  });
  const viewerIndices = rankedViewerContext ?? selectionGallery.indices;
  const rankedViewer = rankedViewerContext !== null || selectedIndices.length === 0;
  const selectedViewPosition = selectedIndex === null ? -1 : viewerIndices.indexOf(selectedIndex);
  const crossTabViewerIndices = selectedRecord
    ? selectedViewPosition >= 0 ? viewerIndices : [selectedRecord.index]
    : [];
  const crossTabViewerPosition = selectedRecord && selectedViewPosition >= 0 ? selectedViewPosition : 0;

  useEffect(() => {
    if (!useDisagreement || !disagreementKey || !currentRunId || currentDisagreement) return;
    const controller = new AbortController();
    api.labelDisagreement(currentRunId, activeModelId, controller.signal)
      .then((result) => {
        if (!controller.signal.aborted) setDisagreementResponse({ key: disagreementKey, result });
      })
      .catch(() => {
        if (!controller.signal.aborted) setDisagreementResponse({ key: disagreementKey, result: null });
      });
    return () => controller.abort();
  }, [activeModelId, currentDisagreement, currentRunId, disagreementKey, useDisagreement]);

  useEffect(() => {
    setClosedDiagnosticKey((current) => current === selectedDiagnosticKey ? current : null);
  }, [selectedDiagnosticKey]);

  useEffect(() => {
    if (activeTool !== "visualize" || !inlineDiagnosticOpen || !inlineDiagnosticSupported || !selectedDiagnosticKey
      || !selectedRecord || diagnosticMatchesSelection) return;
    const controller = new AbortController();
    void openDiagnosticsReference(selectedRecord.index, selectedDiagnosticKey, controller.signal);
    return () => controller.abort();
  }, [activeTool, inlineDiagnosticOpen, inlineDiagnosticSupported, selectedDiagnosticKey, selectedRecord?.index, diagnosticMatchesSelection]);

  useEffect(() => {
    if (!diagnosticsVisible || !diagnosticReference) return;
    let active = true;
    api.diagnosticReference(diagnosticReference.context_id, currentRunId)
      .then((latest) => active && setDiagnosticReference(latest))
      .catch(() => active && setDiagnosticReference((current) => current ? {
        ...current,
        status: "stale",
        reason: "The source could not be verified; diagnostics remain blocked.",
      } : current));
    return () => { active = false; };
  }, [activeTool, diagnosticsVisible, diagnosticReference?.context_id, currentRunId]);

  useEffect(() => {
    if (!diagnosticsVisible || !diagnosticReference) return;
    let active = true;
    api.diagnosticHeadStatus(
      diagnosticReference.context_id,
      diagnosticResolution,
      currentRunId,
    ).then((status) => active && setDiagnosticHeadStatus(status))
      .catch(() => active && setDiagnosticHeadStatus({
        status: "stale",
        resolution: diagnosticResolution,
        reason: "The run or source could not be verified; head preparation is blocked.",
      }));
    return () => { active = false; };
  }, [
    activeTool,
    diagnosticsVisible,
    diagnosticReference?.context_id,
    diagnosticReference?.status,
    currentRunId,
    diagnosticResolution,
  ]);
  const usesKMeansBlocks = run !== null;
  const activeModelInRun = run?.models.includes(activeModelId) ?? false;
  const canSearchSimilar = activeModelInRun && (run?.records.length ?? 0) > 1;
  const selectionSearchIndex = selectedRecord?.index ?? selectedIndices[0];
  const availableDuplicateMethod = run?.unit === "object" ? "embedding" : duplicateMethod;
  const similarQueryIndex = similarChain[similarChain.length - 1] ?? null;
  const similarKey = JSON.stringify([currentRunId, activeModelId, similarQueryIndex, similarK]);
  const similarResults = similarResponse?.key === similarKey ? similarResponse.result : null;
  const canSearchText = Boolean(
    activeModelInRun && activeModelId.startsWith("chinese-clip"),
  );
  const predictionFolderReady = Boolean(predictionFolder.trim()) && (
    predictionFolder.startsWith("lv-anomaly-predictions:")
    || !window.cimHost?.chooseFile
    || Boolean(api.folderGrantIds([predictionFolder.trim()])[0])
  );

  useEffect(() => {
    textRequest.current += 1;
    textSearchSignature.current = "";
    rankingRequest.current += 1;
    duplicateRequest.current += 1;
    duplicateHandoffRequest.current += 1;
    setTextResults(null);
    setTextSearchInput(null);
    setTextError("");
    setTextLoading(false);
    setDuplicateResults(null);
    setDuplicateScanUsed(null);
    setDuplicateHandoff(null);
    setDuplicateIncludeHandled(false);
    setDuplicateNewRound(true);
    setDuplicateRounds([]);
    setDuplicateRoundId("");
    setDuplicateHandoffLoading(false);
    setDuplicateError("");
    setDuplicateLoading(false);
    setRankingResponse(null);
    setRankingError("");
    setRankingLoading(false);
    setRankingVisibleCount(24);
    setRankedViewerContext(null);
  }, [currentRunId]);

  useEffect(() => {
    const query = textQuery.trim();
    if (!query || !canSearchText || !currentRunId || visualizeAsideTab !== "similar") return;
    const signature = JSON.stringify([currentRunId, activeModelId, query, textResultCount]);
    if (textSearchSignature.current === signature) return;
    const timer = window.setTimeout(() => {
      if (textSearchSignature.current !== signature) void searchByText(query);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [activeModelId, canSearchText, currentRunId, textQuery, textResultCount, visualizeAsideTab]);

  useEffect(() => {
    let active = true;
    if (!duplicateResults?.results.length) {
      setDuplicateRounds([]);
      setDuplicateRoundId("");
      return () => { active = false; };
    }
    api.activeLearningRounds().then((response) => {
      if (!active) return;
      setDuplicateRounds(response.rounds);
      setDuplicateRoundId((current) => response.rounds.some((round) => round.round_id === current)
        ? current
        : response.rounds.at(-1)?.round_id || "");
    }).catch(() => {
      if (active) setDuplicateRounds([]);
    });
    return () => { active = false; };
  }, [duplicateResults]);

  useEffect(() => {
    const requestId = ++rankingRequest.current;
    const runId = currentRunId;
    setRankedViewerContext(null);
    if (!runId || (run?.records.length ?? 0) < 3 || !activeModelInRun) {
      setRankingResponse(null);
      setRankingError("");
      setRankingLoading(false);
      return () => { rankingRequest.current += 1; };
    }

    setRankingResponse(null);
    setRankingError("");
    setRankingLoading(true);
    api.rankings(runId, {
      model_id: activeModelId,
      metric: rankingMetric,
      label_filter: labelFilter === "all" ? undefined : labelFilter,
      split_filter: splitFilter === "all" ? undefined : splitFilter,
    }).then((result) => {
      if (rankingRequest.current !== requestId) return;
      setRankingResponse({ key: rankingKey, result });
      setRankingVisibleCount(24);
    }).catch((reason: unknown) => {
      if (rankingRequest.current !== requestId) return;
      setRankingError(reason instanceof Error ? reason.message : "Could not rank this run.");
    }).finally(() => {
      if (rankingRequest.current === requestId) setRankingLoading(false);
    });
    return () => { rankingRequest.current += 1; };
  }, [currentRunId, run?.records.length, activeModelId, activeModelInRun, rankingMetric, labelFilter, splitFilter, rankingKey]);

  useEffect(() => {
    const requestId = ++similarRequest.current;
    const runId = currentRunId;
    if (!similarChain.length || !runId || !canSearchSimilar || similarQueryIndex === null) {
      setSimilarResponse(null);
      setSimilarLoading(false);
      setSimilarError("");
      return () => { similarRequest.current += 1; };
    }

    setSimilarResponse(null);
    setSimilarError("");
    setSimilarLoading(true);
    api.similarImages(runId, {
      model_id: activeModelId,
      query_index: similarQueryIndex,
      k: similarK,
    }).then((result) => {
      if (similarRequest.current === requestId) setSimilarResponse({ key: similarKey, result });
    }).catch((reason: unknown) => {
      if (similarRequest.current !== requestId) return;
      setSimilarError(reason instanceof Error ? reason.message : "Could not find similar images.");
    }).finally(() => {
      if (similarRequest.current === requestId) setSimilarLoading(false);
    });
    return () => { similarRequest.current += 1; };
  }, [currentRunId, canSearchSimilar, similarChain.length, similarQueryIndex, activeModelId, similarK, similarKey]);

  useEffect(() => {
    const requestId = ++blockRequest.current;
    const runId = currentRunId;
    if (
      dimension !== 3 || !usesKMeansBlocks || !runId || !currentView || !currentRecords.length
    ) {
      setBlockData(null);
      setSelectedBlock(null);
      setBlockLoading(false);
      return () => { blockRequest.current += 1; };
    }

    const actualBlockCount = Math.min(blockCount, currentRecords.length);
    const blockId = selectedBlock !== null && selectedBlock < actualBlockCount
      ? selectedBlock : null;
    setBlockLoading(true);
    api.kmeansBlocks(runId, {
      model_id: activeModelId,
      method: currentView.method,
      k: blockCount,
      label_filter: labelFilter === "all" ? null : labelFilter,
      split_filter: splitFilter === "all" ? null : splitFilter,
      ...(run?.unit === "object" ? {
        min_short_px: objectMinShortPx, confidence_min: objectConfidenceMin, confidence_max: objectConfidenceMax,
      } : {}),
      block_id: blockId,
    }).then((result) => {
      if (blockRequest.current !== requestId) return;
      setBlockData(result);
      const availableBlocks = result.centers.filter((center) => center.count > 0);
      if (selectedBlock === null || !availableBlocks.some((center) => center.block_id === selectedBlock)) {
        setSelectedBlock(availableBlocks[0]?.block_id ?? null);
      }
    }).catch((reason: unknown) => {
      if (blockRequest.current !== requestId) return;
      setBlockData(null);
      setError(reason instanceof Error ? reason.message : "Could not prepare KMeans blocks.");
    }).finally(() => {
      if (blockRequest.current === requestId) setBlockLoading(false);
    });
    return () => { blockRequest.current += 1; };
  }, [
    dimension, usesKMeansBlocks, currentRunId, currentView, currentRecords.length,
    activeModelId, blockCount, labelFilter, splitFilter, selectedBlock,
    run?.unit, objectMinShortPx, objectConfidenceMin, objectConfidenceMax,
  ]);

  useEffect(() => {
    if (visualizeAsideTab === "prediction" && (run?.mode !== "detector" || !predictionFolderReady)) {
      setVisualizeAsideTab("selection");
    }
  }, [visualizeAsideTab, predictionFolderReady, run?.mode]);

  function toggleSelection(index: number) {
    setRankedViewerContext(null);
    setVisualizeAsideTab("selection");
    if (selectedIndices.includes(index)) {
      const next = selectedIndices.filter((current) => current !== index);
      setSelectedIndices(next);
      setSelectedIndex((current) => current === index ? (next[next.length - 1] ?? null) : current);
    } else {
      setSelectedIndices([...selectedIndices, index]);
      setSelectedIndex(index);
    }
  }

  function addSelection(indices: number[]) {
    const additions = [...new Set(indices)].filter((index) => run?.records[index] !== undefined);
    if (!additions.length) return;
    setRankedViewerContext(null);
    setVisualizeAsideTab("selection");
    setSelectedIndices((current) => [...new Set([...current, ...additions])]);
    setSelectedIndex(additions[additions.length - 1]);
  }

  function replaceSelection(indices: number[]) {
    const picked = [...new Set(indices)].filter((index) => run?.records[index] !== undefined);
    if (!picked.length) return;
    setRankedViewerContext(null);
    setVisualizeAsideTab("selection");
    setSelectedIndices(picked);
    setSelectedIndex(null);
  }

  function selectMainPlotPoint(index: number, additive: boolean) {
    if (!run?.records[index]) return;
    setVisualizeAsideTab("selection");
    if (additive) {
      toggleSelection(index);
      return;
    }
    setRankedViewerContext(null);
    if (selectedIndices.length !== 1 || selectedIndices[0] !== index) setSelectedIndices([index]);
    setSelectedIndex(index);
  }

  function selectMainPlotArea(indices: number[]) {
    const picked = [...new Set(indices)].filter((index) => run?.records[index] !== undefined);
    if (!picked.length || (picked.length === selectedIndices.length && picked.every((index, position) => index === selectedIndices[position]))) return;
    setRankedViewerContext(null);
    setVisualizeAsideTab("selection");
    setSelectedIndices(picked);
    setSelectedIndex(null);
  }

  function clearSelection() {
    setRankedViewerContext(null);
    setVisualizeAsideTab("selection");
    setSelectedIndices([]);
    setSelectedIndex(null);
  }

  async function addRecordsToCuration(
    indices: number[],
    source: string,
    scores: Record<number, number> = {},
  ) {
    if (!currentRunId || !indices.length || addingToCuration) return;
    setAddingToCuration(true);
    setError("");
    setNotice("");
    try {
      const result = await api.addCuration(currentRunId, indices, source, "", scores);
      setCurationCount(result.total);
      setNotice(t(`Added ${result.added} item(s) to curation; skipped ${result.skipped} duplicate(s).`,
        `已加入策展清單 ${result.added} 筆，略過 ${result.skipped} 筆重複項目。`));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not add the selected images to curation.", "無法將選取的影像加入策展清單。"));
    } finally {
      setAddingToCuration(false);
    }
  }

  async function addSelectedToCuration() {
    await addRecordsToCuration(selectedIndices, "manual");
  }

  function moveSelectedImage(direction: -1 | 1) {
    if (!viewerIndices.length) return;
    const current = selectedViewPosition >= 0 ? selectedViewPosition : 0;
    const next = Math.max(0, Math.min(viewerIndices.length - 1, current + direction));
    setSelectedIndex(viewerIndices[next]);
  }

  function openRankedImage(index: number) {
    const indices = rankingResults?.results.map((item) => item.index) || [];
    if (!indices.includes(index)) return;
    setRankedViewerContext(indices);
    setSelectedIndex(index);
  }

  async function exportRanking() {
    if (!currentRunId || !rankingResults) return;
    try {
      const blob = await api.rankingsCsv(currentRunId, {
        model_id: rankingResults.model_id,
        metric: rankingMetric,
        label_filter: labelFilter === "all" ? undefined : labelFilter,
        split_filter: splitFilter === "all" ? undefined : splitFilter,
      });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${rankingMetric}_ranking.csv`;
      link.click();
      URL.revokeObjectURL(url);
    } catch (reason) {
      setRankingError(reason instanceof Error ? reason.message : "Could not export the ranking.");
    }
  }

  function startSimilarSearch(index: number) {
    setRankedViewerContext(null);
    setVisualizeAsideTab("similar");
    textSearchSignature.current = "";
    textRequest.current += 1;
    setTextQuery("");
    setTextResults(null);
    setTextSearchInput(null);
    setTextError("");
    setSimilarK(Math.min(9, Math.max(1, (run?.records.length || 1) - 1)));
    setSelectedIndex(index);
    setSimilarChain([index]);
    setSimilarResponse(null);
    setSimilarError("");
  }

  function continueSimilarSearch(index: number) {
    setSelectedIndex(index);
    setSimilarChain((current) => current[current.length - 1] === index ? current : [...current, index]);
  }

  function truncateSimilarChain(position: number) {
    setSimilarChain((current) => current.slice(0, position + 1));
  }

  function closeSimilarSearch() {
    setSimilarChain([]);
    setSimilarResponse(null);
    setSimilarError("");
  }

  async function exportSimilarSearch() {
    const runId = currentRunId;
    if (!runId || similarQueryIndex === null) return;
    try {
      const blob = await api.similarImagesCsv(runId, {
        model_id: activeModelId,
        query_index: similarQueryIndex,
        k: similarK,
      });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "similar_group.csv";
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason) {
      setSimilarError(reason instanceof Error ? reason.message : "Could not export the similar-image results.");
    }
  }

  function duplicateScanInput(): DuplicateScanInput {
    return {
      method: availableDuplicateMethod,
      ...(availableDuplicateMethod === "embedding" ? { model_id: activeModelId } : {}),
      max_hamming: duplicateHamming,
      max_distance: duplicateDistance,
      cross_split_only: duplicateCrossSplit,
      max_pairs: 200,
    };
  }

  async function searchByText(queryText = textQuery) {
    const runId = currentRunId;
    const query = queryText.trim();
    if (!runId || !query || !canSearchText) return;
    const signature = JSON.stringify([runId, activeModelId, query, textResultCount]);
    if (textSearchSignature.current === signature) return;
    textSearchSignature.current = signature;
    const requestId = ++textRequest.current;
    setTextResults(null);
    setTextSearchInput(null);
    setTextError("");
    setSimilarChain([]);
    setSimilarResponse(null);
    setSimilarError("");
    setTextLoading(true);
    try {
      const input = {
        model_id: activeModelId,
        query,
        k: textResultCount,
      };
      const result = await api.textSearch(runId, input);
      if (textRequest.current === requestId) {
        setTextResults(result);
        setTextSearchInput(input);
      }
    } catch (reason) {
      if (textRequest.current === requestId) {
        textSearchSignature.current = "";
        setTextError(reason instanceof Error ? reason.message : "Could not search images by text.");
      }
    } finally {
      if (textRequest.current === requestId) setTextLoading(false);
    }
  }

  async function exportTextSearch() {
    const runId = currentRunId;
    const query = textResults?.query;
    if (!runId || !query || !textResults || !textSearchInput) return;
    try {
      const blob = await api.textSearchCsv(runId, textSearchInput);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "text_search.csv";
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason) {
      setTextError(reason instanceof Error ? reason.message : "Could not export text-search results.");
    }
  }

  async function scanDuplicateCandidates() {
    const runId = currentRunId;
    if (!runId || !run) return;
    const requestId = ++duplicateRequest.current;
    duplicateHandoffRequest.current += 1;
    const input = duplicateScanInput();
    setDuplicateResults(null);
    setDuplicateScanUsed(null);
    setDuplicateHandoff(null);
    setDuplicateIncludeHandled(false);
    setDuplicateHandoffLoading(false);
    setDuplicateError("");
    setDuplicateLoading(true);
    try {
      const result = await api.scanDuplicates(runId, input);
      if (duplicateRequest.current === requestId) {
        setDuplicateResults(result);
        setDuplicateScanUsed(input);
      }
    } catch (reason) {
      if (duplicateRequest.current === requestId) {
        setDuplicateError(reason instanceof Error ? reason.message : "Could not scan duplicate candidates.");
      }
    } finally {
      if (duplicateRequest.current === requestId) setDuplicateLoading(false);
    }
  }

  async function exportDuplicateCandidates() {
    const runId = currentRunId;
    if (!runId || !duplicateResults || !duplicateScanUsed || !duplicateMatchesModel) return;
    try {
      const blob = await api.duplicatePairsCsv(runId, duplicateScanUsed);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "duplicate_pairs.csv";
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason) {
      setDuplicateError(reason instanceof Error ? reason.message : "Could not export duplicate candidates.");
    }
  }

  async function sendDuplicateCandidatesToLabeling() {
    const runId = currentRunId;
    if (!runId || !duplicateResults?.results.length || !duplicateScanUsed || !duplicateMatchesModel) return;
    const requestId = ++duplicateHandoffRequest.current;
    setDuplicateHandoff(null);
    setDuplicateError("");
    setDuplicateHandoffLoading(true);
    try {
      const result = await api.sendDuplicatePairsToLabeling(runId, {
        ...duplicateScanUsed,
        include_handled: duplicateIncludeHandled,
        new_round: duplicateNewRound,
        round_id: duplicateNewRound ? null : duplicateRoundId || null,
      });
      if (duplicateHandoffRequest.current === requestId) {
        setDuplicateHandoff(result);
        if (result.created_round) setDuplicateRoundId(result.round_id);
      }
      void api.activeLearningRounds().then((response) => {
        if (duplicateHandoffRequest.current === requestId) setDuplicateRounds(response.rounds);
      }).catch(() => undefined);
    } catch (reason) {
      if (duplicateHandoffRequest.current === requestId) {
        setDuplicateError(reason instanceof Error ? reason.message : "Could not send duplicate pairs to Labeling.");
      }
    } finally {
      if (duplicateHandoffRequest.current === requestId) setDuplicateHandoffLoading(false);
    }
  }

  function addFolder(value = folderDraft) {
    const path = value.trim();
    if (!path) return;
    setFolders((current) => current.includes(path) ? current : [...current, path]);
    setFolderDraft("");
    setNotice("");
  }

  function effectiveFolders() {
    const selected = [...folders];
    const draft = folderDraft.trim();
    if (draft && !selected.includes(draft)) selected.push(draft);
    return selected;
  }

  function objectPolicyScope(selectedFolders: string[], modelId: string) {
    return JSON.stringify({
      folders: selectedFolders,
      modelId,
      classNames: classNamesDraft.split(",").map((name) => name.trim()).filter(Boolean),
    });
  }

  function objectPolicyProfileScope(selectedFolders: string[]) {
    return JSON.stringify({
      folders: selectedFolders,
      classNames: detectorClassNames(),
      preferClassNames: Boolean(classFile),
    });
  }

  function detectorClassNames() {
    return classFile?.names ?? classNamesDraft.split(/[\n,，]/).map((name) => name.trim()).filter(Boolean);
  }

  async function chooseClassesFile(file: File) {
    const invalid = t("Choose a classes.txt file with at least one name.", "請選擇至少包含一個類別名稱的 classes.txt。");
    try {
      const names = (await file.text()).split(/\r?\n/).map((name) => name.trim()).filter(Boolean);
      if (!names.length) throw new Error(invalid);
      setClassFile({ name: file.name, names });
      setError("");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not read classes.txt.", "無法讀取 classes.txt。"));
    }
  }

  const objectPolicyTuning = objectPolicySubmitting || (objectPolicyJob !== null
    && ["queued", "running", "cancelling"].includes(objectPolicyJob.state));
  const visibleObjectPolicyResult = objectPolicyTuneResult
    && objectPolicyTuneResult.scope === objectPolicyScope(effectiveFolders(), selectedModelIds[0] || "")
    ? objectPolicyTuneResult.result
    : null;
  const visibleObjectPolicyProfileMatch = objectPolicyProfileMatch
    && objectPolicyProfileMatch.scope === objectPolicyProfileScope(effectiveFolders())
    ? objectPolicyProfileMatch.match
    : null;

  async function runObjectPolicyAutotune() {
    const selectedFolders = effectiveFolders();
    const modelId = selectedModelIds[0];
    if (!selectedFolders.length) {
      setError(t("Choose an image folder before tuning object policy.", "請先選擇影像資料夾，再量測物件裁切設定。"));
      return;
    }
    if (!modelId) {
      setError(t("Choose an installed model before tuning object policy.", "請先選擇已安裝的模型，再量測物件裁切設定。"));
      return;
    }
    const classNames = detectorClassNames();
    setError("");
    setNotice("");
    setObjectPolicyTuneResult(null);
    setObjectPolicyJob(null);
    setObjectPolicySubmitting(true);
    setObjectPolicyProfileName(selectedFolders[0].split(/[\\/]/).filter(Boolean).at(-1) || "object-policy");
    try {
      const created = await api.createObjectPolicyAutotuneJob({
        folders: selectedFolders,
        folderGrantIds: api.folderGrantIds(selectedFolders),
        classNames,
        preferClassNames: Boolean(classFile),
        modelId,
      });
      setObjectPolicyJob({
        job_id: created.job_id,
        state: "queued",
        phase: "queued",
        done: 0,
        total: 0,
        percent: 0,
        message: "Waiting to start",
        run_id: null,
        error: null,
        can_cancel: true,
      });
      let latest: JobStatus | null = null;
      for (let attempt = 0; attempt < 18_000; attempt += 1) {
        latest = await api.job(created.job_id);
        setObjectPolicyJob(latest);
        if (["completed", "failed", "cancelled"].includes(latest.state)) break;
        await pause(350);
      }
      if (!latest || !["completed", "failed", "cancelled"].includes(latest.state)) {
        throw new Error("Object policy tuning is taking too long. Retry with a smaller dataset.");
      }
      if (latest.state === "failed") throw new Error(latest.error?.message || "Object policy tuning failed.");
      if (latest.state === "cancelled") {
        setNotice(t("Object policy tuning cancelled.", "已取消物件裁切設定量測。"));
        return;
      }
      if (!latest.result) throw new Error("The worker completed without returning tuning results.");
      setObjectPolicyTuneResult({
        jobId: created.job_id,
        scope: objectPolicyScope(selectedFolders, modelId),
        result: latest.result,
      });
      setNotice(t("Object policy tuning completed. Review the candidate scores before applying a policy.", "物件裁切設定量測完成。可先查閱各設定的分數，再選擇套用。"));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Object policy tuning failed.");
    } finally {
      setObjectPolicySubmitting(false);
    }
  }

  async function saveObjectPolicyProfile() {
    if (!objectPolicyTuneResult) return;
    try {
      const saved = await api.saveObjectPolicyProfile(
        objectPolicyTuneResult.jobId,
        objectPolicyProfileName,
      );
      setNotice(t(`Saved object policy profile “${saved.name}”.`, `已儲存物件裁切設定「${saved.name}」。`));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not save the object policy profile.");
    }
  }

  async function chooseFolder() {
    setError("");
    if (!window.cimHost?.chooseFile) {
      setNotice(t("Native folder picker is not connected. Enter a local folder path below.", "請在下方輸入本機資料夾路徑。"));
      return;
    }
    try {
      const chosen = await api.chooseNativeFolders();
      chosen.forEach((path) => addFolder(path));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("The folder picker failed.", "無法開啟資料夾選擇視窗。"));
    }
  }

  async function reauthorizeRememberedFolder(name: string) {
    setError("");
    setNotice("");
    if (!window.cimHost?.chooseFile) {
      setNotice(t("Reconnect NativeApp to choose this folder again.", "請先連線 NativeApp，再重新選擇這個資料夾。"));
      return;
    }
    try {
      const paths = await api.chooseNativeFolders();
      if (!paths.length) return;
      if (paths.length !== 1) throw new Error(t("Choose one folder at a time.", "請一次選擇一個資料夾。"));
      const selected = paths[0];
      const selectedName = api.folderName(selected);
      if (selectedName !== name) {
        throw new Error(t(`Choose “${name}” to restore its access.`, `請選擇「${name}」以恢復存取。`));
      }
      if (!api.folderGrantIds([selected])[0]) {
        throw new Error(t("NativeApp did not return folder access. Choose the folder again.", "NativeApp 沒有傳回資料夾授權，請重新選擇。"));
      }
      setFolders((current) => current.includes(selected) ? current : [...current, selected]);
      setFolderDraft("");
      setRememberedFolderNames((current) => {
        const index = current.indexOf(name);
        return index < 0 ? current : current.filter((_, position) => position !== index);
      });
      setNotice(t(`Folder access restored for “${name}”.`, `已恢復「${name}」的資料夾存取權。`));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("The folder picker failed.", "無法開啟資料夾選擇視窗。"));
    }
  }

  async function choosePredictionFolder() {
    if (!window.cimHost?.chooseFile) return;
    try {
      const paths = await api.chooseNativeFolders();
      if (!paths.length) return;
      if (paths.length !== 1) throw new Error(t("Choose one predictions folder.", "請選擇一個預測資料夾。"));
      setPredictionFolder(paths[0]);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("The folder picker failed.", "無法開啟資料夾選擇視窗。"));
    }
  }

  function toggleModel(modelId: string) {
    setSelectedModelIds((current) =>
      current.includes(modelId) ? current.filter((id) => id !== modelId) : [...current, modelId],
    );
  }

  function toggleMethod(method: ProjectionMethod) {
    if (method === "umap" && selectedMethods.includes("umap")) {
      setUmapReferenceEnabled(false);
      setUmapRebuildRequested(false);
    }
    setSelectedMethods((current) =>
      current.includes(method) ? current.filter((item) => item !== method) : [...current, method],
    );
  }

  async function changeAnalysisMode(mode: "classifier" | "detector") {
    if (mode === analysisMode || modeSwitching) return;
    setModeSwitching(true);
    setError("");
    let snapshotId = modeSnapshotId;
    try {
      if (modeUndo) {
        const cleared = await api.clearCuration();
        setCurationCount(cleared.total);
      } else if (run) {
        const snapshot = await api.snapshotAndClearCurationForModeSwitch();
        snapshotId = snapshot.snapshot_id;
        setModeSnapshotId(snapshotId);
        setCurationCount(snapshot.total);
      } else {
        const cleared = await api.clearCuration();
        setCurationCount(cleared.total);
      }
    } catch (reason) {
      setError(reason instanceof Error
        ? reason.message
        : t("Could not clear the curation list for the mode switch.", "無法在切換模式時清除策展清單。"));
      setModeSwitching(false);
      return;
    }
    if (run && !modeUndo) {
      const previousSnapshotId = snapshotId;
      setModeUndo(() => async () => {
        setModeSwitching(true);
        try {
          if (previousSnapshotId) {
            const restored = await api.restoreCurationModeSnapshot(previousSnapshotId);
            setCurationCount(restored.total);
          }
        } catch (reason) {
          setError(reason instanceof Error
            ? reason.message
            : t("Could not restore the previous curation list.", "無法復原先前的策展清單。"));
          setModeSwitching(false);
          return;
        }
        setAnalysisMode(analysisMode);
        setAnalysisUnit(analysisUnit);
        setFolders(folders);
        setRememberedFolderNames(rememberedFolderNames);
        setFolderDraft(folderDraft);
        setPredictionFolder(predictionFolder);
        setClassNamesDraft(classNamesDraft);
        setClassFile(classFile);
        setObjectPolicy(objectPolicy);
        setSelectedModelIds(selectedModelIds);
        setSelectedMethods(selectedMethods);
        setUmapReferenceEnabled(umapReferenceEnabled);
        setUmapRebuildRequested(umapRebuildRequested);
        restoringView.current = Boolean(run);
        setRun(run);
        setCurrentRunId(currentRunId);
        setLastRunSetup(lastRunSetup);
        setJob(job);
        setActiveModelId(activeModelId);
        setActiveMethod(activeMethod);
        setSelectedIndices(selectedIndices);
        setSelectedIndex(selectedIndex);
        setLabelFilter(labelFilter);
        setSplitFilter(splitFilter);
        setDimension(dimension);
        setSelectedBlock(selectedBlock);
        setRankedViewerContext(rankedViewerContext);
        setSimilarChain(similarChain);
        setPlotColorBy(plotColorBy);
        setError("");
        setNotice("");
        setModeSnapshotId(null);
        setModeUndo(null);
        setModeSwitching(false);
      });
    }
    setAnalysisMode(mode);
    setAnalysisUnit(mode === "detector" ? "object" : "image");
    setUmapReferenceEnabled(false);
    setUmapRebuildRequested(false);
    setFolders([]);
    setRememberedFolderNames([]);
    setFolderDraft("");
    clearDisplayedRun();
    setError("");
    setNotice(run || modeUndo
      ? t("The mode changed. You can restore the previous setup, results, and curation list.", "已切換分析模式，可復原先前的設定、結果與策展清單。")
      : t("The mode changed and the curation list was cleared.", "已切換分析模式，策展清單已清除。"));
    setModeSwitching(false);
  }

  function discardModeSnapshot() {
    if (!modeSnapshotId) return;
    const snapshotId = modeSnapshotId;
    setModeSnapshotId(null);
    void api.discardCurationModeSnapshot(snapshotId).catch(() => {});
  }

  function clearDisplayedRun() {
    setRun(null);
    setCurrentRunId(null);
    setLastRunSetup(null);
    setJob(null);
    resetResultViewport();
  }

  function resetResultSelection() {
    closeSimilarSearch();
    clearSelection();
    setSelectedBlock(null);
    setBlockData(null);
    setHiddenLegendSeries(new Set());
    setObjectImageView("crop");
  }

  function resetResultViewport() {
    resetResultSelection();
    setLabelFilter("all");
    setSplitFilter("all");
    setDimension(2);
  }

  async function runAnalysisNow() {
    if (rememberedFolderNames.length) {
      setError(t("Choose the remaining folders again or remove them from the saved setup.", "請重新選取其餘資料夾，或從已儲存的設定移除它們。"));
      return;
    }
    const selectedFolders = [...folders];
    const draft = folderDraft.trim();
    if (draft && !selectedFolders.includes(draft)) selectedFolders.push(draft);
    if (!selectedFolders.length) {
      setError(t("Choose an image folder.", "請先選擇資料夾。"));
      return;
    }
    if (!selectedModelIds.length) {
      setError(t("Choose at least one installed model.", "請至少選擇一個已安裝的模型。"));
      return;
    }
    if (!selectedMethods.length) {
      setError(t("Choose at least one projection method.", "請至少選擇一種投影方式。"));
      return;
    }
    if (draft) {
      setFolders(selectedFolders);
      setFolderDraft("");
    }
    const classNames = detectorClassNames();
    await executeVisualization(
      () => api.createJob(selectedFolders, selectedModelIds, selectedMethods, {
        mode: analysisMode,
        unit: analysisUnit,
        classNames,
        preferClassNames: Boolean(classFile),
        umapReference: umapReferenceEnabled,
        umapRebuild: umapReferenceEnabled && umapRebuildRequested,
        folderGrantIds: api.folderGrantIds(selectedFolders),
        ...(analysisUnit === "object" ? { objectPolicy } : {}),
      }),
      selectedFolders,
    );
  }

  function requestCleanlabLeave(action: () => void) {
    if (cleanlabState.current.saving) return;
    if (cleanlabState.current.dirty) {
      setPendingCleanlabLeave(() => action);
      return;
    }
    action();
  }

  function runAnalysis() {
    requestCleanlabLeave(() => { void runAnalysisNow(); });
  }

  async function runDemoAnalysis() {
    requestCleanlabLeave(() => { void executeVisualization(api.createVisualizeDemo, [], true); });
  }

  async function executeVisualization(createJob: () => Promise<{ job_id: string }>, submittedFolders: string[], demo = false) {
    const launchFocus = document.activeElement;
    const submission = { mode: analysisMode, folders: submittedFolders, showResult: true };
    pendingVisualization.current = submission;
    setError("");
    setNotice("");
    setBusy(true);
    setJob(null);
    try {
      const created = await createJob();
      if (submission.showResult) {
        setSetupOpen(false);
        requestAnimationFrame(() => {
          const active = document.activeElement;
          if (active === launchFocus || active === document.body) visualizeHeading.current?.focus();
        });
      }
      setJob({
        job_id: created.job_id,
        state: "queued",
        phase: "queued",
        done: 0,
        total: 0,
        percent: 0,
        message: "Waiting to start",
        run_id: null,
        error: null,
        can_cancel: true,
      });
      let latest: JobStatus | null = null;
      for (let attempt = 0; attempt < 18_000; attempt += 1) {
        latest = await api.job(created.job_id);
        setJob(latest);
        if (["completed", "failed", "cancelled"].includes(latest.state)) break;
        await pause(350);
      }
      if (!submission.showResult) return;
      if (!latest || !["completed", "failed", "cancelled"].includes(latest.state)) {
        throw new Error(t("The analysis is taking too long. Retry with a smaller dataset.", "分析耗時過長。請改用較小的資料集再試。"));
      }
      if (latest.state === "failed") throw new Error(latest.error?.message || t("The analysis failed.", "分析失敗。"));
      if (latest.state === "cancelled") {
        setSetupOpen(true);
        setNotice(t("Analysis cancelled. You can update the selection and run it again.", "分析已取消。可調整設定後重新執行。"));
        return;
      }
      if (!latest.run_id) throw new Error(t("The worker completed without returning a run result.", "分析服務已完成，但未回傳結果。"));
      const result = await api.run(latest.run_id);
      if (!submission.showResult) return;
      if (run) {
        resetResultSelection();
        setLabelFilter((label) => result.records.some((record) => record.label === label) ? label : "all");
        setSplitFilter((split) => result.records.some((record) => record.split === split) ? split : "all");
        if (result.records.length < 3 || !result.records.some((record) => record.label !== result.records[0].label)) {
          setPlotColorBy("class");
        }
      } else {
        resetResultViewport();
        setPlotColorBy("class");
      }
      setRun(result);
      setCurrentRunId(latest.run_id);
      setLastRunSetup({ key: currentSetup, folders: submittedFolders });
      discardModeSnapshot();
      setModeUndo(null);
      setDisagreementResponse(null);
      if (umapReferenceEnabled && result.umap_reference?.enabled) setUmapRebuildRequested(false);
      const demoNotice = demo ? t("The detector sample is ready. Your own analysis setup is still available.", "偵測範例已完成。原先的分析設定已保留。") : "";
      setNotice([demoNotice, ...result.warnings.map((warning) => t(warning, traditionalRunWarning(warning)))].filter(Boolean).join(" "));
    } catch (reason) {
      if (submission.showResult) {
        setSetupOpen(true);
        setError(reason instanceof Error ? reason.message : t("The analysis failed.", "分析失敗。"));
      }
    } finally {
      pendingVisualization.current = null;
      setBusy(false);
      if (!submission.showResult) setJob(null);
    }
  }

  async function openDiagnosticsReference(recordIndex: number, inlineKey?: string, signal?: AbortSignal) {
    if (!currentRunId || !run || !activeModelId) return;
    if (diagnosticReference?.run_id === currentRunId && diagnosticReference.model_id === activeModelId
      && diagnosticReference.record_index === recordIndex) {
      if (!inlineKey) setActiveTool("diagnostics");
      return;
    }
    if (inlineKey) setInlineDiagnosticError(null);
    else setError("");
    const requestId = ++diagnosticRequest.current;
    try {
      const reference = await api.createDiagnosticReference(currentRunId, recordIndex, activeModelId);
      if (signal?.aborted || requestId !== diagnosticRequest.current) return;
      setDiagnosticReference(reference);
      setDiagnosticResolution(reference.unit === "object" ? run.object_policy?.target_res ?? 224 : 224);
      setDiagnosticScope(reference.unit === "object" ? "object_crop" : "whole_image");
      setDiagnosticHeadIndex((current) => Math.min(current, (dinoDiagnosticHeads[reference.model_id] ?? 6) - 1));
      setDiagnosticTargetClass("");
      setDiagnosticHeadStatus(null);
      setDiagnosticHeadLoading(false);
      setDiagnosticHeadError("");
      setDiagnosticExplanation(null);
      setDiagnosticExplanationLoading(false);
      setDiagnosticExplanationError("");
      if (!inlineKey) setActiveTool("diagnostics");
    } catch (reason) {
      if (!signal?.aborted && requestId === diagnosticRequest.current) {
        setDiagnosticExplanationLoading(false);
        const message = reason instanceof Error ? reason.message : t("Could not create the diagnostics reference.", "無法建立診斷來源。");
        if (inlineKey) setInlineDiagnosticError({ key: inlineKey, message });
        else setError(message);
      }
    }
  }

  async function recheckDiagnosticsReference() {
    if (!diagnosticReference) return;
    const contextId = diagnosticReference.context_id;
    const requestId = diagnosticRequest.current;
    try {
      const latest = await api.diagnosticReference(contextId, currentRunId);
      if (requestId !== diagnosticRequest.current) return;
      setDiagnosticReference(latest);
      if (latest.status !== "current") {
        setDiagnosticHeadStatus(null);
        setDiagnosticExplanation(null);
      }
    } catch {
      if (requestId !== diagnosticRequest.current) return;
      setDiagnosticHeadStatus(null);
      setDiagnosticExplanation(null);
      setDiagnosticReference((current) => current ? {
        ...current,
        status: "stale",
        reason: "The source could not be verified; diagnostics remain blocked.",
      } : current);
    }
  }

  async function prepareDiagnosticHead(reference: DiagnosticReference, runId: string, requestId: number) {
    setDiagnosticHeadLoading(true);
    setDiagnosticHeadError("");
    setDiagnosticHeadStatus(null);
    try {
      const status = await api.buildDiagnosticHead(
        reference.context_id,
        diagnosticResolution,
        runId,
      );
      if (requestId !== diagnosticRequest.current) return false;
      setDiagnosticHeadStatus(status);
      setDiagnosticExplanation(null);
      setDiagnosticExplanationError("");
      return status.status === "ready";
    } catch (reason) {
      if (requestId === diagnosticRequest.current) {
        setDiagnosticHeadError(reason instanceof Error ? reason.message : t("The classifier head could not be prepared.", "無法準備分類頭。"));
        setDiagnosticHeadStatus({
          status: "not_ready",
          resolution: diagnosticResolution,
          reason: "No matching head was saved; you can retry this action.",
        });
      }
      return false;
    } finally {
      if (requestId === diagnosticRequest.current) setDiagnosticHeadLoading(false);
    }
  }

  async function buildDiagnosticHead() {
    if (!diagnosticReference || !currentRunId || !canPrepareDiagnosticHead) return;
    await prepareDiagnosticHead(diagnosticReference, currentRunId, ++diagnosticRequest.current);
  }

  async function runDiagnosticExplanation() {
    if (!diagnosticReference || !currentRunId || currentRunId !== diagnosticReference.run_id) return;
    if (!canExplainDiagnostic) return;
    const requestId = ++diagnosticRequest.current;
    setDiagnosticExplanationLoading(true);
    setDiagnosticExplanationError("");
    setDiagnosticExplanation(null);
    try {
      const attributionMethod = diagnosticNeedsHead ? "global_channel" : diagnosticAttributionMethod;
      const displayMode = diagnosticNeedsHead ? "signed" : diagnosticDisplayMode;
      if (diagnosticNeedsHead) {
        setDiagnosticAttributionMethod(attributionMethod);
        setDiagnosticDisplayMode(displayMode);
        setDiagnosticTargetClass("");
        if (!await prepareDiagnosticHead(diagnosticReference, currentRunId, requestId)) return;
      }
      const input: DiagnosticExplanationInput = {
        current_run_id: currentRunId,
        resolution: diagnosticResolution,
        method: diagnosticMethod,
        scope: diagnosticMethod === "attention" ? diagnosticScope : undefined,
        attention_method: diagnosticAttentionMethod,
        head_index: diagnosticAttentionMethod === "single_head" ? diagnosticHeadIndex : null,
        target_class: diagnosticMethod === "gradcam" && !diagnosticNeedsHead && diagnosticTargetClass ? diagnosticTargetClass : null,
        attribution_method: diagnosticMethod === "gradcam" ? attributionMethod : undefined,
        display_mode: displayMode,
      };
      const result = await api.createDiagnosticExplanation(diagnosticReference.context_id, input);
      if (requestId === diagnosticRequest.current) setDiagnosticExplanation(result);
    } catch (reason) {
      if (requestId === diagnosticRequest.current) {
        setDiagnosticExplanationError(reason instanceof Error ? reason.message : t("The explanation could not be generated.", "無法產生歸因結果。"));
      }
    } finally {
      if (requestId === diagnosticRequest.current) setDiagnosticExplanationLoading(false);
    }
  }

  function downloadDiagnosticJson() {
    if (!diagnosticExplanation) return;
    const metadata = Object.fromEntries(
      Object.entries(diagnosticExplanation).filter(([key]) =>
        key !== "alternate_view" && !key.endsWith("_png_base64"),
      ),
    );
    metadata.overlay_opacity = diagnosticOpacity;
    metadata.show_patch_grid = diagnosticShowGrid;
    const blob = new Blob([JSON.stringify(metadata, null, 2)], { type: "application/json" });
    const objectUrl = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = "diagnostic-evidence.json";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 0);
  }

  function selectActiveModel(value: string) {
    requestCleanlabLeave(() => {
      setActiveModelId(value);
      const available = run?.views.filter((view) => view.model_id === value) || [];
      if (!available.some((view) => view.method === activeMethod) && available[0]) {
        setActiveMethod(available[0].method);
      }
    });
  }

  function navigateTo(tool: Workspace) {
    requestCleanlabLeave(() => navigateToNow(tool));
  }

  const datasetGrant = api.folderGrantIds(folders)[0];
  const reviewedGrant = lastRunSetup?.folders.length === 1
    ? api.folderGrantIds(lastRunSetup.folders)[0] : null;
  useViewerSync(run?.mode === "detector" && reviewedGrant === datasetGrant ? currentRunId : null, reviewedGrant);
  const pendingRecord = useRef<number | null>(null);
  useDatasetCenter(connected && setupStorageMode==="managed", incoming=>{
    if (busy || modeSwitching || detectorCaseLink || initialCaseLink) {
      if (!incoming.automatic) setNotice("請先完成目前分析，再開啟資料集。");
      return;
    }
    if (incoming.automatic && datasetGrant) return;
    if (run && !window.confirm("切換資料集會關閉目前的視覺化結果，是否繼續？")) return;
    if (run) clearDisplayedRun();
    const {grant,position}=incoming;
    const restored = [grant,...(incoming.related || [])].map(g=>api.restoreVisualizeFolder({
      name:g.display_name, grant_id:g.grant_id, selection:"@nativeapp-folder:"+g.grant_id}));
    setFolders(restored); setFolderDraft("");
    setRememberedFolderNames(current=>current.filter(name=>!restored.some(f=>api.folderName(f)===name)));
    pendingRecord.current=position.index ? position.index-1 : null;
    const tool=position.tool;
    navigateToNow(tool && ["visualize","compare","coverage","anomaly","fewshot","groupdiff","evaluation","curation",
      "feedback","false_positive","class_similarity","label_quality","diagnostics"].includes(tool) ? tool as Workspace : "visualize");
    setNotice("已接續資料集。需要新的分析結果時，請執行分析。");
  });
  useEffect(()=>{
    const at=pendingRecord.current;
    if (!run || at===null) return;
    pendingRecord.current=null;
    if (run.records.some(record=>record.index===at)) setSelectedIndex(at);
  },[run]);
  useDatasetPosition(datasetGrant, folders.length ? {
    tool:activeTool,name:api.folderName(folders[0]),mode:analysisMode,
    index:selectedIndex!==null ? selectedIndex+1 : (pendingRecord.current ?? -1)+1,
    total:run?.records.length ?? 0
  }:null,api.folderGrantIds(folders.slice(1)).filter((g):g is string=>!!g));

  function navigateToNow(tool: Workspace) {
    if (activeTool === "groupdiff" && tool !== "groupdiff") groupDiffScrollPosition.current = window.scrollY;
    if (activeTool === "false_positive" && tool !== activeTool) setInitialCaseLink(null);
    if (detectorCaseLink && tool !== "diagnostics") {
      replaceCaseLocation(null);
      setInitialCaseLink(null);
      setDetectorCaseLink(null);
    }
    if (tool === "visualize" && activeTool !== tool && !window.matchMedia(compactSetupQuery).matches) setSetupOpen(true);
    if (tool === "feedback") setFeedbackRequest((current) => current + 1);
    else setFeedbackRequest(0);
    if (retainedWorkspaces.has(tool)) {
      setMountedWorkspaces((current) => current.has(tool) ? current : new Set([...current, tool]));
    }
    setActiveTool(tool);
  }

  function openDetectorCase(target: FalsePositiveCaseLink) {
    const link = { ...target, diagnostic: true };
    replaceCaseLocation(link);
    setDetectorCaseLink(link);
    setActiveTool("diagnostics");
    window.scrollTo(0, 0);
  }

  function returnToDetectorCase(sourceId?: string, caseSection?: DetectorCaseSection,
                                comparison?: { itemId: string; evidenceId: string }) {
    if (!detectorCaseLink) return;
    const link = { caseId: detectorCaseLink.caseId, regionId: comparison?.itemId ?? detectorCaseLink.regionId,
      sourceId: sourceId ?? detectorCaseLink.sourceId, caseSection, attributionEvidenceId: comparison?.evidenceId };
    replaceCaseLocation(link);
    setInitialCaseLink(link);
    setDetectorCaseLink(null);
    setActiveTool("false_positive");
    window.scrollTo(0, 0);
  }

  useEffect(() => {
    if (activeTool !== "groupdiff") return;
    const frame = window.requestAnimationFrame(() => window.scrollTo(0, groupDiffScrollPosition.current));
    return () => window.cancelAnimationFrame(frame);
  }, [activeTool]);

  // Bind a NativeApp return to the batch and analysis that initiated it.
  const nativeBatch = useRef<{ id: string; runId: string | null; complete: boolean } | null>(null);
  useEffect(() => {
    const host = window.parent;
    if (host === window) return;
    let active = true;
    function rememberBatch(event: Event) {
      nativeBatch.current = { id: (event as CustomEvent<string>).detail, runId: currentRunId, complete: false };
    }
    async function receiveReturn(event: MessageEvent) {
      const data = event.data;
      if (event.source !== host || !["null", "file://", window.location.origin].includes(event.origin)
          || data?.type !== "NATIVEAPP_LABELING_RETURN" || typeof data.requestId !== "string") return;
      const batch = nativeBatch.current;
      if (!batch || batch.id !== data.handoffId) return;
      const reply = (ok: boolean, error?: string) => host.postMessage({
        type: "NATIVEAPP_LABELING_RETURN_RESULT", requestId: data.requestId, handoffId: batch.id, ok, error,
      }, event.origin === "null" || event.origin === "file://" ? "*" : event.origin);
      try {
        if (!currentRunId || (batch.runId && currentRunId !== batch.runId)) {
          throw new Error("請先在 LV 載入送標時的資料集，再返回這個批次。");
        }
        if (batch.id.startsWith("cleanlab_")) {
          await new Promise<void>((resolve, reject) => {
            const unhandled = window.dispatchEvent(new CustomEvent("lv-cleanlab-return", {
              cancelable:true, detail:{hid:batch.id,resolve,reject}
            }));
            if (unhandled) reject(new Error("請回到原本的 CleanLab 檢查頁面回讀。"));
          });
          reply(true);
          return;
        }
        if (!batch.complete) {
          const result = await api.applyLabelingReadback(batch.id, currentRunId);
          batch.complete = result.complete;
        }
        const updated = await api.run(currentRunId);
        if (!active || nativeBatch.current !== batch) {
          reply(false, "LV 的分析已切換。請在原批次查看已儲存的標註。");
          return;
        }
        setRun(updated);
        setFeedbackRequest((value) => value + 1);
        setMountedWorkspaces((current) => current.has("feedback") ? current : new Set([...current, "feedback"]));
        setActiveTool("feedback");
        reply(true);
      } catch (error) {
        reply(false, error instanceof Error ? error.message : "無法套用此批次的標註。");
      }
    }
    window.addEventListener("lv-labeling-sent", rememberBatch);
    window.addEventListener("message", receiveReturn);
    return () => {
      active = false;
      window.removeEventListener("lv-labeling-sent", rememberBatch);
      window.removeEventListener("message", receiveReturn);
    };
  }, [currentRunId]);

  function retryWorker() {
    setWorkerStatus("connecting");
    setLoadingModels(true);
    setWorkerAttempt((attempt) => attempt + 1);
  }

  function openSetupFromCanvas() {
    setSetupOpen(true);
    if (!effectiveFolders().length && window.cimHost?.chooseFile) {
      void chooseFolder();
      return;
    }
    requestAnimationFrame(() => (effectiveFolders().length ? modelSetupTitle.current : folderPathInput.current)?.focus());
  }

  const hasFolders = effectiveFolders().length > 0;
  const currentSetup = JSON.stringify({
    folders: effectiveFolders(), models: selectedModelIds, methods: selectedMethods,
    mode: analysisMode, unit: analysisUnit,
    classNames: analysisMode === "detector" ? detectorClassNames() : [],
    preferClassNames: analysisMode === "detector" && Boolean(classFile),
    policy: analysisUnit === "object" ? objectPolicy : null,
    umapReference: umapReferenceEnabled,
  });
  const canPickFolder = Boolean(window.cimHost?.chooseFile);
  const canReviewRun = Boolean(run && currentRunId);
  const hasDiagnostics = Boolean(diagnosticReference);
  const diagnosticsSupported = Boolean(diagnosticReference?.model_id.startsWith("dinov2"));
  const diagnosticHeadLimit = dinoDiagnosticHeads[diagnosticReference?.model_id ?? ""] ?? 6;
  const diagnosticResolutions = diagnosticReference?.unit === "object" ? [168, 196, 224, 280, 336, 392, 448] : [224, 336, 448];
  const diagnosticSourceCurrent = diagnosticsSupported && diagnosticReference?.status === "current"
    && currentRunId === diagnosticReference.run_id;
  const diagnosticHeadReady = diagnosticHeadStatus?.status === "ready";
  const canPrepareDiagnosticHead = diagnosticSourceCurrent && diagnosticHeadStatus?.status === "not_ready";
  const diagnosticNeedsHead = diagnosticMethod === "gradcam" && canPrepareDiagnosticHead;
  const canExplainDiagnostic = diagnosticSourceCurrent
    && (diagnosticMethod === "attention" || diagnosticHeadReady || diagnosticNeedsHead);
  const showingObjectCrop = run?.unit === "object" && objectImageView === "crop";
  const recordThumbnailSuffix = run?.unit === "object" ? "crop" : "thumbnail";
  const canShowAnnotationBoxes = run?.mode === "detector" && !showingObjectCrop;
  const showSelectedBox = run?.unit === "object" && !showingObjectCrop && showAnnotationOverlay;
  const reviewPanelActive = visualizeAsideTab === "sampling" || visualizeAsideTab === "prediction"
    || visualizeAsideTab === "health" || visualizeAsideTab === "bucket";
  const activeReviewTool: ReviewTool = reviewPanelActive ? visualizeAsideTab as ReviewTool : "sampling";
  const selectedImageUrl = selectedRecord && run && currentRunId
    ? localApiUrl(`/api/v1/runs/${encodeURIComponent(currentRunId)}/images/${selectedRecord.index}${showingObjectCrop ? "/crop" : canShowAnnotationBoxes && showAnnotationOverlay ? "/overlay" : ""}`)
    : "";
  const imagePreviewFailed = failedPreviewUrl === selectedImageUrl;
  const filteredSelectionCount = useMemo(() => {
    if (!selectedIndices.length) return 0;
    const visible = new Set(plottedRecords.map(({ index }) => index));
    return selectedIndices.filter((index) => !visible.has(index)).length;
  }, [selectedIndices, plottedRecords]);
  const displayingPreviousRun = Boolean(run && job?.run_id !== currentRunId);
  const setupChanged = Boolean(run && lastRunSetup && currentSetup !== lastRunSetup.key);
  const runRequirement = workerStatus === "connecting" ? t("Waiting for the local worker.", "等待本機運算服務連線。")
    : workerStatus === "offline" ? t("Start the LV local worker, then select Retry in the header.", "請啟動 LV 本機服務，再按上方的「重試」。")
    : workerStatus === "incompatible" ? t("Start the worker that came with this version of LV, then retry.", "請啟動與此版本相符的 LV 服務後重試。")
    : !models.length ? t("A local feature model is required.", "請先安裝本機特徵模型。")
    : rememberedFolderNames.length ? t("Choose the remaining folders again or remove them from the saved setup.", "請重新選取其餘資料夾，或從已儲存的設定移除它們。")
    : !selectedModelIds.length ? t("Select a feature model.", "請選擇特徵模型。")
    : !selectedMethods.length ? t("Select a projection method.", "請選擇投影方法。")
    : "";
  const analysisFeedback = <>
    {error && <div className="alert alert-error" role="alert">{error}</div>}
    {notice && <div className="alert alert-info" role="status">{notice}</div>}
  </>;
  const diagnosticContent = diagnosticReference && diagnosticsVisible ? <>
    <div
      className={`diagnostic-reference-status diagnostic-status-${diagnosticReference.status}`}
      data-testid="diagnostic-reference-status"
      role={diagnosticReference.status === "current" ? "status" : "alert"}
      aria-live="polite"
    >
      {t(`Context ${diagnosticReference.status}: ${diagnosticReference.reason}`, {
        current: "來源已確認，所選資料與這次資料探索一致。",
        stale: "來源影像已變更或目前無法驗證。請重新分析資料後再開啟診斷。",
        incompatible: "資料探索已產生新結果。此診斷來源屬於先前的分析。",
      }[diagnosticReference.status])}
    </div>
    <dl className="diagnostic-reference-details">
      <div><dt>{t("Image", "影像")}</dt><dd data-testid="diagnostic-reference-image">{diagnosticReference.filename}</dd></div>
      <div><dt>{t("Label / split", "類別／資料分割")}</dt><dd>{diagnosticReference.label || "—"} / {diagnosticReference.split || "—"}</dd></div>
      <div><dt>{t("Model", "模型")}</dt><dd>{diagnosticReference.model_id}</dd></div>
      <div><dt>{t("Visualize run", "資料探索分析")}</dt><dd data-testid="diagnostic-reference-run">{diagnosticReference.run_id}</dd></div>
      <div><dt>{t("Source SHA-256", "來源 SHA-256")}</dt><dd data-testid="diagnostic-reference-hash">{diagnosticReference.source_sha256 || t("Unavailable", "無法取得")}</dd></div>
      {diagnosticReference.object_index !== null && <div><dt>{t("Object", "物件")}</dt><dd>{diagnosticReference.object_index + 1}</dd></div>}
    </dl>
    <p className="diagnostics-no-auto-inference" data-testid="diagnostics-no-auto-inference">{t("Opening this page only checks the selected source reference. It does not start model inference.", "開啟此頁只會確認所選影像的來源。按下分析按鈕後才會執行模型推論。")}</p>
    <section className="diagnostic-head-panel" aria-labelledby="diagnostic-head-title">
      <h2 id="diagnostic-head-title">{t("Classifier head", "分類頭")}</h2>
      <label htmlFor="diagnostic-resolution">{t("Analysis resolution", "分析解析度")}</label>
      <select
        id="diagnostic-resolution"
        data-testid="diagnostic-resolution"
        value={diagnosticResolution}
        disabled={diagnosticExplanationLoading || diagnosticHeadLoading}
        onChange={(event) => {
          setDiagnosticResolution(Number(event.target.value) as DiagnosticResolution);
          setDiagnosticHeadStatus(null);
          setDiagnosticHeadError("");
          setDiagnosticExplanation(null);
          setDiagnosticExplanationError("");
        }}
      >
        {diagnosticResolutions.map((size) => <option key={size} value={size}>
          {t(`${size}×${size} · ${size / 14}×${size / 14} patches`, `${size}×${size}・${size / 14}×${size / 14} 區塊`)}
        </option>)}
      </select>
      {diagnosticHeadStatus && <div
        className={`diagnostic-head-status diagnostic-status-${diagnosticHeadStatus.status === "ready" ? "current" : diagnosticHeadStatus.status === "not_ready" ? "stale" : diagnosticHeadStatus.status}`}
        data-testid="diagnostic-head-status"
        role={diagnosticHeadStatus.status === "ready" || diagnosticHeadStatus.status === "not_ready" ? "status" : "alert"}
        aria-live="polite"
      >
        {diagnosticHeadStatus.status === "ready"
          ? t(`Head ready: ${diagnosticHeadStatus.resolution}×${diagnosticHeadStatus.resolution} · ${diagnosticHeadStatus.training_samples} records · ${diagnosticHeadStatus.classes?.join(", ") || "no classes"}${diagnosticHeadStatus.reused ? " · reused" : ""}`,
            `分類頭已就緒・${diagnosticHeadStatus.resolution}×${diagnosticHeadStatus.resolution}・${diagnosticHeadStatus.training_samples} 筆資料・${diagnosticHeadStatus.classes?.join("、") || "無類別"}${diagnosticHeadStatus.reused ? "・沿用" : ""}`)
          : diagnosticHeadStatus.status === "not_ready"
            ? t(`Head not prepared: ${diagnosticHeadStatus.reason}`, "尚未準備符合此解析度的分類頭。")
            : t(`Head ${diagnosticHeadStatus.status}: ${diagnosticHeadStatus.reason}`, "來源或分析結果已改變，請以目前資料重新準備分類頭。")}
      </div>}
      {diagnosticHeadStatus?.status === "ready" && <section className="diagnostic-head-evaluation" data-testid="diagnostic-head-evaluation" aria-label={t("Classifier head evaluation", "分類頭評估")}>
        <h3>{t("Current classification", "目前分類結果")}</h3>
        <p>{t("Actual", "標註類別")} {diagnosticHeadStatus.actual_class || "—"} · {t("Predicted", "預測類別")} {diagnosticHeadStatus.predicted_class || "—"} · {t("Confidence", "信心")} {typeof diagnosticHeadStatus.predicted_probability === "number" ? `${(diagnosticHeadStatus.predicted_probability * 100).toFixed(1)}%` : "—"} · {diagnosticHeadStatus.probability_calibrated ? t("calibrated", "已校準") : t("uncalibrated", "未校準")}</p>
        <h3>{t("Cross-validation (OOF)", "交叉驗證（OOF）")}</h3>
        {diagnosticHeadStatus.oof_available ? <>
          <p>{diagnosticHeadStatus.oof_samples} {t("samples", "筆")} · {diagnosticHeadStatus.oof_folds} {t("folds", "折")} · {t("Balanced accuracy", "平衡準確率")} {typeof diagnosticHeadStatus.oof_balanced_accuracy === "number" ? `${(diagnosticHeadStatus.oof_balanced_accuracy * 100).toFixed(1)}%` : "—"} · macro-F1 {typeof diagnosticHeadStatus.oof_macro_f1 === "number" ? `${(diagnosticHeadStatus.oof_macro_f1 * 100).toFixed(1)}%` : "—"}</p>
          {diagnosticHeadStatus.sample_oof && <p>{t("This image held out", "此影像留出時")} · {t("Actual", "標註")} {diagnosticHeadStatus.sample_oof.actual} · {t("Predicted", "預測")} {diagnosticHeadStatus.sample_oof.predicted} · {(diagnosticHeadStatus.sample_oof.confidence * 100).toFixed(1)}%</p>}
          {diagnosticHeadStatus.actual_class && diagnosticHeadStatus.oof_per_class?.[diagnosticHeadStatus.actual_class] && (() => {
            const metrics = diagnosticHeadStatus.oof_per_class[diagnosticHeadStatus.actual_class];
            return <p>{diagnosticHeadStatus.actual_class} · precision {(metrics.precision * 100).toFixed(1)}% · recall {(metrics.recall * 100).toFixed(1)}% · F1 {(metrics.f1 * 100).toFixed(1)}% · {t("samples", "筆數")} {metrics.support}</p>;
          })()}
        </> : <p>{t("Cross-validation unavailable", "無法進行交叉驗證")} · {diagnosticHeadStatus.oof_reason || t("insufficient samples", "資料不足")}</p>}
        {diagnosticHeadStatus.oof_limitations && <p className="field-note">{diagnosticHeadStatus.oof_limitations}</p>}
      </section>}
      {diagnosticHeadError && <div className="alert alert-error" role="alert">{diagnosticHeadError}</div>}
      <button
        type="button"
        className="secondary-action diagnostic-head-build"
        data-testid="diagnostic-head-build"
        disabled={!canPrepareDiagnosticHead || diagnosticHeadLoading || diagnosticExplanationLoading}
        onClick={buildDiagnosticHead}
      >
        {diagnosticHeadLoading
          ? t(`Preparing ${diagnosticResolution}×${diagnosticResolution} head…`, `正在準備 ${diagnosticResolution}×${diagnosticResolution} 分類頭…`)
          : diagnosticHeadStatus?.status === "ready"
            ? t(`Head ready for ${diagnosticResolution}×${diagnosticResolution}`, `${diagnosticResolution}×${diagnosticResolution} 分類頭已就緒`)
            : t(`Build ${diagnosticResolution}×${diagnosticResolution} classifier head`, `準備 ${diagnosticResolution}×${diagnosticResolution} 分類頭`)}
      </button>
      <p className="field-note">{t("Grad-CAM requires a head trained for this Visualize run, model, analysis scope, pooling, and exact resolution. DINO Attention can run without a head.", "Grad-CAM 需要針對這次資料探索、模型、分析單位、特徵擷取方式及指定解析度準備分類頭。DINO Attention 可直接執行。")}</p>
    </section>
    <section className="diagnostic-explanation-panel" aria-labelledby="diagnostic-explanation-title">
      <h2 id="diagnostic-explanation-title">{t("Run classification evidence", "執行分類歸因")}</h2>
      <p className="field-note">{t("Patch evidence shows coarse model behavior and cannot locate a defect precisely.", "區塊歸因圖只能輔助觀察模型行為，無法精確定位瑕疵。")}</p>
      {!diagnosticsSupported && <p className="alert alert-info">{t(`Install and select a local DINOv2 model to use explainability. The selected model is ${diagnosticReference.model_id}.`, `歸因分析需要已安裝的 DINOv2 模型。目前選取的是 ${diagnosticReference.model_id}。`)}</p>}
      <div className="diagnostic-explanation-controls">
        <label>
          {t("Evidence method", "歸因方法")}
          <select
            data-testid="diagnostic-method"
            value={diagnosticMethod}
            disabled={diagnosticExplanationLoading}
            onChange={(event) => {
              setDiagnosticMethod(event.target.value as "attention" | "gradcam");
              setDiagnosticExplanation(null);
              setDiagnosticExplanationError("");
            }}
          >
            <option value="attention">DINO Attention</option>
            <option value="gradcam">{t("Classifier Grad-CAM", "分類 Grad-CAM")}</option>
          </select>
        </label>
        {diagnosticMethod === "attention" ? <>
          {diagnosticReference.unit === "object" && <label>
            {t("Analysis scope", "分析單位")}
            <select data-testid="diagnostic-scope" value={diagnosticScope} disabled={diagnosticExplanationLoading} onChange={(event) => {
              setDiagnosticScope(event.target.value as DiagnosticScope);
              setDiagnosticExplanation(null);
              setDiagnosticExplanationError("");
            }}>
              <option value="object_crop">{t("Object crop", "物件裁切圖")}</option>
              <option value="whole_image">{t("Whole image (context)", "整張影像（脈絡）")}</option>
            </select>
          </label>}
          <label>
            {t("Attention recipe", "Attention 設定")}
            <select
              data-testid="diagnostic-attention-method"
              value={diagnosticAttentionMethod}
              disabled={diagnosticExplanationLoading}
              onChange={(event) => {
                setDiagnosticAttentionMethod(event.target.value as DiagnosticExplanationInput["attention_method"]);
                setDiagnosticExplanation(null);
              }}
            >
              <option value="last_layer_head_mean">{t("Last layer, mean of heads", "最後一層各頭平均")}</option>
              <option value="single_head">{t("Single attention head", "指定單一注意力頭")}</option>
              <option value="rollout">{t("Attention rollout (experimental)", "Attention rollout（實驗）")}</option>
            </select>
          </label>
          {diagnosticAttentionMethod === "single_head" && <label>
            {t("Attention head index", "注意力頭索引")}
            <input
              data-testid="diagnostic-attention-head-index"
              type="number"
              min={0}
              max={diagnosticHeadLimit - 1}
              disabled={diagnosticExplanationLoading}
              value={diagnosticHeadIndex}
              onChange={(event) => { setDiagnosticHeadIndex(Math.max(0, Math.min(diagnosticHeadLimit - 1, Math.floor(Number(event.target.value) || 0)))); setDiagnosticExplanation(null); }}
            />
          </label>}
        </> :
          <label>
            {t("Target class", "目標類別")}
            <select
              data-testid="diagnostic-target-class"
              value={diagnosticTargetClass}
              disabled={diagnosticExplanationLoading}
              onChange={(event) => {
                setDiagnosticTargetClass(event.target.value);
                setDiagnosticExplanation(null);
              }}
            >
              <option value="">{t("Actual top-1 (automatic)", "實際最高分的類別（自動）")}</option>
              {(diagnosticHeadStatus?.classes || []).map((name) => <option key={name} value={name}>{name}</option>)}
            </select>
          </label>
        }
      </div>
      {diagnosticMethod === "gradcam" && diagnosticSourceCurrent && diagnosticHeadReady && <details className="diagnostic-warnings" data-testid="diagnostic-advanced-options">
        <summary>{t("Advanced options (research)", "進階選項（研究用途）")}</summary>
        <div className="diagnostic-explanation-controls">
          <label>
            {t("Attribution algorithm", "歸因演算法")}
            <select
              data-testid="diagnostic-attribution-method"
              value={diagnosticAttributionMethod}
              disabled={diagnosticExplanationLoading}
              onChange={(event) => {
                setDiagnosticAttributionMethod(event.target.value as DiagnosticAttributionMethod);
                setDiagnosticExplanationError("");
              }}
            >
              <option value="global_channel">{t("Canonical signed Grad-CAM (default)", "標準帶方向 Grad-CAM（預設）")}</option>
              <option value="token_gradient_product">{t("Token-wise gradient × activation (experimental)", "逐 token 梯度 × 活化（實驗）")}</option>
            </select>
          </label>
          <label>
            {t("Evidence view", "熱圖顯示")}
            <select
              data-testid="diagnostic-display-mode"
              value={diagnosticDisplayMode}
              onChange={(event) => setDiagnosticDisplayMode(event.target.value as "signed" | "positive")}
            >
              <option value="signed">{t("Signed: supports target / reference", "帶方向：支持目標／對照類別")}</option>
              <option value="positive">{t("Positive target evidence only", "只看支持目標類別的證據")}</option>
            </select>
          </label>
        </div>
      </details>}
      {diagnosticMethod === "attention" && diagnosticReference.unit === "object" && diagnosticScope === "whole_image" && <p className="alert alert-info" data-testid="diagnostic-context-only">{t("This attention map is for whole-image context. The selected object embedding uses its crop.", "整張影像的注意力圖用來查看周圍脈絡。所選物件的特徵仍來自裁切圖。")}</p>}
      {diagnosticExplanationError && <div className="alert alert-error" data-testid="diagnostic-explanation-error" role="alert">{diagnosticExplanationError}</div>}
      <button
        type="button"
        className="secondary-action diagnostic-explain-run"
        data-testid="diagnostic-explain-run"
        disabled={diagnosticExplanationLoading || diagnosticHeadLoading || !canExplainDiagnostic}
        onClick={runDiagnosticExplanation}
      >
        {diagnosticExplanationLoading
          ? diagnosticHeadLoading
            ? t("Preparing the head and running explanation…", "正在準備分類頭並分析此圖…")
            : t("Running explanation…", "正在計算歸因…")
          : diagnosticNeedsHead
            ? t(`Build ${diagnosticResolution}×${diagnosticResolution} head and run explanation`, `建立 ${diagnosticResolution}×${diagnosticResolution} 模型並分析此圖`)
            : t("Run explanation", "分析此圖")}
      </button>
      {diagnosticExplanation && diagnosticReference.status === "current" && currentRunId === diagnosticReference.run_id && <div className="diagnostic-explanation-result" data-testid="diagnostic-explanation-result">
        <div className="diagnostic-explanation-summary">
          {diagnosticExplanation.predicted_class !== null && diagnosticExplanation.predicted_probability !== null && <div>
            <span className="eyebrow">{t("CLASSIFICATION", "分類結果")}</span>
            <strong data-testid="diagnostic-predicted-class">{diagnosticExplanation.predicted_class}</strong>
            <small>{(diagnosticExplanation.predicted_probability * 100).toFixed(1)}% top-1 confidence · {diagnosticExplanation.resolution}×{diagnosticExplanation.resolution} · {diagnosticExplanation.scope}</small>
          </div>}
          {diagnosticExplanation.method === "gradcam" && <div>
            <span className="eyebrow">{t("TARGET / REFERENCE", "目標／對照")}</span>
            <strong data-testid="diagnostic-target-result">{diagnosticExplanation.target_class} / {diagnosticExplanation.reference_class}</strong>
            <small data-testid="diagnostic-attribution-result">{diagnosticExplanation.attribution_method === "token_gradient_product"
              ? t("Token-wise gradient × activation (experimental)", "逐 token 梯度 × 活化（實驗）")
              : t("Canonical signed Grad-CAM", "標準帶方向 Grad-CAM")}</small>
            <small>{diagnosticExplanation.is_predicted_target
              ? t("Target matches actual top-1", "目標是模型實際最高分的類別")
              : t("Counterfactual target hypothesis", "假設目標類別")} · {t("margin", "分數差")} {diagnosticExplanation.target_score?.toFixed(4)}</small>
          </div>}
        </div>
        <div className="diagnostic-export-actions">
          <a
            className="secondary-action"
            data-testid="diagnostic-download-png"
            href={`data:image/png;base64,${diagnosticExplanation.overlay_png_base64}`}
            download="diagnostic-overlay.png"
            onClick={(event) => {
              if (diagnosticOpacity === defaultDiagnosticOpacity && !diagnosticShowGrid) return;
              event.preventDefault();
              void exportDiagnosticOverlay(diagnosticExplanation, diagnosticOpacity, diagnosticShowGrid)
                .catch(() => setDiagnosticExplanationError(t("Could not download the displayed overlay.", "無法下載目前的疊圖。")));
            }}
          >{t("Download overlay PNG", "下載疊圖 PNG")}</a>
          <button
            type="button"
            className="secondary-action"
            data-testid="diagnostic-download-json"
            onClick={downloadDiagnosticJson}
          >{t("Download evidence JSON", "下載證據 JSON")}</button>
        </div>
        <div className="diagnostic-overlay-controls">
          <label>{t("Overlay opacity", "疊圖透明度")} <output>{Math.round(diagnosticOpacity * 100)}%</output>
            <input type="range" min={0} max={1} step={0.05} value={diagnosticOpacity}
              aria-label={t("Overlay opacity", "疊圖透明度")} onChange={(event) => setDiagnosticOpacity(Number(event.target.value))} />
          </label>
          <label><input type="checkbox" checked={diagnosticShowGrid} onChange={(event) => setDiagnosticShowGrid(event.target.checked)} />
            {t("Show patch grid", "顯示區塊格線")}
          </label>
        </div>
        <div className="diagnostic-evidence-layout">
          <figure className="diagnostic-source-preview">
            <img
              src={`/api/v1/runs/${encodeURIComponent(diagnosticExplanation.run_id)}/images/${diagnosticExplanation.record_index}`}
              alt={diagnosticReference.filename}
            />
            <figcaption>{t("Selected source image", "所選來源影像")}</figcaption>
          </figure>
          <DiagnosticImagePreview result={diagnosticExplanation} opacity={diagnosticOpacity} showGrid={diagnosticShowGrid}
            alt={t(`Preprocessed ${diagnosticExplanation.scope} model input`, "預處理後的模型輸入")}
            caption={t("Exact preprocessed model input", "實際送入模型的影像")} />
          <DiagnosticImagePreview result={diagnosticExplanation} opacity={diagnosticOpacity} showGrid={diagnosticShowGrid} overlay
            alt={t(`${diagnosticExplanation.method} evidence overlay`, `${diagnosticExplanation.method} 歸因疊圖`)}
            caption={diagnosticExplanation.method === "gradcam" && diagnosticExplanation.score_mode === "signed"
              ? t("Signed evidence: blue lowers target–reference margin, white is neutral, red raises it; not a segmentation mask", "藍色降低目標相對對照類別的分數差，白色表示中性，紅色提高分數差。這張圖無法劃定瑕疵邊界。")
              : t("Patch evidence overlay · not a segmentation mask", "區塊歸因疊圖，無法劃定瑕疵邊界。")} />
        </div>
        <div className="diagnostic-grid-panel">
          <div className="diagnostic-grid-heading">
            <strong>{diagnosticExplanation.method === "gradcam" ? t("Grad-CAM patch evidence", "Grad-CAM 區塊歸因") : t("DINO Attention patch map", "DINO Attention 區塊圖")}</strong>
            <span>{diagnosticExplanation.grid[0]}×{diagnosticExplanation.grid[1]} {t("patches", "區塊")} · {diagnosticExplanation.score_mode === "signed" ? t("signed", "正負值") : t("positive", "正值")}</span>
          </div>
          <DiagnosticEvidenceGrid result={diagnosticExplanation} />
          <p className="field-note">{t(diagnosticExplanation.warning, "區塊歸因用來查看模型關注的位置，無法劃定瑕疵的精確邊界。")}</p>
        </div>
        {diagnosticExplanation.class_probabilities.length > 0 && <ul className="diagnostic-class-probabilities" aria-label={t("Class probabilities", "各類別機率")}>
          {diagnosticExplanation.class_probabilities.map((item) => <li key={item.class_name}>
            <span>{item.class_name}</span><strong>{(item.probability * 100).toFixed(1)}%</strong>
          </li>)}
        </ul>}
        {diagnosticExplanation.method === "gradcam" && <DiagnosticGradcamChecks result={diagnosticExplanation} />}
        <details className="diagnostic-warnings">
          <summary>{t("Interpretation notes", "判讀說明")}</summary>
          <ul>{diagnosticExplanation.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
        </details>
        <details className="diagnostic-warnings diagnostic-metadata">
          <summary>{t("Evidence metadata", "歸因中繼資料")}</summary>
          <pre>{JSON.stringify({
            model_id: diagnosticExplanation.model_id, source_sha256: diagnosticExplanation.source_sha256,
            scope: diagnosticExplanation.scope, embedding_scope: diagnosticExplanation.embedding_scope,
            attribution_method: diagnosticExplanation.attribution_method, score_mode: diagnosticExplanation.score_mode,
            input_size: diagnosticExplanation.input_size, grid: diagnosticExplanation.grid, patch_size: diagnosticExplanation.patch_size,
            timing_s: diagnosticExplanation.timing_s, cls_mass: diagnosticExplanation.cls_mass,
            ...diagnosticExplanation.preprocessing,
          }, null, 2)}</pre>
        </details>
      </div>}
      <details className="diagnostic-warnings">
        <summary>{t("Anomaly heatmap", "瑕疵熱圖")}</summary>
        <p>{t("The anomaly heatmap compares an image with a patch Normal Bank. Open Anomaly detection to prepare a bank and review the heatmap.", "瑕疵熱圖會把影像區塊與正常樣本庫比較。請前往瑕疵偵測建立正常樣本庫並查看熱圖。")}</p>
        <button type="button" className="secondary-action" onClick={() => navigateTo("anomaly")}>{t("Open Anomaly detection", "前往瑕疵偵測")}</button>
      </details>
    </section>
    <div className="diagnostics-actions">
      <button type="button" className="secondary-action" data-testid="diagnostic-recheck" onClick={recheckDiagnosticsReference}>{t("Check source again", "重新確認來源")}</button>
      {activeTool === "diagnostics" && <button type="button" className="secondary-action" onClick={() => navigateTo("visualize")}>{t("Return to Visualize", "回到資料探索")}</button>}
    </div>
  </> : null;

  return (
    <div className="app-shell">
      <a className="workspace-skip" href="#lv-workspace-content">{t("Skip to workspace", "跳到工作區")}</a>
      <WorkspaceNavigation active={activeTool} curationCount={curationCount} workerStatus={workerStatus} releaseCommit={releaseCommit}
        onNavigate={navigateTo} onRetry={retryWorker} onOpenFeedback={() => navigateTo("feedback")} />
      <div id="lv-workspace-content" className="workspace-content" tabIndex={-1}>

      {mountedWorkspaces.has("coverage") && (
        <div className="coverage-layer" hidden={activeTool !== "coverage"}>
          <Suspense fallback={<WorkspaceLoading title={t("Coverage", "完整度熱力圖")} />}>
            <LazyCoverageWorkspace
              objectFilters={{ minShortPx: objectMinShortPx, confidenceMin: objectConfidenceMin, confidenceMax: objectConfidenceMax, setMinShortPx: setObjectMinShortPx, setConfidenceMin: setObjectConfidenceMin, setConfidenceMax: setObjectConfidenceMax }}
              active={activeTool === "coverage"}
              models={models}
              connected={connected}
              loadingModels={loadingModels}
              onCurationCountChange={setCurationCount}
            />
          </Suspense>
        </div>
      )}

      {mountedWorkspaces.has("compare") && (
        <div className="comparison-workspace-layer" hidden={activeTool !== "compare"}>
          <Suspense fallback={<WorkspaceLoading title={t("Compare", "資料分布比較")} />}>
            <LazyCompareDistributions
              objectFilters={{ minShortPx: objectMinShortPx, confidenceMin: objectConfidenceMin, confidenceMax: objectConfidenceMax, setMinShortPx: setObjectMinShortPx, setConfidenceMin: setObjectConfidenceMin, setConfidenceMax: setObjectConfidenceMax }}
              active={activeTool === "compare"}
              models={models}
              loadingModels={loadingModels}
              connected={connected}
              onCurationCountChange={setCurationCount}
              onOpenCuration={() => navigateTo("curation")}
              onOpenGroupDiff={() => navigateTo("groupdiff")}
            />
          </Suspense>
        </div>
      )}

      {mountedWorkspaces.has("groupdiff") && (
        <div className="comparison-workspace-layer" hidden={activeTool !== "groupdiff"}>
          <Suspense fallback={<WorkspaceLoading title={t("Image differences", "差異探索")} />}>
            <LazyGroupDiffWorkspace models={models} loadingModels={loadingModels} connected={connected} />
          </Suspense>
        </div>
      )}

      {mountedWorkspaces.has("fewshot") && (
        <div hidden={activeTool !== "fewshot"}>
          <Suspense fallback={<WorkspaceLoading title={t("Search by example", "以樣搜樣")} />}>
            <LazyFewshotSampleBankWorkspace models={models} connected={connected} active={activeTool === "fewshot"} />
          </Suspense>
        </div>
      )}

      {mountedWorkspaces.has("anomaly") && (
        <div hidden={activeTool !== "anomaly"}>
          <Suspense fallback={<WorkspaceLoading title={t("Anomaly detection", "瑕疵偵測")} />}>
            <LazyAnomalyBankWorkspace active={activeTool === "anomaly"} models={models} connected={connected} curationCount={curationCount} onCurationCountChange={setCurationCount}
              onOpenPatchPredictions={(folder, scoredFolders: string[] = []) => {
                const matchesScoredFolders = (checkedFolders: string[]) => checkedFolders.length === scoredFolders.length
                  && scoredFolders.every((source) => checkedFolders.includes(source));
                const staleRun = scoredFolders.length > 0 && analysisMode === "detector"
                  && run && !matchesScoredFolders(lastRunSetup?.folders ?? []);
                const pending = pendingVisualization.current;
                const staleSubmission = scoredFolders.length > 0 && pending
                  && (pending.mode !== "detector" || !matchesScoredFolders(pending.folders));
                if (staleSubmission) pending.showResult = false;
                if (staleRun) {
                  clearDisplayedRun();
                  setModeUndo(null);
                }
                changeAnalysisMode("detector");
                if (pending && (staleRun || analysisMode !== "detector")) setJob(job);
                if (staleRun || staleSubmission) {
                  setError("");
                  setNotice(t("Run analysis with the scored images to review these predictions.", "請分析剛才評分的影像，再比對這批預標。"));
                }
                setPredictionFolder(folder);
                if (scoredFolders.length) {
                  setFolders(scoredFolders);
                  setRememberedFolderNames([]);
                  setFolderDraft("");
                }
                navigateTo("visualize");
                setSetupOpen(true);
                window.requestAnimationFrame(() => document.getElementById("prediction-folder")?.focus());
              }} />
          </Suspense>
        </div>
      )}

      {(mountedWorkspaces.has("curation") || mountedWorkspaces.has("feedback")) && (
        <div className="curation-layer" hidden={activeTool !== "curation" && activeTool !== "feedback"}>
          <Suspense fallback={<WorkspaceLoading title={activeTool === "feedback" ? t("Labeling feedback", "標註回饋") : t("Curation", "策展與匯出")} />}>
            <LazyCurationWorkspace key={workerInstanceId ?? "worker-connecting"} view={activeTool === "feedback" ? "feedback" : "curation"}
              onCountChange={setCurationCount} currentRunId={currentRunId} onRunUpdated={setRun}
              feedbackRequest={feedbackRequest} onOpenVisualize={() => navigateTo("visualize")} />
          </Suspense>
        </div>
      )}

      {activeTool === "diagnostics" && detectorCaseLink ? (
        <Suspense fallback={<WorkspaceLoading title={t("External YOLO model diagnostics", "外部 YOLO 模型診斷")} />}>
          <LazyDetectorDiagnosticsWorkspace key={`${detectorCaseLink.caseId}:${detectorCaseLink.regionId ?? ""}`}
            caseId={detectorCaseLink.caseId} regionId={detectorCaseLink.regionId} onReturn={returnToDetectorCase} />
        </Suspense>
      ) : activeTool === "diagnostics" ? (
        <main className="diagnostics-workspace" aria-labelledby="diagnostics-title">
          <section className="diagnostics-card">
            <div className="eyebrow">{t("MODEL DIAGNOSTICS", "模型診斷")}</div>
            <h1 id="diagnostics-title">{t("Diagnostics reference", "診斷來源")}</h1>
            {diagnosticContent || <p>{t("Select a Visualize record to create a diagnostics reference.", "請在資料探索選一筆資料，建立診斷來源。")}</p>}
          </section>
        </main>
      ) : activeTool === "false_positive" ? (
        <Suspense fallback={<WorkspaceLoading title={t("False positive cases", "誤逮案件")} />}>
          <LazyFalsePositiveCaseWorkspace initialLink={initialCaseLink} onSelectionChange={replaceCaseLocation} onOpenDetectorDiagnostics={openDetectorCase} />
        </Suspense>
      ) : activeTool === "label_quality" && run && currentRunId ? (
        <Suspense fallback={<WorkspaceLoading title={t("Label quality", "標錯偵測／類別混淆")} />}>
          <LazyLabelQualityWorkspace models={run.models}
            predictionFolder={run.mode === "detector" && predictionFolderReady ? predictionFolder.trim() : undefined}
            key={`${currentRunId}-${activeModelId}`}
            runId={currentRunId}
            modelId={activeModelId}
            unit={run.unit}
            mode={run.mode}
            records={run.records}
            onDirtyChange={updateCleanlabState}
            onReturn={() => navigateTo("visualize")}
            onOpenRecord={(index) => {
              navigateTo("visualize");
              setSelectedIndex(index);
              setSelectedIndices((current) => current.includes(index) ? current : [...current, index]);
            }}
            onReplaceSelection={replaceSelection}
          />
        </Suspense>
      ) : activeTool === "class_similarity" && run && currentRunId ? (
        <Suspense fallback={<WorkspaceLoading title={t("Class similarity", "類別相似度")} />}>
          <LazyClassSimilarityWorkspace
            key={`${currentRunId}-${activeModelId}`}
            runId={currentRunId}
            modelId={activeModelId}
            unit={run.unit}
            records={run.records}
            onReturn={() => navigateTo("visualize")}
            onOpenRecord={(index) => {
              navigateTo("visualize");
              setSelectedIndex(index);
              setSelectedIndices((current) => current.includes(index) ? current : [...current, index]);
            }}
            onAddSelection={addSelection}
          />
        </Suspense>
      ) : activeTool === "evaluation" ? (
        <Suspense fallback={<WorkspaceLoading title={t("Evaluate predictions", "預測評估")} />}><LazyEvaluationWorkspace /></Suspense>
      ) : activeTool === "curation" || activeTool === "feedback" ? (
        null
      ) : retainedWorkspaces.has(activeTool) ? null : <div className={`workspace visualize-workspace${setupOpen ? " visualize-setup-open" : ""}`}>
        <div className="visualize-setup-toolbar">
          <button type="button" className="workspace-secondary" aria-controls="visualize-setup" aria-expanded={setupOpen}
            onClick={() => setSetupOpen((open) => !open)}>{setupOpen ? t("Hide run setup", "收起分析設定") : t("Show run setup", "展開分析設定")}</button>
        </div>
        <aside className="control-panel" id="visualize-setup" aria-labelledby="run-setup-title" hidden={!setupOpen}>
          <h2 className="visualize-setup-title" id="run-setup-title">{t("Run setup", "分析設定")}</h2>
          <p className="intro">{t("Choose what to analyze and how to map it.", "設定資料來源、分析層級、模型與投影。")}</p>

          <section className="control-section">
            <div className="section-heading"><span className="step-number" aria-hidden="true">1</span><h3>{t("Data", "資料")}</h3></div>
            <fieldset className="visualize-radio-group" disabled={busy || objectPolicyTuning || modeSwitching}>
              <legend>{t("Mode", "模式")}</legend>
              <div className="visualize-radio-options">
                <label>
                  <input type="radio" name="analysis-mode" value="detector" data-testid="analysis-mode-detector"
                    checked={analysisMode === "detector"} onChange={() => changeAnalysisMode("detector")} />
                  <span><strong>Object Detector</strong><small>{t("YOLO format (images/ + labels/)", "YOLO 格式（images/ + labels/）")}</small></span>
                </label>
                <label>
                  <input type="radio" name="analysis-mode" value="classifier" data-testid="analysis-mode-classifier"
                    checked={analysisMode === "classifier"} onChange={() => changeAnalysisMode("classifier")} />
                  <span><strong>Image Classifier</strong><small>{t("Class subfolders; flat folders count as one class", "依類別分子資料夾；平鋪資料夾也可視為單一類別")}</small></span>
                </label>
              </div>
            </fieldset>
            {analysisMode === "detector" && (
              <>
                <fieldset className="visualize-radio-group visualize-unit-group" disabled={busy || objectPolicyTuning}>
                  <legend>{t("Analysis unit", "分析單位")}</legend>
                  <div className="visualize-radio-options">
                    <label>
                      <input type="radio" name="detector-unit" value="object" data-testid="detector-unit-object"
                        checked={analysisUnit === "object"} onChange={() => {
                          setAnalysisUnit("object");
                          setUmapReferenceEnabled(false);
                          setUmapRebuildRequested(false);
                          clearDisplayedRun();
                        }} />
                      <span>{t("Object level (YOLO)", "物件級（YOLO）")}</span>
                    </label>
                    <label>
                      <input type="radio" name="detector-unit" value="image" data-testid="detector-unit-image"
                        checked={analysisUnit === "image"} onChange={() => {
                          setAnalysisUnit("image");
                          clearDisplayedRun();
                        }} />
                      <span>{t("Whole image", "整張影像")}</span>
                    </label>
                  </div>
                </fieldset>
              </>
            )}
          </section>

          <section className="control-section">
            <div className="section-heading"><h3>{t("Image folders", "影像資料夾")}</h3></div>
            {canPickFolder && <button className="host-picker" type="button" onClick={chooseFolder} disabled={busy || objectPolicyTuning}>
              <span className="folder-icon" aria-hidden="true">▱</span>
              {t("Choose folder from device", "從裝置選擇資料夾")}
            </button>}
            <label className="field-label" htmlFor="folder-path">{t("Image folder", "影像資料夾")}</label>
            <div className="folder-input-row">
              <input
                id="folder-path"
                ref={folderPathInput}
                value={folderDraft}
                onChange={(event) => setFolderDraft(event.target.value)}
                onKeyDown={(event) => event.key === "Enter" && addFolder()}
                placeholder={t("Paste a local folder path", "貼上本機資料夾路徑")}
                aria-describedby="source-folder-note"
                autoComplete="off"
                disabled={busy || objectPolicyTuning}
              />
              <button type="button" className="add-folder" onClick={() => addFolder()} aria-label={t("Add folder", "加入資料夾")} disabled={busy || objectPolicyTuning}>+</button>
            </div>
            {folders.length > 0 && (
              <ul className="folder-list" aria-label={t("Selected folders", "已加入的資料夾")}>
                {folders.map((folder) => (
                  <li key={folder} title={api.folderTitle(folder)}>
                    <span className="folder-chip-dot" />
                    <span className="folder-chip-name">{api.folderName(folder)}</span>
                    <button type="button" aria-label={t(`Remove ${api.folderTitle(folder)}`, `移除 ${api.folderTitle(folder)}`)} onClick={() => setFolders((current) => current.filter((item) => item !== folder))} disabled={busy || objectPolicyTuning}>×</button>
                  </li>
                ))}
              </ul>
            )}
            {rememberedFolderNames.length > 0 && <div className="field-note" role="status" data-testid="visualize-reauthorize-folders">
              <strong>{t("Choose these folders again to restore access", "請重新選擇這些資料夾以恢復存取")}</strong>
              <ul className="folder-list">{rememberedFolderNames.map((name, index) => <li key={index}>
                <span className="folder-chip-name">{name}</span>
                <button type="button" className="folder-reauthorize" disabled={busy || objectPolicyTuning}
                  aria-label={t(`Choose ${name} again to restore access`, `重新選擇 ${name} 以恢復存取`)}
                  onClick={() => void reauthorizeRememberedFolder(name)}>{t("Choose again", "重新選擇")}</button>
                <button type="button" aria-label={t(`Forget ${name}`, `不再記住 ${name}`)}
                  onClick={() => setRememberedFolderNames((current) => current.filter((_, position) => position !== index))}>×</button>
              </li>)}</ul>
            </div>}
            <div className="field-note" id="source-folder-note">{t("Add multiple folders to map them together. Source images stay on this device.", "可加入多個資料夾一起分析，來源影像留在本機。")}</div>
            {analysisMode === "detector" && <div className="field-note">{t("Select the dataset root. LV can find YOLO splits, match images to same-name TXT files, and read COCO, VOC, LabelMe, or NDJSON annotations.", "請選擇資料集根目錄。LV 可辨識 YOLO 的訓練、驗證與測試子資料夾，配對影像與同名 TXT，也支援 COCO、VOC、LabelMe 或 NDJSON 標註。")}</div>}
            {analysisMode === "detector" && <>
                <details className="visualize-advanced-settings" data-testid="visualize-class-source">
                  <summary>{t("Class source", "類別來源")} <small>{t("Auto-detect classes.txt", "預設自動偵測 classes.txt")}</small></summary>
                  <label className="field-label field-label-spaced" htmlFor="detector-classes-file">{t("Choose classes.txt (optional)", "選擇 classes.txt（選填）")}</label>
                  <input id="detector-classes-file" type="file" accept=".txt,text/plain" disabled={busy || objectPolicyTuning}
                    onChange={(event) => {
                      const file = event.currentTarget.files?.[0];
                      event.currentTarget.value = "";
                      if (file) void chooseClassesFile(file);
                    }} />
                  {classFile && <button type="button" className="workspace-secondary" onClick={() => setClassFile(null)}
                    disabled={busy || objectPolicyTuning}>{t("Clear " + classFile.name, "清除 " + classFile.name)}</button>}
                  <label className="field-label field-label-spaced" htmlFor="detector-class-names">{t("Class names fallback", "類別名稱備用設定")}</label>
                  <input
                    id="detector-class-names"
                    data-testid="detector-class-names"
                    aria-label={t("Detector class names fallback", "物件偵測類別名稱")}
                    value={classNamesDraft}
                    onChange={(event) => setClassNamesDraft(event.target.value)}
                    placeholder={t("Comma-separated class names", "類別名稱以逗號分隔")}
                    disabled={busy || objectPolicyTuning}
                  />
                  <div className="field-note">{t("LV uses the selected file first, then looks for classes.txt or data.yaml near the first source folder. Enter fallback names if no class file is available.", "優先使用選取的類別檔，再到第一個來源資料夾附近尋找 classes.txt 或 data.yaml。找不到類別檔時會使用手動輸入的名稱。")}</div>
                </details>
                {analysisUnit === "object" && hasFolders && (
                  <details className="visualize-advanced-settings" data-testid="visualize-object-policy">
                    <summary>{t("Object crop settings", "物件裁切設定")} <small>{objectPolicyLabel(objectPolicy)}</small></summary>
                    <div className="object-policy-fields">
                      <label className="field-label" htmlFor="object-pad">{t("Crop padding", "裁切留白")}</label>
                      <input
                        id="object-pad"
                        aria-label={t("Object crop padding", "物件裁切留白")}
                        type="number"
                        min="0"
                        max="0.5"
                        step="0.01"
                        value={objectPolicy.pad}
                        onChange={(event) => setObjectPolicy((current) => ({ ...current, pad: Number(event.target.value) }))}
                        disabled={busy || objectPolicyTuning}
                      />
                      <label className="field-label" htmlFor="object-resolution">{t("Crop resolution", "裁切解析度")}</label>
                      <select
                        id="object-resolution"
                        aria-label={t("Object crop resolution", "物件裁切解析度")}
                        value={objectPolicy.target_res}
                        onChange={(event) => setObjectPolicy((current) => ({ ...current, target_res: Number(event.target.value) as ComparisonObjectPolicy["target_res"] }))}
                        disabled={busy || objectPolicyTuning}
                      >
                        {[168, 196, 224, 280, 336, 392, 448].map((resolution) => <option key={resolution} value={resolution}>{resolution}px</option>)}
                      </select>
                      <label className="field-label" htmlFor="object-head">{t("Embedding head", "特徵擷取方式")}</label>
                      <select
                        id="object-head"
                        aria-label={t("Object embedding head", "物件特徵擷取方式")}
                        value={objectPolicy.head}
                        onChange={(event) => setObjectPolicy((current) => ({ ...current, head: event.target.value as ComparisonObjectPolicy["head"] }))}
                        disabled={busy || objectPolicyTuning}
                      >
                        <option value="cls">CLS token</option>
                        <option value="meanpool">{t("Mean pool", "平均池化")}</option>
                      </select>
                      <div className="field-note">{t("Each YOLO box uses this crop policy. Autotune scores six candidates by macro kNN class purity using the first selected feature model.", "對所有 YOLO 框套用相同設定。自動調校使用第一個選取的模型，以各類別平均的 kNN 純度比較六種設定。")}</div>
                      {objectPolicyProfileMatching && (
                        <div className="field-note" data-testid="object-policy-profile-check" role="status">
                          {t("Checking for a saved profile that matches this dataset…", "正在查找與此資料集相近的設定…")}
                        </div>
                      )}
                      {visibleObjectPolicyProfileMatch && (
                        <>
                          <div className="field-note" data-testid="object-policy-fingerprint">
                            {cropDatasetSummary(visibleObjectPolicyProfileMatch.fingerprint)}
                          </div>
                          {visibleObjectPolicyProfileMatch.similar_profile && (
                            <div className="alert alert-info" data-testid="object-policy-profile-suggestion" role="status">
                              {t("Similar saved profile:", "找到相近的設定")} {visibleObjectPolicyProfileMatch.similar_profile.name} ({visibleObjectPolicyProfileMatch.similar_profile.similarity.toFixed(2)}).
                              <button
                                className="secondary-action"
                                type="button"
                                data-testid="object-policy-apply-profile"
                                onClick={() => {
                                  setObjectPolicy(visibleObjectPolicyProfileMatch.similar_profile!.policy);
                                  setNotice(t("Applied the similar saved profile. Run analysis to use it.", "已套用相近的裁切設定，下次分析時會使用。"));
                                }}
                              >
                                {t("Apply saved profile", "套用已儲存的設定")}
                              </button>
                            </div>
                          )}
                        </>
                      )}
                      <button
                        className="secondary-action"
                        type="button"
                        data-testid="object-policy-autotune"
                        disabled={busy || objectPolicyTuning || !connected || !effectiveFolders().length || !selectedModelIds.length}
                        onClick={runObjectPolicyAutotune}
                      >
                        {objectPolicyTuning ? t("Tuning object policy…", "正在量測裁切設定…") : t("Find best object policy", "自動量測裁切設定")}
                      </button>
                      {objectPolicyTuning && (
                        <div className="progress-card" data-testid="object-policy-autotune-progress" role="status">
                          <div className="progress-row">
                            <span>{t(objectPolicyJob?.message || "Preparing object policy search", "正在比較裁切設定…")}</span>
                            <strong>{Math.round(objectPolicyJob?.percent || 0)}%</strong>
                          </div>
                          <div className="progress-track">
                            <div className="progress-fill" style={{ width: Math.max(0, Math.min(100, objectPolicyJob?.percent || 0)) + "%" }} />
                          </div>
                        </div>
                      )}
                      {visibleObjectPolicyResult && objectPolicyTuneResult && (
                        <div className="object-policy-results" data-testid="object-policy-autotune-results">
                          <div className="field-note">
                            {cropDatasetSummary(visibleObjectPolicyResult.fingerprint)}
                          </div>
                          {visibleObjectPolicyResult.similar_profile && !visibleObjectPolicyProfileMatch?.similar_profile && (
                            <div className="alert alert-info" data-testid="object-policy-profile-suggestion" role="status">
                              {t("Similar saved profile:", "找到相近的設定")} {visibleObjectPolicyResult.similar_profile.name} ({visibleObjectPolicyResult.similar_profile.similarity.toFixed(2)}).
                              <button
                                className="secondary-action"
                                type="button"
                                data-testid="object-policy-apply-profile"
                                onClick={() => {
                                  setObjectPolicy(visibleObjectPolicyResult.similar_profile!.policy);
                                  setNotice(t("Applied the similar saved profile. Run analysis to use it.", "已套用相近的裁切設定，下次分析時會使用。"));
                                }}
                              >
                                {t("Apply saved profile", "套用已儲存的設定")}
                              </button>
                            </div>
                          )}
                          <div className="object-policy-table-wrap">
                            <table className="object-policy-table">
                              <thead><tr><th>{t("Policy", "裁切設定")}</th><th>{t("Macro", "各類平均")}</th><th>&lt;32</th><th>32–96</th><th>96–224</th><th>&gt;224</th></tr></thead>
                              <tbody>
                                {visibleObjectPolicyResult.rows.map((row) => {
                                  const pct = (value: number | null) => value === null ? "—" : (value * 100).toFixed(1) + "%";
                                  return <tr key={objectPolicyLabel(row.policy)} data-testid="object-policy-candidate">
                                    <td>{objectPolicyLabel(row.policy)}</td>
                                    <td>{pct(row.macro_purity)}</td>
                                    <td>{pct(row.buckets["<32"]?.purity ?? null)}</td>
                                    <td>{pct(row.buckets["32-96"]?.purity ?? null)}</td>
                                    <td>{pct(row.buckets["96-224"]?.purity ?? null)}</td>
                                    <td>{pct(row.buckets[">224"]?.purity ?? null)}</td>
                                  </tr>;
                                })}
                              </tbody>
                            </table>
                          </div>
                          <div className="field-note">{t("Higher macro kNN purity is better. This weak-label tuning signal is not a model-quality guarantee.", "kNN 各類平均純度越高，代表近鄰較一致，可作為調校線索。")}</div>
                          <button
                            className="secondary-action"
                            type="button"
                            data-testid="object-policy-apply-best"
                            onClick={() => {
                              setObjectPolicy(visibleObjectPolicyResult.best_policy);
                              const selected = objectPolicyLabel(visibleObjectPolicyResult.best_policy);
                              setNotice(t(`Applied recommended policy ${selected}. Run analysis to use it.`, `已套用建議裁切設定 ${selected}，下次分析時會使用。`));
                            }}
                          >
                            {t("Apply recommended", "套用建議設定")} {objectPolicyLabel(visibleObjectPolicyResult.best_policy)}
                          </button>
                          <label className="field-label" htmlFor="object-policy-profile-name">{t("Profile name", "設定名稱")}</label>
                          <input
                            id="object-policy-profile-name"
                            aria-label={t("Object policy profile name", "物件裁切設定名稱")}
                            value={objectPolicyProfileName}
                            maxLength={128}
                            onChange={(event) => setObjectPolicyProfileName(event.target.value)}
                          />
                          <button
                            className="secondary-action"
                            type="button"
                            data-testid="object-policy-save-profile"
                            disabled={!objectPolicyProfileName.trim()}
                            onClick={saveObjectPolicyProfile}
                          >
                            {t("Save recommended policy as profile", "儲存建議設定")}
                          </button>
                        </div>
                      )}
                    </div>
                  </details>
                )}
            </>}
            {analysisMode === "detector" && <>
              <label className="field-label field-label-spaced" htmlFor="prediction-folder">{t("Model predictions folder (optional)", "模型預測資料夾（選填）")}</label>
              <div className="folder-input-row">
                <input id="prediction-folder" value={api.folderTitle(predictionFolder)} onChange={(event) => setPredictionFolder(event.target.value)}
                  readOnly={predictionFolder.startsWith("@nativeapp-folder:")}
                  disabled={busy || objectPolicyTuning} placeholder="runs/detect/predict" autoComplete="off" />
                {canPickFolder && <button type="button" className="add-folder" onClick={() => void choosePredictionFolder()}
                  disabled={busy || objectPolicyTuning} aria-label={t("Choose predictions folder", "選擇模型預測資料夾")}>▱</button>}
                {predictionFolder.startsWith("@nativeapp-folder:") && <button type="button" className="add-folder"
                  aria-label={t("Clear predictions folder", "清除模型預測資料夾")} disabled={busy || objectPolicyTuning} onClick={() => setPredictionFolder("")}>×</button>}
              </div>
              <div className="field-note">{predictionFolder.startsWith("lv-anomaly-predictions:")
                ? t("YOLO predictions from the Anomaly patch heatmaps are ready to use.", "已載入瑕疵偵測 Patch 熱圖產生的 YOLO 預標。")
                : t("Use YOLO prediction text files for error mining and confidence sampling.", "使用 YOLO 預測文字檔，找出模型錯誤與低信心樣本。")}</div>
              {!predictionFolder && rememberedPredictionName && <div className="field-note" role="status" data-testid="visualize-reauthorize-predictions">
                {t(`Choose the previous predictions folder again: ${rememberedPredictionName}`, `請重新選擇先前的模型預測資料夾 ${rememberedPredictionName}。`)}
                <button type="button" className="workspace-secondary" onClick={() => setRememberedPredictionName("")}>
                  {t("Forget folder", "不再記住")}
                </button>
              </div>}
            </>}
          </section>

          <section className="control-section model-section">
            <div className="section-heading"><span className="step-number" aria-hidden="true">2</span><h3 ref={modelSetupTitle} tabIndex={-1}>{t("Model", "模型")}</h3></div>
            <div className="field-label">{t("Feature models", "特徵模型")}</div>
            <MultiSelectDropdown testId="visualize-models" label={t("Feature models", "特徵模型")}
              options={models.map((model) => ({ value: model.model_id, label: model.name, testId: "model-choice-" + model.model_id }))}
              selected={selectedModelIds} disabled={loadingModels || busy || objectPolicyTuning} onToggle={toggleModel} />
            {connected && !loadingModels && models.length === 0 && <div className="model-empty">
                <strong>{t("Install a supported LV model to enable analysis.", "先安裝 LV 支援的特徵模型，即可執行分析。")}</strong>
                <details><summary>{t("Model setup", "模型安裝方式")}</summary><p>{t("From the LV folder, run", "請在 LV 資料夾執行")} <code>python scripts/setup_models.py</code>{t(". Then select Retry below to refresh the model list.", "。接著按下方按鈕重新掃描模型。")}</p>
                  <button type="button" className="workspace-secondary" onClick={retryWorker}>{t("Retry model scan", "重新掃描模型")}</button>
                </details>
              </div>}
            <div className="field-note">{t("Each selected model gets its own embedding cache and result view.", "各模型分開快取特徵，結果可在圖上切換。")}</div>

            <div className="section-heading projection-section-heading"><span className="step-number" aria-hidden="true">3</span><h3>{t("Projection methods", "投影方法")}</h3></div>
            <MultiSelectDropdown testId="visualize-projections" label={t("Projection methods", "投影方法")}
              options={projectionOptions.map((option) => ({ value: option.value, label: projectionLabel(option.value), testId: "projection-" + option.value }))}
              selected={selectedMethods} disabled={busy} onToggle={(value) => toggleMethod(value as ProjectionMethod)} />
            <div className="field-note">{t("You can select several methods. LDA and Supervised UMAP use class labels to arrange points.", "可同時選擇多種方法。LDA 與監督式 UMAP 會依類別標籤排列資料點。")}</div>
            {analysisUnit === "image" && selectedMethods.includes("umap") && (
              <div className="umap-reference-controls" data-testid="umap-reference-controls">
                <label className="choice-option">
                  <input
                    type="checkbox"
                    aria-label={t("Keep UMAP reference frame", "固定 UMAP 參考系")}
                    checked={umapReferenceEnabled}
                    disabled={busy}
                    onChange={(event) => {
                      setUmapReferenceEnabled(event.target.checked);
                      if (!event.target.checked) setUmapRebuildRequested(false);
                    }}
                  />
                  <span>{t("Keep UMAP reference frame", "固定 UMAP 參考系")}</span>
                </label>
                <div className="field-note">{t("Freeze the first UMAP layout in the app cache. Later images are transformed into it, so existing points stay fixed. Rebuild after a major dataset change.", "將首次 UMAP 結果存為參考系。後續影像會投影到相同座標，資料集大幅變動時可重建。")}</div>
                {umapReferenceEnabled && (
                  <button
                    className="secondary-action"
                    type="button"
                    disabled={busy}
                    onClick={() => setUmapRebuildRequested(true)}
                  >
                    {t("Rebuild UMAP reference next run", "下次分析時重建 UMAP 參考系")}
                  </button>
                )}
                {umapRebuildRequested && <p className="umap-rebuild-pending" role="status">{t("The next analysis will refit and replace each selected model's reference frame.", "下次分析會重新計算並替換所選模型的參考系。")}</p>}
              </div>
            )}
          </section>

          <div className="visualize-run-actions">
            {setupOpen && analysisFeedback}
            <div className="section-heading run-section-heading"><span className="step-number" aria-hidden="true">4</span><h3>{t("Run", "執行")}</h3></div>
            {modeUndo && <button type="button" className="workspace-secondary" onClick={modeUndo} disabled={busy || objectPolicyTuning || modeSwitching}>
              {t("Restore previous mode, results, and curation list", "復原上個模式、結果與策展清單")}
            </button>}
            {!busy && runRequirement && <p className="visualize-run-requirement" id="run-requirement">{runRequirement}</p>}
            <button className="run-button" type="button" onClick={runAnalysis}
              aria-describedby={!busy && runRequirement ? "run-requirement" : undefined}
              disabled={busy || objectPolicyTuning || modeSwitching || loadingModels || Boolean(runRequirement)}>
              <span aria-hidden="true">{busy ? "◌" : "▶"}</span>
              {busy ? t("Analysis running", "分析中") : t("Run analysis", "開始分析")}
            </button>
          </div>
        </aside>

        <main className="results-area" aria-labelledby="visualize-heading">
          <div className="results-header">
            <div>
              <h1 id="visualize-heading" ref={visualizeHeading} tabIndex={-1}>{run ? t("Embedding distribution", "影像特徵分布") : t("Visualize embeddings", "資料探索")}</h1>
              <p>{run && currentView ? run.records.length.toLocaleString() + (run.unit === "object" ? t(" objects", " 個物件") : t(" images", " 張影像")) + " · " + activeModelId + " · " + projectionLabel(currentView.method) : t("Explore the structure of a local image collection.", "探索本機影像資料集的特徵分布。")}</p>
            </div>
            {run && <div className={`run-badge${displayingPreviousRun || setupChanged ? " run-badge-previous" : ""}`} aria-live="polite">
              <span className="badge-dot" /> {displayingPreviousRun ? t("Previous result", "上一次分析結果") : setupChanged ? t("Setup changed · rerun to update", "設定已變更，請重新分析") : t("Result ready", "結果已就緒")}
            </div>}
          </div>

          {!run && <section className="visualize-quick-start" aria-labelledby="visualize-quick-start-title">
            <h2 id="visualize-quick-start-title">{t("Quick start", "快速開始")}</h2>
            <div className="visualize-quick-start-steps">
              <article><strong>{t("1 · Choose data", "① 選資料")}</strong>
                <p>{t("Choose an image folder in Run setup, or try the sample below.", "在分析設定加入影像資料夾，或先用下方範例試跑。")}</p>
              </article>
              <article><strong>{t("2 · Run analysis", "② 跑分析")}</strong>
                <p>{t("Select Run analysis to extract features and create a projection.", "按「開始分析」擷取特徵並產生散點圖。")}</p>
              </article>
              <article><strong>{t("3 · Explore", "③ 探索")}</strong>
                <p>{t("Select points to browse matching thumbnails and inspect images.", "在散佈圖選取資料點，再瀏覽對應縮圖與影像。")}</p>
              </article>
            </div>
            <button type="button" className="visualize-quick-start-demo" disabled={busy || loadingModels || !connected || !models.length}
              onClick={() => void runDemoAnalysis()}>
              <span aria-hidden="true">▶</span>{t("Try the coco8 sample", "一鍵體驗（coco8 範例）")}
            </button>
          </section>}

          {!setupOpen && analysisFeedback}

          {run?.umap_reference?.enabled && currentView?.method === "umap" && (
            <div className="umap-reference-result" data-testid="umap-reference-result" role="status">
              {run.umap_reference.by_model[activeModelId]?.refitted
                ? t(`UMAP reference fitted for ${activeModelId}.`, `已為 ${activeModelId} 建立 UMAP 參考座標。`)
                : run.umap_reference.by_model[activeModelId]
                  ? t(`UMAP reference reused for ${activeModelId}; ${run.umap_reference.by_model[activeModelId].new_points} new point(s) transformed.`,
                    `${activeModelId} 沿用 UMAP 參考座標，已投影 ${run.umap_reference.by_model[activeModelId].new_points} 個新資料點。`)
                  : t(`UMAP reference was unavailable for ${activeModelId}. Check the run warning.`, `${activeModelId} 的 UMAP 參考座標暫不可用。請查看分析提示。`)}
            </div>
          )}

          {busy && (
            <div className="progress-card" data-testid="job-status" role="status">
              <div className="progress-row"><span>{t(job?.message || "Preparing analysis",
                job?.state === "cancelling" ? "正在取消分析…" : job?.phase === "discovery" ? "正在掃描影像資料夾…"
                  : job?.phase === "embedding" ? "正在擷取影像特徵…" : "正在準備分析或計算投影…")}</span><strong>{Math.round(job?.percent || 0)}%</strong></div>
              <div className="progress-track" role="progressbar" aria-label={t("Analysis progress", "分析進度")} aria-valuenow={Math.round(job?.percent || 0)}><div className="progress-fill" style={{ width: Math.max(3, job?.percent || 0) + "%" }} /></div>
              <div className="progress-foot">{job?.done || 0} / {job?.total || "—"} {analysisUnit === "object" ? t("model-object embeddings", "筆物件特徵") : t("model-image embeddings", "筆影像特徵")}</div>
            </div>
          )}
          {!busy && !displayingPreviousRun && job?.state === "completed" && job.run_id === currentRunId && <div className="completion-label" data-testid="job-status"><span className="completion-check">✓</span> {t("Completed", "已完成")}</div>}
          {!busy && job?.state === "cancelled" && <div className="completion-label" data-testid="job-status">{t("Cancelled", "已取消")}</div>}

          {run && currentView ? (
            <>
            <div className="result-grid">
              <section className="plot-card">
                <div className="plot-toolbar">
                  <div className="plot-title"><span className="chart-glyph" aria-hidden="true">⊙</span><div><h2>{run.unit === "object" ? t("Object embeddings", "物件特徵圖") : t("Image embeddings", "影像特徵圖")}</h2><small>{t("Select points to update the thumbnails", "選取資料點以更新縮圖")}</small></div></div>
                  <div className="filters">
                    <label><span>{t("Model", "模型")}</span><select aria-label={t("Display model", "顯示模型")} value={activeModelId} onChange={(event) => selectActiveModel(event.target.value)}>{run.models.map((model) => <option key={model}>{model}</option>)}</select></label>
                    <label><span>{t("Method", "投影")}</span><select aria-label={t("Display method", "顯示的投影法")} value={currentView.method} onChange={(event) => setActiveMethod(event.target.value as ProjectionMethod)}>{activeViews.map((view) => <option key={view.method} value={view.method}>{projectionLabel(view.method)}</option>)}</select></label>
                    <label><span>{t("Split", "資料分割")}</span><select aria-label={t("Filter by split", "依資料分割篩選")} value={splitFilter} onChange={(event) => setSplitFilter(event.target.value)}><option value="all">{t("All splits", "所有分割")}</option>{splits.map((split) => <option key={split}>{split}</option>)}</select></label>
                  </div>
                </div>
                <div className="plot-subtoolbar">
                  <label><span>{t("Class", "類別")}</span><select aria-label={t("Filter by class", "依類別篩選")} value={labelFilter} onChange={(event) => setLabelFilter(event.target.value)}><option value="all">{t("All classes", "所有類別")}</option>{labels.map((label) => <option key={label}>{label}</option>)}</select></label>
                  {canShowDisagreement && <label><span>{t("Color by", "著色依據")}</span><select aria-label={t("Color embedding by", "散點著色依據")} value={plotColorBy} onChange={(event) => setPlotColorBy(event.target.value === "disagreement" ? "disagreement" : "class")}>
                    <option value="class">{t("Class", "類別")}</option><option value="disagreement">標籤分歧</option>
                  </select></label>}
                  <div className="dimension-switch" role="group" aria-label={t("Projection dimension", "投影維度")}>
                    <button type="button" data-testid="dimension-2d" aria-pressed={dimension === 2} onClick={() => setDimension(2)}>2D</button>
                    <button type="button" data-testid="dimension-3d" aria-pressed={dimension === 3} onClick={() => setDimension(3)}>3D</button>
                  </div>
                </div>
                {run.unit === "object" && <fieldset className="visualize-object-result-filters">
                  <legend>{t("Object filters", "物件篩選")}</legend>
                  <label>{t("Minimum source short side", "來源最短邊至少")} · {objectMinShortPx}px
                    <input type="range" min={0} max={4096} step={1} value={objectMinShortPx}
                      aria-label={t("Minimum source short side", "來源最短邊至少")} data-testid="visualize-min-short-px"
                      onChange={(event) => { setBlockData(null); setObjectMinShortPx(event.target.valueAsNumber); }} />
                  </label>
                  {hasObjectConfidence && <>
                    <label>{t("Minimum confidence", "最低信心值")} · {objectConfidenceLabel(objectConfidenceMin)}
                      <input type="range" min={0} max={objectConfidenceMax} step="any" value={objectConfidenceMin}
                        aria-label={t("Minimum confidence", "最低信心值")} data-testid="visualize-confidence-min"
                        onKeyDown={(event) => stepObjectConfidence(event, setObjectConfidenceMin)}
                        onChange={(event) => { setBlockData(null); setObjectConfidenceMin(event.target.valueAsNumber); }} />
                    </label>
                    <label>{t("Maximum confidence", "最高信心值")} · {objectConfidenceLabel(objectConfidenceMax)}
                      <input type="range" min={objectConfidenceMin} max={1} step="any" value={objectConfidenceMax}
                        aria-label={t("Maximum confidence", "最高信心值")} data-testid="visualize-confidence-max"
                        onKeyDown={(event) => stepObjectConfidence(event, setObjectConfidenceMax)}
                        onChange={(event) => { setBlockData(null); setObjectConfidenceMax(event.target.valueAsNumber); }} />
                    </label>
                  </>}
                </fieldset>}
                {(currentView.method === "sumap" || currentView.method === "lda") && <p className="chart-projection-note">
                  {t("This supervised projection uses class labels to place points. Check separation in the original feature space.", "這個監督式投影用類別標籤排列資料點。請在原始特徵空間檢查類別分離情形。")}
                </p>}
                {currentRecords.length > 0 && useDisagreement && !disagreement && <div className="empty-filter"><div>
                  {currentDisagreement ? <>
                    <p role="alert">{t("Label disagreement is unavailable for this result.", "目前的結果無法計算標籤分歧。")}</p>
                    <button type="button" className="workspace-secondary" onClick={() => setDisagreementResponse(null)}>{t("Retry label disagreement", "重新計算標籤分歧")}</button>
                  </> : <p role="status">{t("Loading label disagreement…", "正在計算標籤分歧…")}</p>}
                </div></div>}
                {plottedRecords.length > 0 && (!useDisagreement || disagreement) && (
                  <ScatterPlot
                    points={plottedRecords}
                    classColors={plotClassColors}
                    disagreement={disagreement}
                    selectedIndices={selectedIndices}
                    inspectedIndex={selectedIndex}
                    onToggleSelection={toggleSelection}
                    onPointerSelect={selectMainPlotPoint}
                    onSelectArea={selectMainPlotArea}
                    dimension={dimension}
                    viewKey={JSON.stringify([currentRunId, activeModelId, currentView.method, splitFilter, labelFilter,
                      useDisagreement, objectMinShortPx, objectConfidenceMin, objectConfidenceMax])}
                    clusterCenters={dimension === 3 && usesKMeansBlocks ? blockData?.centers : undefined}
                  />
                )}
                {!plottedRecords.length && <div className="empty-filter"><div>
                  <p>{t("No images match these filters.", "沒有符合這些篩選條件的影像。")}</p>
                  <button type="button" className="workspace-secondary" onClick={() => {
                    setLabelFilter("all"); setSplitFilter("all"); setHiddenLegendSeries(new Set());
                    setObjectMinShortPx(0); setObjectConfidenceMin(0); setObjectConfidenceMax(1);
                  }}>{t("Reset filters", "重設篩選條件")}</button>
                </div></div>}
                {dimension === 3 && usesKMeansBlocks && currentRecords.length > 0 && (
                  <section className="block-drilldown" data-testid="kmeans-blocks">
                    <div className="block-controls">
                      <label>
                        <span>區塊數 K: {blockCount}</span>
                        <input
                          type="range"
                          min={4}
                          max={30}
                          value={blockCount}
                          aria-label={t("KMeans block count", "K-means 區塊數")}
                          data-testid="kmeans-count"
                          onChange={(event) => setBlockCount(Number(event.target.value))}
                        />
                      </label>
                      <label>
                        <span>進入 3D 區塊</span>
                        <select
                          aria-label={t("Enter KMeans block", "查看 K-means 區塊")}
                          data-testid="cluster-block-select"
                          value={selectedBlock ?? ""}
                          disabled={blockLoading || !blockData?.centers.length}
                          onChange={(event) => setSelectedBlock(Number(event.target.value))}
                        >
                          {blockData?.centers.filter((center) => center.count > 0).map((center) => (
                            <option key={center.block_id} value={center.block_id}>
                              #{center.block_id}（{center.count}）
                            </option>
                          ))}
                        </select>
                      </label>
                      <span className="muted-line" role="status" data-testid="kmeans-status">
                        {blockLoading ? "正在建立區塊…" : blockData ? `3D 已標記 ${blockData.k} 個區塊` : ""}
                      </span>
                    </div>
                    {selectedBlock !== null && (
                      <div className="block-drilldown-chart" data-testid="block-drilldown">
                        <div className="block-drilldown-heading">
                          <strong>區塊 #{selectedBlock} · 2D 框選／套索加入選取</strong>
                          <span>{blockData?.block_id === selectedBlock ? blockData.drilldown_points.length : 0} {t("points", "個資料點")}</span>
                        </div>
                        {blockData?.block_id === selectedBlock && blockData.drilldown_points.length ? (
                          <ScatterPlot
                            points={blockData.drilldown_points}
                            classColors={plotClassColors}
                            selectedIndices={selectedIndices}
                            onToggleSelection={toggleSelection}
                            onSelectArea={addSelection}
                            dimension={2}
                            viewKey={`${activeModelId}-${currentView.method}-${selectedBlock}-${blockCount}`}
                            testIdPrefix="block"
                          />
                        ) : (
                          <div className="muted-line" role="status">載入區塊內的 2D 投影…</div>
                        )}
                      </div>
                    )}
                    <NumberedPointSelection key={currentRunId} recordCount={run.records.length} onAdd={addSelection} />
                  </section>
                )}
                {disagreement && <div className="plot-legend visualize-legend visualize-disagreement-legend" role="group" aria-label={t("Label disagreement legend", "標籤分歧圖例")} data-testid="visualize-disagreement-legend">
                  <div className="visualize-disagreement-scale"><strong>分歧</strong>
                    <div className="visualize-disagreement-ramp" style={{ backgroundImage: `linear-gradient(to right, ${disagreementColorscale.map(([, color]) => color).join(", ")})` }} aria-hidden="true" />
                    <span className="visualize-disagreement-ticks"><span>0</span><span>0.5</span><span>1</span></span>
                  </div>
                  <span><i className="visualize-disagreement-line-key" aria-hidden="true" />相鄰異類</span>
                  <small>分歧是原始特徵中 {disagreement.k} 個近鄰的異類比例。紅線連接不同類的最近鄰。</small>
                </div>}
                {!useDisagreement && <div className="plot-legend visualize-legend" role="group" aria-label={t("Class and split legend", "類別與資料分割圖例")}>
                  <div className="visualize-legend-group visualize-class-legend-group" role="group" aria-label={t("Classes by color", "類別顏色")}>
                    <strong>{t("Class", "類別")}</strong>
                    {legendSeries.map(({ label, split, key }) => <button type="button" className="workspace-secondary" key={key}
                      aria-label={`${label} (${split})`} title={`${label} (${split})`}
                      aria-pressed={!hiddenLegendSeries.has(key)} onClick={() => setHiddenLegendSeries((previous) => {
                        const next = new Set(previous);
                        if (next.has(key)) next.delete(key);
                        else next.add(key);
                        return next;
                      })}><i style={{ background: plotClassColors.get(label) }} aria-hidden="true" />
                      <i className={`visualize-legend-symbol ${splitSymbol(split)}`} aria-hidden="true" />{label} ({split})</button>)}
                    <button type="button" className="workspace-secondary" disabled={hiddenLegendSeries.size === 0}
                      onClick={() => setHiddenLegendSeries(new Set())}>{t("Show all classes", "全選類別")}</button>
                    <button type="button" className="workspace-secondary" disabled={hiddenLegendSeries.size === legendSeries.length}
                      onClick={() => setHiddenLegendSeries(new Set(legendSeries.map((series) => series.key)))}>{t("Hide all classes", "全不選")}</button>
                  </div>
                </div>}
                {currentRunId && <button type="button" className="workspace-secondary" data-testid="open-class-similarity"
                  onClick={() => navigateTo("class_similarity")}>{t("Class similarity distribution", "類別相似度分布")}</button>}
                {currentRunId && <details ref={labelQualityDisclosure} className="visualize-label-quality-disclosure" data-testid="visualize-label-quality"
                  onToggle={(event) => {
                    const open = event.currentTarget.open;
                    setLabelQualityOpen(open);
                    if (open) setLabelQualityMounted(true);
                  }}>
                  <summary>🩹 標錯偵測／類別混淆（全維度特徵）</summary>
                  {labelQualityMounted && <Suspense fallback={<WorkspaceLoading title={t("Label quality", "標錯偵測／類別混淆")} />}>
                    <LazyLabelQualityWorkspace models={run.models} predictionFolder={run.mode === "detector" && predictionFolderReady ? predictionFolder.trim() : undefined} embedded visible={labelQualityOpen} key={`${currentRunId}-${activeModelId}-embedded`}
                      runId={currentRunId} modelId={activeModelId} unit={run.unit} mode={run.mode} records={run.records}
                      onDirtyChange={updateCleanlabState}
                      onReturn={() => { if (labelQualityDisclosure.current) labelQualityDisclosure.current.open = false; }}
                      onOpenRecord={(index) => {
                        setRankedViewerContext(null);
                        setSelectedIndex(index);
                        setSelectedIndices((current) => current.includes(index) ? current : [...current, index]);
                      }}
                      onReplaceSelection={replaceSelection} />
                  </Suspense>}
                </details>}
                {currentRunId && <VisualizeViewsHtmlExport runId={currentRunId} />}
              </section>

              <section className="detail-card visualize-inspector" aria-labelledby="selected-source-title">
                {visualizeAsideTab !== "selection" && selectedRecord && run && <section className="visualize-cross-tab-inspector" data-testid="visualize-cross-tab-inspector" aria-label={t("Selected image inspection", "選取影像檢視槽")}>
                  <div className="detail-card-heading">
                    <h2>{run.unit === "object" ? t("Selected object", "選取的物件") : t("Selected image", "選取的影像")}</h2>
                    <span className="detail-count">#{selectedRecord.index}</span>
                    <button type="button" className="workspace-secondary" aria-label={t("Close image inspection", "關閉影像檢視")}
                      onClick={() => setSelectedIndex(null)}>×</button>
                  </div>
                  {run.unit === "object" && <div className="object-image-view" role="group" aria-label={t("Image view", "影像檢視")}>
                    <button className="workspace-secondary" type="button" aria-pressed={showingObjectCrop} onClick={() => setObjectImageView("crop")}>{t("Object crop", "物件裁切")}</button>
                    <button className="workspace-secondary" type="button" aria-pressed={!showingObjectCrop} onClick={() => setObjectImageView("source")}>{t("Original image", "原圖")}</button>
                  </div>}
                  <div className="image-preview"><div className="image-stage"><img src={selectedImageUrl} alt={selectedRecord.filename}
                    hidden={imagePreviewFailed} onError={() => setFailedPreviewUrl(selectedImageUrl)}
                    onLoad={() => setFailedPreviewUrl((url) => url === selectedImageUrl ? null : url)} />
                    {imagePreviewFailed && <p className="image-preview-error" role="alert">{t("Unable to load this image. Check that the source file is still available.", "無法載入這張影像。請確認來源檔案仍可讀取。")}</p>}
                    {!imagePreviewFailed && showSelectedBox && selectedRecord.bbox && <svg aria-label={t("Selected object bounding box", "所選物件框")} viewBox="0 0 1 1" preserveAspectRatio="none"><rect x={selectedRecord.bbox[0] - selectedRecord.bbox[2] / 2} y={selectedRecord.bbox[1] - selectedRecord.bbox[3] / 2} width={selectedRecord.bbox[2]} height={selectedRecord.bbox[3]} /></svg>}
                  </div></div>
                  <div className="visualize-cross-tab-inspector-heading">
                    <strong title={selectedRecord.filename}>{selectedRecord.filename}</strong>
                    <span>{selectedRecord.label} · {selectedRecord.split}</span>
                    {selectedRecord.bbox && <span>{t("Box", "標註框")} {selectedRecord.bbox.map((value) => value.toFixed(3)).join(", ")}</span>}
                  </div>
                  {crossTabViewerIndices.length > 0 && <div className="selected-image-navigation" aria-label={t("Image navigation", "影像瀏覽")}>
                    <button type="button" aria-label={t("Previous selected image", "上一張選取影像")} disabled={crossTabViewerPosition <= 0} onClick={() => moveSelectedImage(-1)}>◀</button>
                    <span>{crossTabViewerPosition + 1} / {crossTabViewerIndices.length}</span>
                    <button type="button" aria-label={t("Next selected image", "下一張選取影像")} disabled={crossTabViewerPosition >= crossTabViewerIndices.length - 1} onClick={() => moveSelectedImage(1)}>▶</button>
                  </div>}
                  {canShowAnnotationBoxes && <label className="annotation-overlay-toggle">
                    <input type="checkbox" aria-label={t("Show annotation boxes", "顯示標註框")} checked={showAnnotationOverlay}
                      onChange={(event) => setShowAnnotationOverlay(event.target.checked)} />
                    <span>{t("Show annotation boxes", "顯示標註框")}</span>
                  </label>}
                  <SourceImagePreview src={selectedImageUrl} filename={selectedRecord.filename} box={showSelectedBox ? selectedRecord.bbox : undefined} />
                  {currentRunId && <SelectedImageActions key={`cross-image-actions-${currentRunId}-${selectedRecord.index}`}
                    runId={currentRunId} index={selectedRecord.index} cartCount={curationCount} onCartCountChange={setCurationCount} />}
                  {currentRunId && <VisualizeLabelingAction key={`cross-labeling-${currentRunId}-${selectedRecord.index}`}
                    runId={currentRunId} modelId={activeModelId} indices={[selectedRecord.index]} source="viewer" defaultTask="relabel"
                    predictionFolder={run.mode === "detector" && predictionFolderReady ? predictionFolder : undefined} />}
                  {canSearchSimilar && <button type="button" className="workspace-secondary"
                    onClick={() => startSimilarSearch(selectedRecord.index)}>{t("Find similar images", "找相似影像")}</button>}
                </section>}
                <div className="visualize-aside-tabs" role="tablist" aria-label={t("Review panel", "檢視面板")}>
                  <button type="button" role="tab" aria-selected={visualizeAsideTab === "selection"}
                    aria-controls="visualize-aside-selection" onClick={() => setVisualizeAsideTab("selection")}>
                    {t("Selection", "選取")}{selectedIndices.length ? ` · ${selectedIndices.length}` : ""}
                  </button>
                  <button type="button" role="tab" aria-selected={visualizeAsideTab === "similar"}
                    aria-controls="visualize-aside-selection visualize-aside-discovery"
                    onClick={() => setVisualizeAsideTab("similar")}>
                    {t("Similar", "相似")}
                  </button>
                  <button type="button" role="tab" aria-selected={visualizeAsideTab === "duplicate"}
                    aria-controls="visualize-aside-discovery" onClick={() => setVisualizeAsideTab("duplicate")}>
                    {t("Duplicates", "重複")}
                  </button>
                  <button type="button" role="tab" aria-selected={visualizeAsideTab === "sampling"}
                    aria-controls="visualize-aside-review" onClick={() => setVisualizeAsideTab("sampling")}>
                    {t("Sampling", "選樣")}
                  </button>
                  {run.mode === "detector" && predictionFolderReady && <button type="button" role="tab" aria-selected={visualizeAsideTab === "prediction"}
                    aria-controls="visualize-aside-review" onClick={() => setVisualizeAsideTab("prediction")}>{t("Prediction review", "挖錯")}</button>}
                  <button type="button" role="tab" aria-selected={visualizeAsideTab === "health"}
                    aria-controls="visualize-aside-review" onClick={() => setVisualizeAsideTab("health")}>{t("Health card", "體檢卡")}</button>
                  <button type="button" role="tab" aria-selected={visualizeAsideTab === "bucket"}
                    aria-controls="visualize-aside-review" onClick={() => setVisualizeAsideTab("bucket")}>{t("Bucket 1", "桶①佔比")}</button>
                  <button type="button" role="tab" aria-selected={visualizeAsideTab === "export"}
                    aria-controls="visualize-aside-export" onClick={() => setVisualizeAsideTab("export")}>{t("Export list", "匯出清單")}{curationCount ? ` · ${curationCount}` : ""}</button>
                </div>
                <div id="visualize-aside-selection" className="visualize-aside-panel" role="tabpanel" hidden={visualizeAsideTab !== "selection" && visualizeAsideTab !== "similar"}>
                <div hidden={visualizeAsideTab === "similar"}>
                <div className="visualize-result-tools" aria-label={t("Selection actions", "選取操作")} role="group">
                  <span className="visualize-visible-count">{t(`${plottedRecords.length.toLocaleString()} of ${currentView.points.length.toLocaleString()} visible`, `顯示 ${plottedRecords.length.toLocaleString()}／${currentView.points.length.toLocaleString()} 筆`)}</span>
                  <span className="visualize-selection-count" data-testid="selection-count" aria-live="polite">{t(`${selectedIndices.length} selected`, `已選 ${selectedIndices.length} 筆`)}</span>
                  <label className="visualize-selection-sort"><span>{t("Sort", "排序")}</span><select value={selectionGallery.sort}
                    onChange={(event) => selectionGallery.setSort(event.target.value as typeof selectionGallery.sort)}>
                    <option value="spatial">{t("Spatial order", "空間順序")}</option>
                    <option value="outlier">{t("Outlier score", "離群度")}</option>
                    <option value="disagreement">{t("Label disagreement", "標籤分歧")}</option>
                    <option value="filename">{t("Filename", "檔名")}</option>
                  </select></label>
                  {filteredSelectionCount > 0 && <span>{t(`${filteredSelectionCount} outside filters`, `${filteredSelectionCount} 筆在篩選範圍外`)}</span>}
                  {selectedIndices.length > 0 && <button type="button" data-testid="add-selection-to-curation" className="add-curation-selection" disabled={addingToCuration || !currentRunId} onClick={() => void addSelectedToCuration()}>{addingToCuration ? t("Adding…", "正在加入…") : t("Add selected to curation", "將選取項目加入策展")}</button>}
                  {selectedIndices.length > 0 && currentRunId && <VisualizeLabelingAction key={`${currentRunId}-${selectedIndices.join(",")}`} runId={currentRunId}
                    modelId={activeModelId} indices={selectedIndices} source="selection" predictionFolder={run.mode === "detector" && predictionFolderReady ? predictionFolder : undefined}
                    defaultTask={selectionGallery.sort === "outlier" ? "verify" : "relabel"} />}
                  <button type="button" data-testid="find-selection-similar" disabled={!canSearchSimilar || selectionSearchIndex === undefined}
                    onClick={() => { if (selectionSearchIndex !== undefined) startSimilarSearch(selectionSearchIndex); }}>
                    {t("Find similar from selection", "找相似影像")}
                  </button>
                  {selectedIndices.length > 0 && <button type="button" className="clear-selection" onClick={clearSelection}>{t("Clear selection", "清除選取")}</button>}
                </div>
                <div className="detail-card-heading">
                  <h2 id="selected-source-title">{selectedRecord ? (run.unit === "object" ? t("Selected object", "選取的物件") : t("Selected image", "選取的影像")) : t("Inspect a thumbnail", "查看縮圖")}</h2>
                  {selectedRecord && <div className="image-inspector-actions">
                    <span className="detail-count">#{selectedRecord.index}</span>
                    <button type="button" className="workspace-secondary" aria-label={t("Close image inspection", "關閉影像檢視")}
                      onClick={() => { setSelectedIndex(null); setRankedViewerContext(null); }}>×</button>
                  </div>}
                </div>
                </div>
                {selectedRecord && run ? (
                  <>
                    <div hidden={visualizeAsideTab === "similar"}>
                    {run.unit === "object" && <div className="object-image-view" role="group" aria-label={t("Image view", "影像檢視")}>
                      <button className="workspace-secondary" type="button" aria-pressed={showingObjectCrop} onClick={() => setObjectImageView("crop")}>{t("Object crop", "物件裁切")}</button>
                      <button className="workspace-secondary" type="button" aria-pressed={!showingObjectCrop} onClick={() => setObjectImageView("source")}>{t("Original image", "原圖")}</button>
                    </div>}
                    <div className="image-preview"><div className="image-stage"><img
                      key={selectedImageUrl}
                      data-testid="selected-image"
                      src={selectedImageUrl}
                      alt={selectedRecord.filename}
                      hidden={imagePreviewFailed}
                      onError={() => setFailedPreviewUrl(selectedImageUrl)}
                      onLoad={() => setFailedPreviewUrl((url) => url === selectedImageUrl ? null : url)}
                    />{imagePreviewFailed && <p className="image-preview-error" role="alert">{t("Unable to load this image. Check that the source file is still available.", "無法載入這張影像。請確認來源檔案仍可讀取。")}</p>}
                    {!imagePreviewFailed && showSelectedBox && selectedRecord.bbox && <svg data-testid="selected-object-bbox" aria-label={t("Selected object bounding box", "所選物件框")} viewBox="0 0 1 1" preserveAspectRatio="none"><rect x={selectedRecord.bbox[0] - selectedRecord.bbox[2] / 2} y={selectedRecord.bbox[1] - selectedRecord.bbox[3] / 2} width={selectedRecord.bbox[2]} height={selectedRecord.bbox[3]} /></svg>}</div></div>
                    <div className="image-name" data-testid="selected-image-name" title={selectedRecord.filename}>{selectedRecord.filename}</div>
                    <SourceImagePreview key={selectedImageUrl} src={selectedImageUrl} filename={selectedRecord.filename}
                      box={showSelectedBox ? selectedRecord.bbox : undefined} />
                    {selectedViewPosition >= 0 && (
                      <div className="selected-image-navigation" data-testid="selected-image-navigation">
                        <button type="button" aria-label={rankedViewer ? t("Previous ranked image", "上一張排序影像") : t("Previous selected image", "上一張選取影像")} data-testid="selected-image-previous" disabled={selectedViewPosition <= 0} onClick={() => moveSelectedImage(-1)}>◀</button>
                        <span>{selectedViewPosition + 1} / {viewerIndices.length} {rankedViewer ? t("ranked", "筆排序") : t("selected", "筆選取")}</span>
                        <button type="button" aria-label={rankedViewer ? t("Next ranked image", "下一張排序影像") : t("Next selected image", "下一張選取影像")} data-testid="selected-image-next" disabled={selectedViewPosition >= viewerIndices.length - 1} onClick={() => moveSelectedImage(1)}>▶</button>
                      </div>
                    )}
                    {canShowAnnotationBoxes && (
                      <label className="annotation-overlay-toggle">
                        <input
                          type="checkbox"
                          aria-label={t("Show annotation boxes", "顯示標註框")}
                          checked={showAnnotationOverlay}
                          onChange={(event) => setShowAnnotationOverlay(event.target.checked)}
                        />
                        <span>{t("Show annotation boxes", "顯示標註框")}</span>
                      </label>
                    )}
                    <div className="metadata-list">
                      <div><span>{t("Class", "類別")}</span><strong>{selectedRecord.label}</strong></div>
                      <div><span>{t("Split", "資料分割")}</span><strong>{selectedRecord.split}</strong></div>
                      {run.unit === "object" && <>
                        <div><span>{t("Object", "物件")}</span><strong data-testid="selected-object-index">{(selectedRecord.obj_index ?? 0) + 1}</strong></div>
                        <div><span>{t("Box (cx, cy, w, h)", "標註框（cx、cy、w、h）")}</span><strong data-testid="selected-object-box">{selectedRecord.bbox?.map((value) => value.toFixed(3)).join(", ")}</strong></div>
                      </>}
                      <div><span>{t("Model", "模型")}</span><strong>{activeModelId}</strong></div>
                      <div><span>{t("Method", "投影")}</span><strong>{currentView.method.toUpperCase()}</strong></div>
                    </div>
                    {currentRunId && <SelectedImageActions key={`image-actions-${currentRunId}-${selectedRecord.index}`}
                      runId={currentRunId} index={selectedRecord.index} cartCount={curationCount} onCartCountChange={setCurationCount} />}
                    {canSearchSimilar && (
                      <button
                        type="button"
                        className="similar-start-button"
                        data-testid="similar-start"
                        onClick={() => startSimilarSearch(selectedRecord.index)}
                      >
                        {t("Find similar images", "以圖搜圖")}
                      </button>
                    )}
                    {currentRunId && <VisualizeLabelingAction key={`${currentRunId}-${selectedRecord.index}`} runId={currentRunId}
                      modelId={activeModelId} indices={[selectedRecord.index]} source="viewer" defaultTask="relabel"
                      predictionFolder={run.mode === "detector" && predictionFolderReady ? predictionFolder : undefined} />}
                    {selectedDiagnosticKey && <details className="diagnostic-inline-disclosure" data-testid="inline-diagnostics"
                      key={selectedDiagnosticKey} open={inlineDiagnosticOpen} onToggle={(event) => {
                        const open = event.currentTarget.open;
                        if (open === inlineDiagnosticOpen) return;
                        setClosedDiagnosticKey((current) => open ? current === selectedDiagnosticKey ? null : current : selectedDiagnosticKey);
                      }}>
                      <summary>{t("Model diagnostics", "模型診斷")}</summary>
                      {inlineDiagnosticOpen && <div className="diagnostic-inline-content">
                        {!inlineDiagnosticSupported ? <p>{t(`Model diagnostics require DINOv2. The selected model is ${activeModelId}.`, `模型診斷需要 DINOv2。目前選取的是 ${activeModelId}。`)}</p>
                          : diagnosticMatchesSelection ? diagnosticContent
                          : inlineDiagnosticError?.key === selectedDiagnosticKey ? <div className="alert alert-error" role="alert">
                            <p>{inlineDiagnosticError.message}</p>
                            <button type="button" className="secondary-action" onClick={() => void openDiagnosticsReference(selectedRecord.index, selectedDiagnosticKey)}>{t("Try again", "重試")}</button>
                          </div> : <p role="status">{t("Verifying the selected image…", "正在確認所選影像的來源…")}</p>}
                      </div>}
                    </details>}
                    <button
                      type="button"
                      className="similar-start-button"
                      data-testid="open-diagnostics-reference"
                      onClick={() => openDiagnosticsReference(selectedRecord.index)}
                    >
                      {t("Open diagnostics workspace", "開啟模型診斷工作區")}
                    </button>
                    </div>
                    {visualizeAsideTab === "similar" && similarChain.length === 0 && <p className="visualize-similar-empty" role="status">
                      {canSearchSimilar
                        ? t("Choose Find similar images in Selection to start a search.", "請先在「選取」面板按「找相似影像」開始搜尋。")
                        : run.mode === "classifier" && run.unit === "image"
                          ? t("Choose an image embedding model to enable image similarity search.", "請選擇影像特徵模型以啟用以圖搜圖。")
                          : t("Image similarity search is not available for this run.", "這次分析不支援以圖搜圖。")}
                    </p>}
                    {canSearchSimilar && similarChain.length > 0 && (
                      <section className="similar-panel" data-testid="similar-panel" aria-label={t("Similar images", "相似影像")}>
                        <div className="similar-heading">
                          <div><div className="eyebrow">{t("IMAGE SEARCH", "影像搜尋")}</div><h4>{t("Similar images", "相似影像")}</h4></div>
                          <button type="button" aria-label={t("Close similar search", "關閉相似搜尋")} onClick={closeSimilarSearch}>×</button>
                        </div>
                        <div className="similar-chain" aria-label={t("Query history", "查詢紀錄")}>
                          {similarChain.map((index, position) => (
                            <button
                              type="button"
                              key={`${position}-${index}`}
                              data-testid="similar-query-chip"
                              aria-current={position === similarChain.length - 1 ? "step" : undefined}
                              onClick={() => truncateSimilarChain(position)}
                            >
                              #{index + 1}
                            </button>
                          ))}
                        </div>
                        <p className="similar-caption">
                          {t("Query image:", "查詢影像：")} {run.records[similarQueryIndex ?? selectedRecord.index]?.filename} · {t("Nearest cosine distance first", "依餘弦距離由近到遠排序")}
                        </p>
                        <label className="similar-k-field">
                          <span>{t("Results (k)", "結果數（k）")}</span>
                          <input
                            aria-label={t("Similar result count", "相似結果數")}
                            type="number"
                            min={1}
                            max={Math.max(1, run.records.length - 1)}
                            value={Math.min(similarK, Math.max(1, run.records.length - 1))}
                            onChange={(event) => {
                              const value = Number(event.target.value);
                              if (Number.isInteger(value) && value >= 1) setSimilarK(value);
                            }}
                          />
                        </label>
                        {similarLoading && <div className="similar-status" role="status">{t(`Searching ${activeModelId} embeddings…`, `正在搜尋 ${activeModelId} 特徵向量…`)}</div>}
                        {similarError && <div className="similar-error" role="alert">{similarError}</div>}
                        {!similarLoading && similarResults && (
                          <>
                            <div className="similar-status" data-testid="similar-status">
                              {t(`${similarResults.results.length} result(s)`, `${similarResults.results.length} 筆結果`)} · {similarResults.model_id}
                            </div>
                            <div className="similar-results">
                              {similarResults.results.map(({ index, distance }) => {
                                const record = run.records[index];
                                return (
                                  <article className="similar-result" data-testid="similar-result" data-index={index} key={index}>
                                    <img
                                      src={`/api/v1/runs/${encodeURIComponent(currentRunId || "")}/images/${index}/${recordThumbnailSuffix}`}
                                      alt={record.filename}
                                      loading="lazy"
                                    />
                                    <div className="similar-result-info">
                                      <strong title={record.filename}>{record.filename}</strong>
                                      <span>{record.label} · d={distance.toFixed(4)}</span>
                                    </div>
                                    <button
                                      type="button"
                                      aria-label={t(`Use ${record.filename} as query`, `用 ${record.filename} 繼續搜尋`)}
                                      onClick={() => continueSimilarSearch(index)}
                                    >
                                      ↻
                                    </button>
                                    <button
                                      type="button"
                                      className="result-curation-button"
                                      data-testid={`curate-similar-${index}`}
                                      disabled={addingToCuration || !currentRunId}
                                      onClick={() => void addRecordsToCuration([index], "similar", { [index]: distance })}
                                    >
                                      {t("Add to Curation", "加入策展清單")}
                                    </button>
                                  </article>
                                );
                              })}
                            </div>
                            <button
                              type="button"
                              className="similar-export-button"
                              data-testid="similar-export"
                              disabled={similarLoading}
                              onClick={exportSimilarSearch}
                            >
                              {t("Export query and results CSV", "匯出查詢與結果 CSV")}
                            </button>
                          </>
                        )}
                      </section>
                    )}
                  </>
                ) : visualizeAsideTab === "similar" ? (
                  <div className="detail-empty"><div className="image-placeholder" aria-hidden="true">▧</div><p>{t("Select a point, then choose Similar to start a search.", "請先選取資料點，再開啟相似影像搜尋。")}</p></div>
                ) : !selectionGallery.indices.length && !selectedIndices.length && (
                  <div className="detail-empty"><div className="image-placeholder" aria-hidden="true">▧</div><p>{t("Select a point to inspect its image and annotations.", "點選散佈圖上的資料點，即可查看影像與標註。")}</p></div>
                )}
                {visualizeAsideTab !== "similar" && currentRunId && <SelectionGallery runId={currentRunId} unit={run.unit}
                  records={run.records} selectedIndex={selectedIndex} selectedCount={selectedIndices.length} cartCount={curationCount} gallery={selectionGallery} showSort={false}
                  onOpen={(index) => { setRankedViewerContext(null); setSelectedIndex(index); }} />}
                <div hidden={visualizeAsideTab === "similar"}>
                  {currentRunId && <CurationJournal key={currentRunId} runId={currentRunId} selection={selectedIndices}
                    onReselect={(indices) => {
                      setRankedViewerContext(null);
                      setSelectedIndices(indices);
                      setSelectedIndex(indices[0] ?? null);
                    }} />}
                  <div ref={setRankingPanelMount} />
                </div>
                </div>
                <div id="visualize-aside-discovery" className="visualize-aside-panel" role="tabpanel" hidden={visualizeAsideTab !== "similar" && visualizeAsideTab !== "duplicate"}>
                  <div ref={setSearchPanelMount} />
                </div>
                <div id="visualize-aside-review" className="visualize-aside-panel" role="tabpanel" hidden={!reviewPanelActive}>
                  {currentRunId && <VisualizeReviewTools key={currentRunId + ":" + activeModelId} activeTool={activeReviewTool} runId={currentRunId} run={run}
                    modelId={activeModelId} selectedIndex={selectedIndex} predictionFolder={predictionFolder.trim()} addingToCuration={addingToCuration}
                    onSelect={(indices) => { replaceSelection(indices); setVisualizeAsideTab("selection"); }} onInspect={(index, context) => { setRankedViewerContext(context ?? null); setSelectedIndex(index); }}
                    onCurate={(indices, source, scores) => void addRecordsToCuration(indices, source, scores)} />}
                </div>
                <div id="visualize-aside-export" className="visualize-aside-panel" role="tabpanel" hidden={visualizeAsideTab !== "export"}>
                  <VisualizeExportList total={curationCount} onCountChange={setCurationCount} onOpenCuration={() => navigateTo("curation")} />
                </div>
              </section>
            </div>
            {!!run.records.length && searchPanelMount && createPortal(
              <section className="search-workspace" data-testid="search-review-workspace" aria-label={t("Text search and duplicate review", "以文搜圖與重複覆核")}>
                <div className="search-workspace-heading">
                  <div><div className="eyebrow">{t("IMAGE DISCOVERY", "影像探索")}</div><h3>{t("Text search and duplicate review", "以文搜圖與重複覆核")}</h3></div>
                  <span>{t("Cosine and dHash matches are candidates for review.", "餘弦距離和 dHash 用來找出應覆核的候選。")}</span>
                </div>
                <div className="search-tool-grid">
                  <section className="search-tool-card" hidden={visualizeAsideTab !== "similar"} aria-label={t("Text search", "以文搜圖")}>
                    <div className="search-tool-title"><div><div className="eyebrow">CHINESE-CLIP</div><h4>{t("Search by text", "以文字搜尋")}</h4></div></div>
                    <p className="search-tool-note">繁體與簡體中文查詢會沿用 Chinese-CLIP 文字塔；英文亦可查詢。</p>
                    {canSearchText ? <form className="search-form" onSubmit={(event) => { event.preventDefault(); void searchByText(); }}>
                      <label>
                        <span>{t("Text query", "輸入查詢文字")}</span>
                        <input
                          aria-label={t("Chinese-CLIP text query", "Chinese-CLIP 查詢文字")}
                          value={textQuery}
                          maxLength={512}
                          placeholder="例如：斑馬、夜間反光、zebra"
                          onChange={(event) => {
                            textRequest.current += 1;
                            textSearchSignature.current = "";
                            setTextResults(null);
                            setTextSearchInput(null);
                            setTextError("");
                            setTextLoading(false);
                            setTextQuery(event.target.value);
                          }}
                        />
                      </label>
                      <label className="search-count-field">
                        <span>{t("Results", "結果")}</span>
                        <input
                          aria-label={t("Text result count", "文字搜尋結果數")}
                          type="number"
                          min={1}
                          max={Math.max(1, run.records.length)}
                          value={Math.min(textResultCount, Math.max(1, run.records.length))}
                          onChange={(event) => {
                            const value = Number(event.target.value);
                            if (Number.isInteger(value) && value >= 1) {
                              textRequest.current += 1;
                              textSearchSignature.current = "";
                              setTextResults(null);
                              setTextSearchInput(null);
                              setTextError("");
                              setTextLoading(false);
                              setTextResultCount(value);
                            }
                          }}
                        />
                      </label>
                    </form> : <p className="search-tool-note" role="status">{t("Run Chinese-CLIP image embeddings and select that model above to enable text search.", "請先以 Chinese-CLIP 分析，再從上方選取模型以使用文字搜尋。")}</p>}
                    {canSearchText && textError && <div className="search-error" role="alert">{textError}</div>}
                    {canSearchText && textLoading && <div className="search-status" role="status">{t(`Encoding query with ${activeModelId}…`, `正在用 ${activeModelId} 轉換查詢文字…`)}</div>}
                    {canSearchText && !textLoading && textResults && (
                      <>
                        <div className="search-status" data-testid="text-search-status" role="status">
                          “{textResults.query}” · {t(`${textResults.results.length} result(s)`, `${textResults.results.length} 筆結果`)} · {textResults.model_id} · {t("cosine distance ascending", "依餘弦距離由近到遠")}
                        </div>
                        {textResults.results.length ? (
                          <div className="text-search-results">
                            {textResults.results.map(({ index, distance }) => {
                              const record = run.records[index];
                              return (
                                <article className="text-search-result" data-testid="text-search-result" data-index={index} key={index}>
                                  <img src={`/api/v1/runs/${encodeURIComponent(currentRunId || "")}/images/${index}/${recordThumbnailSuffix}`} alt={record.filename} loading="lazy" />
                                  <strong title={record.filename}>{record.filename}</strong>
                                  <small>{record.label} · {record.split}{record.obj_index != null ? ` · ${t("Object", "物件")} ${record.obj_index + 1}` : ""} · d={distance.toFixed(4)}</small>
                                  <button type="button" aria-label={t(`Use ${record.filename} as visual search query`, `用 ${record.filename} 以圖搜圖`)} onClick={() => startSimilarSearch(index)}>{t("Find similar images", "以圖搜圖")}</button>
                                  <button
                                    type="button"
                                    className="result-curation-button"
                                    data-testid={`curate-text-${index}`}
                                    disabled={addingToCuration || !currentRunId}
                                    onClick={() => void addRecordsToCuration([index], "search", { [index]: distance })}
                                  >
                                    {t("Add to Curation", "加入策展清單")}
                                  </button>
                                </article>
                              );
                            })}
                          </div>
                        ) : <p className="search-tool-note">{t("No matching images were found.", "找不到符合的影像。")}</p>}
                        <button type="button" className="search-export-button" data-testid="text-search-export" onClick={() => void exportTextSearch()}>{t("Export text-search CSV", "匯出以文搜圖結果 CSV")}</button>
                      </>
                    )}
                  </section>

                  <section className="search-tool-card" hidden={visualizeAsideTab !== "duplicate"} aria-label={t("Duplicate review", "重複覆核")}>
                    <div className="search-tool-title"><div><div className="eyebrow">{t("REVIEW CANDIDATES", "覆核候選")}</div><h4>{t("Duplicates and split leakage", "重複影像與跨分割洩漏")}</h4></div></div>
                    <p className="search-tool-note">{t("Use dHash for visual near-copies and embeddings for semantic near-duplicates. Review each pair before taking action.", "dHash 用來找外觀近似的影像，特徵向量用來找語意近似的影像。逐組覆核後再處理。")}</p>
                    <div className="duplicate-controls">
                      <label>
                        <span>{t("Method", "查重方式")}</span>
                        <select aria-label={t("Duplicate method", "查重方式")} value={availableDuplicateMethod} onChange={(event) => setDuplicateMethod(event.target.value as "phash" | "embedding")}>
                          {run.unit === "image" && <option value="phash">{t("dHash (visual)", "dHash（外觀）")}</option>}
                          <option value="embedding">{t("Embedding (semantic)", "特徵向量（語意）")}</option>
                        </select>
                      </label>
                      {availableDuplicateMethod === "phash" ? (
                        <label>
                          <span>Hamming ≤ {duplicateHamming}</span>
                          <input aria-label={t("dHash distance threshold", "dHash 距離門檻")} type="range" min={0} max={16} value={duplicateHamming} onChange={(event) => setDuplicateHamming(Number(event.target.value))} />
                        </label>
                      ) : (
                        <label>
                          <span>Cosine ≤ {duplicateDistance.toFixed(2)}</span>
                          <input aria-label={t("Embedding distance threshold", "特徵向量距離門檻")} type="range" min={0} max={0.5} step={0.01} value={duplicateDistance} onChange={(event) => setDuplicateDistance(Number(event.target.value))} />
                        </label>
                      )}
                      <label className="duplicate-cross-split">
                        <input type="checkbox" aria-label={t("Only cross-split pairs", "只找跨分割配對")} checked={duplicateCrossSplit} onChange={(event) => setDuplicateCrossSplit(event.target.checked)} />
                        <span>{t("Only cross-split pairs", "只找跨分割配對")}</span>
                      </label>
                      <button type="button" onClick={() => void scanDuplicateCandidates()} disabled={duplicateLoading || busy}>
                        {duplicateLoading ? t("Scanning…", "正在掃描…") : t("Scan candidates", "掃描候選")}
                      </button>
                    </div>
                    {duplicateError && <div className="search-error" role="alert">{duplicateError}</div>}
                    {duplicateLoading && <div className="search-status" role="status">{availableDuplicateMethod === "phash"
                      ? t("Comparing perceptual hashes…", "正在比對影像感知雜湊…")
                      : t(`Comparing ${activeModelId} embeddings…`, `正在比對 ${activeModelId} 特徵向量…`)}</div>}
                    {!duplicateLoading && duplicateResults && !duplicateMatchesModel && <p className="search-tool-note" role="status">
                      {t("The duplicate results belong to another model. Switch back or scan again.", "查重結果使用另一個模型，請切回原模型或重新掃描。")}
                    </p>}
                    {!duplicateLoading && duplicateResults && duplicateMatchesModel && (
                      <>
                        <div className="search-status" data-testid="duplicate-status" role="status">
                          {t(`${duplicateResults.results.length} pair(s)`, `${duplicateResults.results.length} 組配對`)} · {duplicateResults.method === "phash" ? "dHash" : `${duplicateResults.model_id} embedding`}
                          {duplicateResults.method === "phash" ? ` · Hamming ≤ ${duplicateScanUsed?.max_hamming}` : ` · cosine ≤ ${duplicateScanUsed?.max_distance?.toFixed(2)}`}
                          {duplicateResults.cross_split_only ? t(" · cross-split only", " · 僅跨資料分割") : t(" · all splits", " · 所有資料分割")}
                        </div>
                        {duplicateResults.results.length ? (
                          <>
                          <button type="button" className="search-export-button" disabled={addingToCuration || !currentRunId}
                            onClick={() => void addRecordsToCuration([...new Set(duplicateResults.results.map((pair) => pair.right_index))], "duplicate")}>{t("Add all right-side images to Curation", "將全部右側影像加入清單")}</button>
                          <div className="duplicate-results">
                            {duplicateResults.results.slice(0, 50).map(({ left_index, right_index, distance }) => {
                              return (
                                <article className="duplicate-pair" data-testid="duplicate-result" data-pair={`${left_index}-${right_index}`} key={`${left_index}-${right_index}`}>
                                  {[left_index, right_index].map((index) => {
                                    const record = run.records[index];
                                    return (
                                      <button type="button" className="duplicate-image" key={index} onClick={() => { setRankedViewerContext([left_index, right_index]); setSelectedIndex(index); }} title={t(`Open ${record.filename}`, `開啟 ${record.filename}`)}>
                                        <img src={`/api/v1/runs/${encodeURIComponent(currentRunId || "")}/images/${index}/${recordThumbnailSuffix}`} alt="" loading="lazy" />
                                        <strong>{record.filename}</strong>
                                        <small>{record.label} · {record.split}</small>
                                      </button>
                                    );
                                  })}
                                  <span className="duplicate-distance">d={duplicateResults.method === "phash" ? distance : distance.toFixed(4)}</span>
                                  <button type="button" className="result-curation-button" disabled={addingToCuration || !currentRunId}
                                    onClick={() => void addRecordsToCuration([right_index], "duplicate", { [right_index]: distance })}>
                                    {t("Add right image", "右側加入清單")}
                                  </button>
                                  <button
                                    type="button"
                                    className="result-curation-button"
                                    data-testid={`curate-duplicate-${left_index}-${right_index}`}
                                    disabled={addingToCuration || !currentRunId}
                                    onClick={() => void addRecordsToCuration(
                                      [left_index, right_index],
                                      "duplicate",
                                      { [left_index]: distance, [right_index]: distance },
                                    )}
                                  >
                                    {t("Add pair to Curation", "把這組加入策展清單")}
                                  </button>
                                </article>
                              );
                            })}
                          </div>
                          </>
                        ) : <p className="search-tool-note">{t("No duplicate candidates under the current settings.", "目前設定找不到重複候選。")}</p>}
                        {duplicateResults.results.length > 0 && <button type="button" className="search-export-button" data-testid="duplicate-export" onClick={() => void exportDuplicateCandidates()}>{t("Export candidate pairs CSV", "匯出疑似重複配對 CSV")}</button>}
                        {duplicateResults.results.length > 0 && (
                          <div className="duplicate-handoff-controls" data-testid="duplicate-handoff-controls">
                            <label>
                              <input
                                type="checkbox"
                                aria-label={t("Include previously reviewed images", "納入已覆核影像")}
                                checked={duplicateIncludeHandled}
                                onChange={(event) => setDuplicateIncludeHandled(event.target.checked)}
                              />
                              <span>{t("Include previously reviewed images", "納入已覆核影像")}</span>
                            </label>
                            <label>
                              <input
                                type="checkbox"
                                aria-label={t("Record as a new duplicate review round", "記錄為新的查重回合")}
                                checked={duplicateNewRound}
                                onChange={(event) => setDuplicateNewRound(event.target.checked)}
                              />
                              <span>{t("Record as a new round", "記錄為新回合")}</span>
                            </label>
                            {!duplicateNewRound && duplicateRounds.length > 0 && (
                              <label>
                                <span>{t("Round to continue", "要接續的回合")}</span>
                                <select aria-label={t("Duplicate review round to continue", "要接續的查重回合")} value={duplicateRoundId} onChange={(event) => setDuplicateRoundId(event.target.value)}>
                                  {[...duplicateRounds].reverse().map((round) => (
                                    <option key={round.round_id} value={round.round_id}>{round.round_id} · {round.strategy || "—"}</option>
                                  ))}
                                </select>
                              </label>
                            )}
                            <button
                              type="button"
                              data-testid="duplicate-labeling-handoff"
                              onClick={() => void sendDuplicateCandidatesToLabeling()}
                              disabled={duplicateHandoffLoading || busy || (!duplicateNewRound && duplicateRounds.length > 0 && !duplicateRoundId)}
                            >
                              {duplicateHandoffLoading ? t("Preparing review…", "正在準備覆核批次…") : t("Send pairs to Labeling", "將配對送到 Labeling")}
                            </button>
                          </div>
                        )}
                        {duplicateHandoff && (
                          <p className="search-status" data-testid="duplicate-handoff-status" role="status">
                            {t(`Saved ${duplicateHandoff.pair_count} pair(s) with ${duplicateHandoff.sent} unique image(s) to the Labeling inbox · round ${duplicateHandoff.round_id}`,
                              `已送出 ${duplicateHandoff.pair_count} 組配對、${duplicateHandoff.sent} 筆不重複樣本至 Labeling · 回合 ${duplicateHandoff.round_id}`)}
                            {duplicateHandoff.skipped_pairs > 0 && t(` · skipped ${duplicateHandoff.skipped_pairs} pair(s) already handled`, ` · 略過 ${duplicateHandoff.skipped_pairs} 組已處理配對`)}
                            {duplicateHandoff.skipped_handled > 0 && t(` · ${duplicateHandoff.skipped_handled} previously handled image(s) excluded`, ` · 略過 ${duplicateHandoff.skipped_handled} 筆已處理樣本`)}
                          </p>
                        )}
                      </>
                    )}
                  </section>
                </div>
              </section>,
              searchPanelMount,
            )}
            {run.records.length >= 3 && rankingPanelMount && createPortal(
              <section className="ranking-workspace" data-testid="ranking-workspace" aria-label={t("Review ranking", "覆核排序")}>
                <div className="search-workspace-heading">
                  <div><div className="eyebrow">{t("REVIEW CLUES", "覆核線索")}</div><h3>{t("Outlier and label-disagreement ranking", "離群與標籤分歧排序")}</h3></div>
                  <label className="ranking-criterion">
                    <span>{t("Rank by", "排序依據")}</span>
                    <select
                      aria-label={t("Ranking criterion", "排序依據")}
                      data-testid="ranking-criterion"
                      value={rankingMetric}
                      onChange={(event) => setRankingMetric(event.target.value as RankingMetric)}
                    >
                      <option value="outlier">{t("Outlier distance", "離群距離")}</option>
                      <option value="disagreement">{t("Label disagreement", "標籤分歧")}</option>
                    </select>
                  </label>
                </div>
                <p className="ranking-caveat" data-testid="ranking-interpretation">
                  {t("Higher scores suggest samples to review. Verify them against the source image and label.", "分數較高的樣本可優先覆核。請一併查閱來源影像與標註。")}
                </p>
                {rankingError && <div className="search-error" role="alert">{rankingError}</div>}
                {rankingLoading && <div className="search-status" role="status" data-testid="ranking-loading">{t("Calculating ranking…", "正在計算排序…")}</div>}
                {!rankingLoading && rankingResults && (
                  <>
                    <div className="search-status" role="status" data-testid="ranking-status" data-metric={rankingResults.metric}>
                      {t(`${rankingResults.results.length} record(s)`, `${rankingResults.results.length} 筆`)} · {rankingResults.model_id} · k={rankingResults.k} · {t("highest first", "分數由高到低")}
                    </div>
                    {rankingResults.results.length ? (
                      <div className="ranked-results" data-testid="ranked-results">
                        {rankingResults.results.slice(0, rankingVisibleCount).map(({ rank, index, score }) => {
                          const record = run.records[index];
                          if (!record) return null;
                          return (
                            <article
                              className="ranked-result"
                              data-testid="ranked-result"
                              data-rank={rank}
                              data-index={index}
                              key={index}
                            >
                              <button
                                type="button"
                                aria-label={t(`Open rank ${rank}: ${record.filename}`, `開啟第 ${rank} 名 ${record.filename}`)}
                                aria-current={selectedIndex === index && rankedViewerContext ? "true" : undefined}
                                onClick={() => openRankedImage(index)}
                              >
                                <img
                                  src={`/api/v1/runs/${encodeURIComponent(currentRunId || "")}/images/${index}/${recordThumbnailSuffix}`}
                                  alt=""
                                  loading="lazy"
                                />
                                <span className="ranked-result-number">#{rank}</span>
                                <strong title={record.filename}>{record.filename}</strong>
                                <small>{record.label} · {record.split} · {score.toFixed(4)}</small>
                              </button>
                              <button
                                type="button"
                                className="result-curation-button"
                                data-testid={`curate-ranked-${index}`}
                                disabled={addingToCuration || !currentRunId}
                                onClick={() => void addRecordsToCuration([index], rankingResults.metric, { [index]: score })}
                              >
                                {t("Add to Curation", "加入策展清單")}
                              </button>
                            </article>
                          );
                        })}
                      </div>
                    ) : (
                      <p className="search-tool-note">{t("No records match the current class and split filters.", "沒有符合目前類別與分割篩選的資料。")}</p>
                    )}
                    <div className="ranking-actions">
                      {rankingVisibleCount < rankingResults.results.length && (
                        <button type="button" onClick={() => setRankingVisibleCount((count) => count + 24)}>
                          {t(`Show more (${rankingResults.results.length - rankingVisibleCount} remaining)`, `顯示更多（剩 ${rankingResults.results.length - rankingVisibleCount} 筆）`)}
                        </button>
                      )}
                      <button type="button" data-testid="ranking-export" onClick={() => void exportRanking()}>
                        {t("Export ranked CSV", "匯出排序結果 CSV")}
                      </button>
                    </div>
                  </>
                )}
              </section>,
              rankingPanelMount,
            )}
            </>
          ) : null}
        </main>
      </div>
      }
      {pendingCleanlabLeave && <div className="cleanlab-guard-backdrop">
        <section className="cleanlab-guard" role="alertdialog" aria-modal="true" aria-labelledby="app-cleanlab-guard-title">
          <h3 id="app-cleanlab-guard-title">{t("Unsaved decision", "決定尚未儲存")}</h3>
          <p>{t("Keep reviewing this candidate or discard the draft before leaving.", "你可以繼續覆核，或捨棄草稿後離開。")}</p>
          <div>
            <button type="button" className="workspace-secondary" autoFocus onClick={() => setPendingCleanlabLeave(null)}>
              {t("Continue reviewing", "繼續覆核")}
            </button>
            <button type="button" className="primary-action" onClick={() => {
              const action = pendingCleanlabLeave;
              setPendingCleanlabLeave(null);
              if (cleanlabState.current.saving) return;
              updateCleanlabState(false, false);
              action();
            }}>{t("Discard draft", "捨棄草稿")}</button>
          </div>
        </section>
      </div>}
      </div>
    </div>
  );
}

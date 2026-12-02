import {
  lazy,
  Suspense,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import {
  api,
  type EmbeddingPoint,
  type KMeansBlocks,
  type ComparisonObjectPolicy,
  type DiagnosticExplanationInput,
  type DiagnosticExplanationResult,
  type DiagnosticHeadStatus,
  type DiagnosticReference,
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
  type VisualizeUnit,
  type VisualizationRun,
} from "./api";
import SourceImagePreview from "./SourceImagePreview";
import VisualizeStart from "./VisualizeStart";
import VisualizeReviewTools from "./VisualizeReviewTools";
import VisualizeLabelingAction from "./VisualizeLabelingAction";
import { useUiLanguage } from "./UiLanguage";
import CurationJournal from "./CurationJournal";
import WorkspaceNavigation, { isRunReview, RunReviewNavigation, type WorkerStatus, type Workspace } from "./WorkspaceNavigation";
import { disagreementColor, disagreementColorscale, projectionAxis, splitSymbol, visibleDisagreementPairs, visualizeAxisTitles, visualizeClassPalette, visualizeSceneTitles } from "./visualizeChartPresentation";
import { useChartWidth } from "./useChartWidth";
import "./chartParity.css";
const LazyScatterPlot2D = lazy(() => import("./ScatterPlot2D"));
const LazyScatterPlot3D = lazy(() => import("./ScatterPlot3D"));
const LazyCompareDistributions = lazy(() => import("./CompareDistributions"));
const LazyClassSimilarityWorkspace = lazy(() => import("./ClassSimilarityWorkspace"));
const LazyCurationWorkspace = lazy(() => import("./CurationWorkspace"));
const LazyEvaluationWorkspace = lazy(() => import("./EvaluationWorkspace"));
const LazyFalsePositiveCaseWorkspace = lazy(() => import("./FalsePositiveCaseWorkspace"));
const LazyLabelQualityWorkspace = lazy(() => import("./LabelQualityWorkspace"));
const LazyGroupDiffWorkspace = lazy(() => import("./GroupDiffWorkspace"));
const LazyCoverageWorkspace = lazy(() => import("./CoverageWorkspace"));
const LazyAnomalyBankWorkspace = lazy(() => import("./AnomalyBankWorkspace"));
const LazyFewshotSampleBankWorkspace = lazy(() => import("./FewshotSampleBankWorkspace"));
const retainedWorkspaces = new Set<Workspace>(["compare", "coverage", "groupdiff", "anomaly", "fewshot"]);

function WorkspaceLoading({ title }: { title: string }) {
  const { t } = useUiLanguage();
  return <main className="workspace-loading" aria-busy="true">
    <h1>{title}</h1><p role="status">{t("Loading workspace…", "正在載入工具…")}</p>
  </main>;
}

const projectionOptions: { value: ProjectionMethod; label: string; zhLabel?: string }[] = [
  { value: "pca", label: "PCA" },
  { value: "tsne", label: "t-SNE" },
  { value: "umap", label: "UMAP" },
  { value: "lda", label: "LDA (supervised)", zhLabel: "LDA（監督式）" },
  { value: "sumap", label: "Supervised UMAP", zhLabel: "監督式 UMAP" },
];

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
  const [rows, columns] = result.grid;
  return <div
    className="diagnostic-evidence-grid"
    data-testid="diagnostic-evidence-grid"
    role="img"
    aria-label={`${result.method === "gradcam" ? "Signed Grad-CAM" : "DINO attention"} patch evidence, ${rows} by ${columns}`}
    style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}
  >
    {result.display_scores.flatMap((line, row) => line.map((score, column) => {
      const value = Number.isFinite(score) ? Math.max(-1, Math.min(1, score)) : 0;
      return <span
        key={`${row}-${column}`}
        title={`Patch ${row + 1}, ${column + 1}: ${value.toFixed(4)}`}
        style={{ backgroundColor: evidenceGridColor(value, result.score_mode) }}
      />;
    }))}
  </div>;
}

function MainScatterPlot2D({ points, classColors, disagreement, selectedIndices, onToggleSelection, onAddSelection }: {
  points: EmbeddingPoint[];
  classColors: ReadonlyMap<string, string>;
  disagreement?: LabelDisagreementView;
  selectedIndices: number[];
  onToggleSelection: (index: number) => void;
  onAddSelection: (indices: number[]) => void;
}) {
  const { t } = useUiLanguage();
  const [selectionMode, setSelectionMode] = useState<false | "box" | "lasso">(false);
  const [drag, setDrag] = useState<{
    start: { x: number; y: number };
    current: { x: number; y: number };
    path: Array<{ x: number; y: number }>;
  } | null>(null);
  const { ref: plotRef, width } = useChartWidth(720);
  const [keyboardIndex, setKeyboardIndex] = useState<number | null>(null);
  const tabbableIndex = points.some((point) => point.index === keyboardIndex) ? keyboardIndex : points[0]?.index;
  const height = Math.max(310, Math.min(420, Math.round(width * 0.69)));
  const left = 65, right = width - 18, top = 16, bottom = height - 55;
  const xAxis = useMemo(() => projectionAxis(points.map((point) => point.x), width < 450 ? 4 : 6), [points, width]);
  const yAxis = useMemo(() => projectionAxis(points.map((point) => point.y)), [points]);
  const xAt = (value: number) => left + ((value - xAxis.min) / (xAxis.max - xAxis.min)) * (right - left);
  const yAt = (value: number) => bottom - ((value - yAxis.min) / (yAxis.max - yAxis.min)) * (bottom - top);
  const selected = useMemo(() => new Set(selectedIndices), [selectedIndices]);
  const neighborEdges = useMemo(() => disagreement ? visibleDisagreementPairs(points, disagreement.pairs) : [], [points, disagreement]);

  function focusPoint(index: number) {
    plotRef.current?.querySelector<SVGGElement>(`[data-index="${index}"]`)?.focus();
  }

  function onPointKeyDown(event: ReactKeyboardEvent<SVGGElement>, position: number) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onToggleSelection(points[position].index);
      return;
    }
    let next: number;
    switch (event.key) {
      case "ArrowRight":
      case "ArrowDown": next = Math.min(points.length - 1, position + 1); break;
      case "ArrowLeft":
      case "ArrowUp": next = Math.max(0, position - 1); break;
      case "Home": next = 0; break;
      case "End": next = points.length - 1; break;
      default: return;
    }
    event.preventDefault();
    focusPoint(points[next].index);
  }

  function position(event: ReactMouseEvent<SVGSVGElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    return {
      x: (event.clientX - bounds.left) * width / bounds.width,
      y: (event.clientY - bounds.top) * height / bounds.height,
    };
  }

  function selectPoint(event: ReactMouseEvent<SVGSVGElement>) {
    if (selectionMode || !(event.target instanceof SVGElement)) return;
    const target = event.target.closest<SVGGElement>("[data-index]");
    if (!target) return;
    const targetIndex = Number(target.dataset.index);
    if (!event.detail) {
      onToggleSelection(targetIndex);
      return;
    }
    const cursor = position(event);
    let nearestIndex = targetIndex;
    let nearestDistance = Infinity;
    for (const point of points) {
      const distance = Math.hypot(cursor.x - xAt(point.x), cursor.y - yAt(point.y));
      if (distance < nearestDistance || (distance === nearestDistance && point.index === targetIndex)) {
        nearestIndex = point.index;
        nearestDistance = distance;
      }
    }
    focusPoint(nearestIndex);
    onToggleSelection(nearestIndex);
  }

  function startSelection(event: ReactPointerEvent<SVGSVGElement>) {
    if (!selectionMode) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    const point = position(event);
    setDrag({ start: point, current: point, path: [point] });
  }

  function updateSelection(event: ReactPointerEvent<SVGSVGElement>) {
    if (!drag) return;
    const point = position(event);
    setDrag((current) => current ? {
      ...current,
      current: point,
      path: selectionMode === "lasso" ? [...current.path, point] : current.path,
    } : current);
  }

  function finishSelection(event: ReactPointerEvent<SVGSVGElement>) {
    if (!drag || !selectionMode) return;
    const end = position(event);
    const path = selectionMode === "lasso" ? [...drag.path, end] : [];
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
    const picked = points.filter((point) => {
      const x = xAt(point.x);
      const y = yAt(point.y);
      if (selectionMode === "lasso") return path.length >= 3 && insidePolygon(x, y);
      return x >= Math.min(drag.start.x, end.x) && x <= Math.max(drag.start.x, end.x) &&
        y >= Math.min(drag.start.y, end.y) && y <= Math.max(drag.start.y, end.y);
    }).map((point) => point.index);
    if (picked.length) onAddSelection(picked);
    setDrag(null);
  }

  return (
    <div className="plot-frame visualize-plot-frame" data-testid="embedding-plot">
      <div className="selection-mode" role="group" aria-label={t("2D selection mode", "2D 選取模式")}>
        <button type="button" data-testid="embedding-selection-mode-box" aria-pressed={selectionMode === "box"} onClick={() => setSelectionMode((mode) => mode === "box" ? false : "box")}>{t("Box select", "框選")}</button>
        <button type="button" data-testid="embedding-selection-mode-lasso" aria-pressed={selectionMode === "lasso"} onClick={() => setSelectionMode((mode) => mode === "lasso" ? false : "lasso")}>{t("Lasso", "套索")}</button>
      </div>
      <p className="chart-sr-only" id="embedding-plot-keyboard-help">{t("Use the arrow keys to move between points. Press Enter or Space to select one.", "使用方向鍵移動，按 Enter 或空白鍵選取資料點。")}</p>
      <svg
        ref={plotRef}
        className={`scatter visualize-scatter ${selectionMode ? "scatter-selecting" : ""}`}
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        role="group"
        aria-label={t("Image embedding scatter plot", "影像特徵散點圖")}
        aria-describedby="embedding-plot-keyboard-help"
        onClick={selectPoint}
        onPointerDown={startSelection}
        onPointerMove={updateSelection}
        onPointerUp={finishSelection}
        onPointerCancel={() => setDrag(null)}
      >
        <rect x={left} y={top} width={right - left} height={bottom - top} className="visualize-plot-background" />
        {xAxis.ticks.map((tick) => <g key={tick} aria-hidden="true">
          <line x1={xAt(tick)} x2={xAt(tick)} y1={top} y2={bottom} className={tick === 0 ? "visualize-zero-line" : "visualize-grid-line"} />
          <text x={xAt(tick)} y={bottom + 19} textAnchor="middle" className="visualize-tick">{xAxis.format(tick)}</text>
        </g>)}
        {yAxis.ticks.map((tick) => <g key={tick} aria-hidden="true">
          <line x1={left} x2={right} y1={yAt(tick)} y2={yAt(tick)} className={tick === 0 ? "visualize-zero-line" : "visualize-grid-line"} />
          <text x={left - 8} y={yAt(tick) + 4} textAnchor="end" className="visualize-tick">{yAxis.format(tick)}</text>
        </g>)}
        <text x={(left + right) / 2} y={height - 12} textAnchor="middle" className="visualize-axis-title">{visualizeAxisTitles[0]}</text>
        <text x={0} y={0} transform={`translate(15 ${(top + bottom) / 2}) rotate(-90)`} textAnchor="middle" className="visualize-axis-title">{visualizeAxisTitles[1]}</text>
        {neighborEdges.map(([a, b]) => <line key={`${a.index}:${b.index}`} data-testid="visualize-disagreement-pair"
          data-left-index={a.index} data-right-index={b.index} className="visualize-disagreement-edge" aria-hidden="true"
          x1={xAt(a.x)} x2={xAt(b.x)} y1={yAt(a.y)} y2={yAt(b.y)} />)}
        {points.map((point, position) => {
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
              aria-label={`Select ${point.filename}${point.obj_index == null ? "" : `, object ${point.obj_index + 1}`}, ${point.label}, ${point.split}${score === undefined ? "" : `, label disagreement ${score.toFixed(2)}`}`}
              aria-pressed={active}
              data-testid="embedding-point"
              data-index={point.index}
              data-symbol={symbol}
              className={`point ${active ? "point-active" : ""}`}
              transform={`translate(${x} ${y})`}
              onFocus={() => setKeyboardIndex(point.index)}
              onKeyDown={(event) => onPointKeyDown(event, position)}
            >
              <title>{score === undefined ? `${point.filename}\nLabel: ${point.label}\nSplit: ${point.split}\n#${point.index}` : `${point.filename}\n分歧：${score.toFixed(2)}\n#${point.index}`}</title>
              <circle r={9} fill="transparent" className="point-hit-area" />
              {active && <circle r={8.5} className="point-selection-ring" />}
              {shape}
            </g>
          );
        })}
        {drag && selectionMode === "box" && (
          <rect
            className="scatter-selection-box"
            x={Math.min(drag.start.x, drag.current.x)}
            y={Math.min(drag.start.y, drag.current.y)}
            width={Math.abs(drag.current.x - drag.start.x)}
            height={Math.abs(drag.current.y - drag.start.y)}
          />
        )}
        {drag && selectionMode === "lasso" && (
          <polyline className="scatter-selection-lasso" points={drag.path.map((point) => `${point.x},${point.y}`).join(" ")} />
        )}
      </svg>
    </div>
  );
}

function ScatterPlot({ points, classColors, disagreement, selectedIndices, onToggleSelection, onAddSelection, dimension, viewKey, clusterCenters, testIdPrefix }: {
  points: EmbeddingPoint[];
  classColors: ReadonlyMap<string, string>;
  disagreement?: LabelDisagreementView;
  selectedIndices: number[];
  onToggleSelection: (index: number) => void;
  onAddSelection: (indices: number[]) => void;
  dimension: 2 | 3;
  viewKey: string;
  clusterCenters?: KMeansBlocks["centers"];
  testIdPrefix?: string;
}) {
  const { t } = useUiLanguage();
  if (dimension === 3) {
    return (
      <Suspense fallback={<div className="plot-frame plot-loading" role="status">{t("Loading 3D plot…", "正在載入 3D 圖…")}</div>}>
        <LazyScatterPlot3D
          points={points}
          selectedIndices={selectedIndices}
          onToggleSelection={onToggleSelection}
          viewKey={viewKey}
          clusterCenters={clusterCenters}
          axisTitles={visualizeSceneTitles}
          visualizeClassColors={classColors}
          visualizeDisagreement={disagreement}
        />
      </Suspense>
    );
  }
  if (testIdPrefix !== "block") {
    return <MainScatterPlot2D points={points} classColors={classColors} disagreement={disagreement} selectedIndices={selectedIndices} onToggleSelection={onToggleSelection} onAddSelection={onAddSelection} />;
  }
  return (
    <Suspense fallback={<div className="plot-frame plot-loading" role="status">{t("Loading 2D plot…", "正在載入 2D 圖…")}</div>}>
      <LazyScatterPlot2D
        points={points}
        selectedIndices={selectedIndices}
        onToggleSelection={onToggleSelection}
        onAddSelection={onAddSelection}
        viewKey={viewKey}
        testIdPrefix={testIdPrefix}
        classColors={classColors}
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
    mode: "detector", unit: "object", folders: [], folderDraft: "", classNames: "",
    models: [], methods: ["sumap"], predictionFolder: "",
    objectPolicy: { pad: 0.12, target_res: 224, head: "cls" }, umapReference: false,
    classFile: null,
  };
  try {
    const saved = localStorage.getItem(visualizeSetupKey) ?? sessionStorage.getItem(visualizeSetupKey);
    return { ...defaults, ...JSON.parse(saved || "{}") };
  } catch {
    return defaults;
  }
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
  const [activeTool, setActiveTool] = useState<Workspace>("visualize");
  const [feedbackRequest, setFeedbackRequest] = useState(0);
  const [mountedWorkspaces, setMountedWorkspaces] = useState<Set<Workspace>>(() => new Set());
  const groupDiffScrollPosition = useRef(0);
  const [models, setModels] = useState<ModelOption[]>([]);
  const [selectedModelIds, setSelectedModelIds] = useState<string[]>(savedSetup.models);
  const [selectedMethods, setSelectedMethods] = useState<ProjectionMethod[]>(savedSetup.methods);
  const [umapReferenceEnabled, setUmapReferenceEnabled] = useState(savedSetup.umapReference);
  const [umapRebuildRequested, setUmapRebuildRequested] = useState(false);
  const [activeModelId, setActiveModelId] = useState("");
  const [activeMethod, setActiveMethod] = useState<ProjectionMethod>("sumap");
  const [dimension, setDimension] = useState<2 | 3>(2);
  const [folders, setFolders] = useState<string[]>(savedSetup.folders);
  const [folderDraft, setFolderDraft] = useState(savedSetup.folderDraft);
  const [workerStatus, setWorkerStatus] = useState<WorkerStatus>("connecting");
  const [workerAttempt, setWorkerAttempt] = useState(0);
  const connected = workerStatus === "connected";
  const [setupOpen, setSetupOpen] = useState(false);
  const folderPathInput = useRef<HTMLInputElement>(null);
  const modelSetupTitle = useRef<HTMLHeadingElement>(null);
  const visualizeHeading = useRef<HTMLHeadingElement>(null);
  const [loadingModels, setLoadingModels] = useState(true);
  const [busy, setBusy] = useState(false);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [run, setRun] = useState<VisualizationRun | null>(null);
  const [currentRunId, setCurrentRunId] = useState<string | null>(null);
  const [lastRunSetup, setLastRunSetup] = useState<string | null>(null);
  const [plotColorBy, setPlotColorBy] = useState<"class" | "disagreement">("class");
  const [disagreementResponse, setDisagreementResponse] = useState<{ key: string; result: LabelDisagreementView | null } | null>(null);
  const [diagnosticReference, setDiagnosticReference] = useState<DiagnosticReference | null>(null);
  const [diagnosticResolution, setDiagnosticResolution] = useState<224 | 336 | 448>(224);
  const [diagnosticHeadStatus, setDiagnosticHeadStatus] = useState<DiagnosticHeadStatus | null>(null);
  const [diagnosticHeadLoading, setDiagnosticHeadLoading] = useState(false);
  const [diagnosticHeadError, setDiagnosticHeadError] = useState("");
  const [diagnosticMethod, setDiagnosticMethod] = useState<"attention" | "gradcam">("attention");
  const [diagnosticAttentionMethod, setDiagnosticAttentionMethod] = useState<DiagnosticExplanationInput["attention_method"]>("last_layer_head_mean");
  const [diagnosticHeadIndex, setDiagnosticHeadIndex] = useState(0);
  const [diagnosticTargetClass, setDiagnosticTargetClass] = useState("");
  const [diagnosticDisplayMode, setDiagnosticDisplayMode] = useState<"signed" | "positive">("signed");
  const [diagnosticExplanation, setDiagnosticExplanation] = useState<DiagnosticExplanationResult | null>(null);
  const [diagnosticExplanationLoading, setDiagnosticExplanationLoading] = useState(false);
  const [diagnosticExplanationError, setDiagnosticExplanationError] = useState("");
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [selectedIndices, setSelectedIndices] = useState<number[]>([]);
  const [rankedViewerContext, setRankedViewerContext] = useState<number[] | null>(null);
  const [rankingMetric, setRankingMetric] = useState<RankingMetric>("outlier");
  const [rankingResults, setRankingResults] = useState<RankingResult | null>(null);
  const [rankingLoading, setRankingLoading] = useState(false);
  const [rankingError, setRankingError] = useState("");
  const [rankingVisibleCount, setRankingVisibleCount] = useState(24);
  const [showAnnotationOverlay, setShowAnnotationOverlay] = useState(true);
  const [similarChain, setSimilarChain] = useState<number[]>([]);
  const [similarK, setSimilarK] = useState(9);
  const [similarResults, setSimilarResults] = useState<SimilarSearchResult | null>(null);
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
  const [duplicateMethod, setDuplicateMethod] = useState<"phash" | "embedding">("phash");
  const [duplicateCrossSplit, setDuplicateCrossSplit] = useState(false);
  const [duplicateHamming, setDuplicateHamming] = useState(4);
  const [duplicateDistance, setDuplicateDistance] = useState(0.05);
  const [duplicateResults, setDuplicateResults] = useState<DuplicateScanResult | null>(null);
  const [duplicateScanUsed, setDuplicateScanUsed] = useState<DuplicateScanInput | null>(null);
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
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [curationCount, setCurationCount] = useState<number | null>(null);
  const [addingToCuration, setAddingToCuration] = useState(false);
  const [modeUndo, setModeUndo] = useState<(() => void) | null>(null);
  const restoringView = useRef(false);

  useEffect(() => {
    const setup: VisualizeSetup = {
      mode: analysisMode, unit: analysisUnit,
      folders: folders.filter((folder) => !folder.startsWith("@nativeapp-folder:")),
      folderDraft, classNames: classNamesDraft,
      models: selectedModelIds, methods: selectedMethods,
      predictionFolder: predictionFolder.startsWith("@nativeapp-folder:") ? "" : predictionFolder,
      objectPolicy, umapReference: umapReferenceEnabled, classFile,
    };
    try { localStorage.setItem(visualizeSetupKey, JSON.stringify(setup)); } catch { /* storage is optional */ }
  }, [analysisMode, analysisUnit, folders, folderDraft, classNamesDraft, selectedModelIds,
    selectedMethods, predictionFolder, objectPolicy, umapReferenceEnabled, classFile]);

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 6500);
    async function connect() {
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
        const response = await api.models(controller.signal);
        if (!active) return;
        const available = response.items.filter((item) => item.available);
        setModels(available);
        setSelectedModelIds((current) => {
          const stillAvailable = current.filter((id) => available.some((item) => item.model_id === id));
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
    if (!connected) return;
    let active = true;
    api.curationItems().then((response) => {
      if (active) setCurationCount(response.total);
    }).catch(() => {
      if (active) setCurationCount(null);
    });
    return () => { active = false; };
  }, [connected]);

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
    const preferredModel = run.models.includes("dinov2_vitb14") ? "dinov2_vitb14" : run.models[0];
    const availableForModel = run.views.filter((view) => view.model_id === preferredModel);
    const preferredMethod = availableForModel.find((view) => view.method === "sumap") || availableForModel[0];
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
      (splitFilter === "all" || point.split === splitFilter),
    );
  }, [currentView, labelFilter, splitFilter]);
  const labels = useMemo(() => [...new Set(run?.records.map((record) => record.label) || [])].sort(), [run]);
  const plotClassColors = useMemo(() => new Map(labels.map((label, index) => [label, visualizeClassPalette[index % visualizeClassPalette.length]])), [labels]);
  const canShowDisagreement = Boolean(currentRunId && activeModelId && (run?.records.length ?? 0) >= 3 && labels.length > 1);
  const disagreementKey = currentRunId && activeModelId ? `${currentRunId}:${activeModelId}` : null;
  const useDisagreement = canShowDisagreement && plotColorBy === "disagreement";
  const currentDisagreement = disagreementResponse?.key === disagreementKey ? disagreementResponse : null;
  const disagreement = useDisagreement ? currentDisagreement?.result ?? undefined : undefined;
  const splits = useMemo(() => [...new Set(run?.records.map((record) => record.split) || [])].sort(), [run]);
  const selectedRecord = selectedIndex === null ? null : run?.records[selectedIndex] || null;
  const viewerIndices = rankedViewerContext ?? selectedIndices;
  const selectedViewPosition = selectedIndex === null ? -1 : viewerIndices.indexOf(selectedIndex);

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
    if (activeTool !== "diagnostics" || !diagnosticReference) return;
    let active = true;
    api.diagnosticReference(diagnosticReference.context_id, currentRunId)
      .then((latest) => active && setDiagnosticReference(latest))
      .catch(() => active && setDiagnosticReference((current) => current ? {
        ...current,
        status: "stale",
        reason: "The source could not be verified; diagnostics remain blocked.",
      } : current));
    return () => { active = false; };
  }, [activeTool, diagnosticReference?.context_id, currentRunId]);

  useEffect(() => {
    if (activeTool !== "diagnostics" || !diagnosticReference) return;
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
    diagnosticReference?.context_id,
    diagnosticReference?.status,
    currentRunId,
    diagnosticResolution,
  ]);
  const usesKMeansBlocks = run !== null;
  const canSearchSimilar = Boolean(run && run.records.length > 1);
  const availableDuplicateMethod = run?.unit === "object" ? "embedding" : duplicateMethod;
  const similarQueryIndex = similarChain[similarChain.length - 1] ?? null;
  const canSearchText = Boolean(
    run?.mode === "classifier" && run.unit === "image" && activeModelId.startsWith("chinese-clip"),
  );

  useEffect(() => {
    textRequest.current += 1;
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
    setRankingResults(null);
    setRankingError("");
    setRankingLoading(false);
    setRankingVisibleCount(24);
    setRankedViewerContext(null);
  }, [currentRunId]);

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
    if (!runId || !run || run.records.length < 3 || !activeModelId) {
      setRankingResults(null);
      setRankingError("");
      setRankingLoading(false);
      return () => { rankingRequest.current += 1; };
    }

    setRankingResults(null);
    setRankingError("");
    setRankingLoading(true);
    api.rankings(runId, {
      model_id: activeModelId,
      metric: rankingMetric,
      label_filter: labelFilter === "all" ? undefined : labelFilter,
      split_filter: splitFilter === "all" ? undefined : splitFilter,
    }).then((result) => {
      if (rankingRequest.current !== requestId) return;
      setRankingResults(result);
      setRankingVisibleCount(24);
    }).catch((reason: unknown) => {
      if (rankingRequest.current !== requestId) return;
      setRankingError(reason instanceof Error ? reason.message : "Could not rank this run.");
    }).finally(() => {
      if (rankingRequest.current === requestId) setRankingLoading(false);
    });
    return () => { rankingRequest.current += 1; };
  }, [currentRunId, run?.records.length, activeModelId, rankingMetric, labelFilter, splitFilter]);

  useEffect(() => {
    const requestId = ++similarRequest.current;
    const runId = currentRunId;
    if (!similarChain.length || !runId || !canSearchSimilar || similarQueryIndex === null) {
      setSimilarResults(null);
      setSimilarLoading(false);
      setSimilarError("");
      return () => { similarRequest.current += 1; };
    }

    setSimilarResults(null);
    setSimilarError("");
    setSimilarLoading(true);
    api.similarImages(runId, {
      model_id: activeModelId,
      query_index: similarQueryIndex,
      k: similarK,
    }).then((result) => {
      if (similarRequest.current === requestId) setSimilarResults(result);
    }).catch((reason: unknown) => {
      if (similarRequest.current !== requestId) return;
      setSimilarError(reason instanceof Error ? reason.message : "Could not find similar images.");
    }).finally(() => {
      if (similarRequest.current === requestId) setSimilarLoading(false);
    });
    return () => { similarRequest.current += 1; };
  }, [currentRunId, canSearchSimilar, similarChain.length, similarQueryIndex, activeModelId, similarK]);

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
  ]);

  function toggleSelection(index: number) {
    setRankedViewerContext(null);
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
    setSelectedIndices((current) => [...new Set([...current, ...additions])]);
    setSelectedIndex(additions[additions.length - 1]);
  }

  function clearSelection() {
    setRankedViewerContext(null);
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
      setNotice(`Added ${result.added} item(s) to curation; skipped ${result.skipped} duplicate(s).`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not add the selected images to curation.");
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
    setSimilarK(Math.min(9, Math.max(1, (run?.records.length || 1) - 1)));
    setSelectedIndex(index);
    setSimilarChain([index]);
    setSimilarResults(null);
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
    setSimilarResults(null);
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

  async function searchByText(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const runId = currentRunId;
    const query = textQuery.trim();
    if (!runId || !query || !canSearchText) return;
    const requestId = ++textRequest.current;
    setTextResults(null);
    setTextSearchInput(null);
    setTextError("");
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
    if (!runId || !duplicateResults || !duplicateScanUsed) return;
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
    if (!runId || !duplicateResults?.results.length || !duplicateScanUsed) return;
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
    const invalid = t("Choose a classes.txt file with 1 to 256 names.", "請選擇包含 1 至 256 個類別名稱的 classes.txt。");
    try {
      if (file.size > 64 * 1024) throw new Error(invalid);
      const names = (await file.text()).split(/\r?\n/).map((name) => name.trim()).filter(Boolean);
      if (!names.length || names.length > 256) throw new Error(invalid);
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
        throw new Error("Object policy tuning is taking too long. Cancel it and retry with a smaller dataset.");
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

  async function cancelObjectPolicyAutotune() {
    if (!objectPolicyJob?.job_id) return;
    try {
      await api.cancel(objectPolicyJob.job_id);
      setObjectPolicyJob((current) => current
        ? { ...current, state: "cancelling", message: "Cancellation requested" }
        : current);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not cancel object policy tuning.");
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
      const chosen = api.acceptFolderSelection(await window.cimHost.chooseFile());
      chosen.forEach((path) => addFolder(path));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("The folder picker failed.", "無法開啟資料夾選擇視窗。"));
    }
  }

  async function choosePredictionFolder() {
    if (!window.cimHost?.chooseFile) return;
    try {
      const paths = api.acceptFolderSelection(await window.cimHost.chooseFile());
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
    setSelectedMethods((current) =>
      current.includes(method) ? current.filter((item) => item !== method) : [...current, method],
    );
  }

  function changeAnalysisMode(mode: "classifier" | "detector") {
    if (mode === analysisMode) return;
    setModeUndo(() => () => {
      setAnalysisMode(analysisMode);
      setAnalysisUnit(analysisUnit);
      setFolders(folders);
      setFolderDraft(folderDraft);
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
      setModeUndo(null);
    });
    setAnalysisMode(mode);
    setAnalysisUnit(mode === "detector" ? "object" : "image");
    setUmapReferenceEnabled(false);
    setUmapRebuildRequested(false);
    setFolders([]);
    setFolderDraft("");
    setClassNamesDraft("");
    clearDisplayedRun();
    setError("");
    setNotice(t("The analysis mode changed. You can restore the previous setup and results.", "已切換分析模式，可復原先前的設定和結果。"));
  }

  function clearDisplayedRun() {
    setRun(null);
    setCurrentRunId(null);
    setLastRunSetup(null);
    setJob(null);
    resetResultViewport();
  }

  function resetResultViewport() {
    closeSimilarSearch();
    clearSelection();
    setSelectedBlock(null);
    setBlockData(null);
    setLabelFilter("all");
    setSplitFilter("all");
    setDimension(2);
  }

  async function runAnalysis() {
    const selectedFolders = [...folders];
    const draft = folderDraft.trim();
    if (draft && !selectedFolders.includes(draft)) selectedFolders.push(draft);
    if (!selectedFolders.length) {
      setError(t("Choose at least one image folder.", "請至少選擇一個影像資料夾。"));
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
    );
  }

  async function runDemoAnalysis() {
    await executeVisualization(api.createVisualizeDemo, true);
  }

  async function executeVisualization(createJob: () => Promise<{ job_id: string }>, demo = false) {
    setError("");
    setNotice("");
    setBusy(true);
    setJob(null);
    try {
      const created = await createJob();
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
      if (!latest || !["completed", "failed", "cancelled"].includes(latest.state)) {
        throw new Error("The analysis is taking too long. Cancel it and retry with a smaller dataset.");
      }
      if (latest.state === "failed") throw new Error(latest.error?.message || "The analysis failed.");
      if (latest.state === "cancelled") {
        setNotice(t("Analysis cancelled. You can update the selection and run it again.", "分析已取消。可調整設定後重新執行。"));
        return;
      }
      if (!latest.run_id) throw new Error("The worker completed without returning a run result.");
      const result = await api.run(latest.run_id);
      resetResultViewport();
      setRun(result);
      setCurrentRunId(latest.run_id);
      setLastRunSetup(currentSetup);
      setModeUndo(null);
      if (window.matchMedia("(max-width: 640px)").matches) {
        setSetupOpen(false);
        requestAnimationFrame(() => visualizeHeading.current?.focus());
      }
      setPlotColorBy("class");
      setDisagreementResponse(null);
      if (umapReferenceEnabled && result.umap_reference?.enabled) setUmapRebuildRequested(false);
      const demoNotice = demo ? t("The detector sample is ready. Your own analysis setup is still available.", "偵測範例已完成。原先的分析設定已保留。") : "";
      setNotice([demoNotice, ...result.warnings].filter(Boolean).join(" "));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The analysis failed.");
    } finally {
      setBusy(false);
    }
  }

  async function openDiagnosticsReference(recordIndex: number) {
    if (!currentRunId || !run || !activeModelId) return;
    setError("");
    try {
      const reference = await api.createDiagnosticReference(currentRunId, recordIndex, activeModelId);
      setDiagnosticReference(reference);
      setDiagnosticResolution(224);
      setDiagnosticHeadStatus(null);
      setDiagnosticHeadError("");
      setDiagnosticExplanation(null);
      setDiagnosticExplanationError("");
      setActiveTool("diagnostics");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not create the diagnostics reference.");
    }
  }

  async function recheckDiagnosticsReference() {
    if (!diagnosticReference) return;
    setDiagnosticHeadStatus(null);
    try {
      const latest = await api.diagnosticReference(diagnosticReference.context_id, currentRunId);
      setDiagnosticReference(latest);
    } catch {
      setDiagnosticReference((current) => current ? {
        ...current,
        status: "stale",
        reason: "The source could not be verified; diagnostics remain blocked.",
      } : current);
    }
  }

  async function buildDiagnosticHead() {
    if (!diagnosticReference || !currentRunId || currentRunId !== diagnosticReference.run_id) return;
    setDiagnosticHeadLoading(true);
    setDiagnosticHeadError("");
    setDiagnosticHeadStatus(null);
    try {
      const status = await api.buildDiagnosticHead(
        diagnosticReference.context_id,
        diagnosticResolution,
        currentRunId,
      );
      setDiagnosticHeadStatus(status);
      setDiagnosticExplanation(null);
      setDiagnosticExplanationError("");
    } catch (reason) {
      setDiagnosticHeadError(reason instanceof Error ? reason.message : "The classifier head could not be prepared.");
      setDiagnosticHeadStatus({
        status: "not_ready",
        resolution: diagnosticResolution,
        reason: "No matching head was saved; you can retry this action.",
      });
    } finally {
      setDiagnosticHeadLoading(false);
    }
  }

  async function runDiagnosticExplanation() {
    if (!diagnosticReference || !currentRunId || currentRunId !== diagnosticReference.run_id) return;
    if (diagnosticHeadStatus?.status !== "ready") return;
    setDiagnosticExplanationLoading(true);
    setDiagnosticExplanationError("");
    setDiagnosticExplanation(null);
    try {
      const input: DiagnosticExplanationInput = {
        current_run_id: currentRunId,
        resolution: diagnosticResolution,
        method: diagnosticMethod,
        attention_method: diagnosticAttentionMethod,
        head_index: diagnosticAttentionMethod === "single_head" ? diagnosticHeadIndex : null,
        target_class: diagnosticMethod === "gradcam" && diagnosticTargetClass ? diagnosticTargetClass : null,
        display_mode: diagnosticDisplayMode,
      };
      setDiagnosticExplanation(await api.createDiagnosticExplanation(diagnosticReference.context_id, input));
    } catch (reason) {
      setDiagnosticExplanationError(reason instanceof Error ? reason.message : "The explanation could not be generated.");
    } finally {
      setDiagnosticExplanationLoading(false);
    }
  }

  function downloadDiagnosticJson() {
    if (!diagnosticExplanation) return;
    const metadata = Object.fromEntries(
      Object.entries(diagnosticExplanation).filter(([key]) =>
        key !== "model_input_png_base64" && key !== "overlay_png_base64",
      ),
    );
    const blob = new Blob([JSON.stringify(metadata, null, 2)], { type: "application/json" });
    const objectUrl = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = "diagnostic-evidence.json";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 0);
  }

  async function cancelAnalysis() {
    if (!job?.job_id) return;
    try {
      await api.cancel(job.job_id);
      setJob((current) => current ? { ...current, state: "cancelling", message: "Cancellation requested" } : current);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not cancel the analysis.");
    }
  }

  function selectActiveModel(value: string) {
    setActiveModelId(value);
    const available = run?.views.filter((view) => view.model_id === value) || [];
    if (!available.some((view) => view.method === activeMethod) && available[0]) {
      setActiveMethod(available[0].method);
    }
  }

  function navigateTo(tool: Workspace, section?: "feedback") {
    if (activeTool === "groupdiff" && tool !== "groupdiff") groupDiffScrollPosition.current = window.scrollY;
    if (section === "feedback") setFeedbackRequest((current) => current + 1);
    else setFeedbackRequest(0);
    if (retainedWorkspaces.has(tool)) {
      setMountedWorkspaces((current) => current.has(tool) ? current : new Set([...current, tool]));
    }
    setActiveTool(tool);
  }

  useEffect(() => {
    if (activeTool !== "groupdiff") return;
    const frame = window.requestAnimationFrame(() => window.scrollTo(0, groupDiffScrollPosition.current));
    return () => window.cancelAnimationFrame(frame);
  }, [activeTool]);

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
  const selectedImageUrl = selectedRecord && run && currentRunId
    ? `/api/v1/runs/${encodeURIComponent(currentRunId)}/images/${selectedRecord.index}${run.mode === "detector" && run.unit === "image" && showAnnotationOverlay ? "/overlay" : ""}`
    : "";
  const filteredSelectionCount = useMemo(() => {
    if (!selectedIndices.length) return 0;
    const visible = new Set(currentRecords.map(({ index }) => index));
    return selectedIndices.filter((index) => !visible.has(index)).length;
  }, [selectedIndices, currentRecords]);
  const displayingPreviousRun = Boolean(run && job?.run_id !== currentRunId);
  const setupChanged = Boolean(run && lastRunSetup && currentSetup !== lastRunSetup);
  const runRequirement = workerStatus === "connecting" ? t("Waiting for the local worker.", "等待本機運算服務連線。")
    : workerStatus === "offline" ? t("Start the LV local worker, then select Retry in the header.", "請啟動 LV 本機服務，再按上方的「重試」。")
    : workerStatus === "incompatible" ? t("Start the worker that came with this version of LV, then retry.", "請啟動與此版本相符的 LV 服務後重試。")
    : !models.length ? t("A local feature model is required.", "請先安裝本機特徵模型。")
    : !hasFolders ? t("Add at least one image folder.", "請先加入至少一個影像資料夾。")
    : !selectedModelIds.length ? t("Select a feature model.", "請選擇特徵模型。")
    : !selectedMethods.length ? t("Select a projection method.", "請選擇投影方法。")
    : "";

  return (
    <div className="app-shell">
      <a className="workspace-skip" href="#lv-workspace-content">{t("Skip to workspace", "跳到工作區")}</a>
      <WorkspaceNavigation active={activeTool} curationCount={curationCount} workerStatus={workerStatus}
        onNavigate={navigateTo} onRetry={retryWorker} onOpenFeedback={() => navigateTo("curation", "feedback")} />
      <div id="lv-workspace-content" className="workspace-content" tabIndex={-1}>
      {isRunReview(activeTool) && (
        <div className="workspace-review-strip">
          <RunReviewNavigation active={activeTool} canReview={canReviewRun} hasDiagnostics={hasDiagnostics} onNavigate={navigateTo} />
        </div>
      )}

      {mountedWorkspaces.has("coverage") && (
        <div className="coverage-layer" hidden={activeTool !== "coverage"}>
          <Suspense fallback={<WorkspaceLoading title={t("Coverage", "完整度熱力圖")} />}>
            <LazyCoverageWorkspace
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
            <LazyFewshotSampleBankWorkspace models={models} connected={connected} />
          </Suspense>
        </div>
      )}

      {mountedWorkspaces.has("anomaly") && (
        <div hidden={activeTool !== "anomaly"}>
          <Suspense fallback={<WorkspaceLoading title={t("Anomaly detection", "瑕疵偵測")} />}>
            <LazyAnomalyBankWorkspace models={models} connected={connected} onCurationCountChange={setCurationCount}
              onOpenPatchPredictions={(folder, scoredFolders: string[] = []) => {
                changeAnalysisMode("detector");
                setPredictionFolder(folder);
                if (scoredFolders.length) {
                  setFolders(scoredFolders);
                  setFolderDraft("");
                }
                navigateTo("visualize");
                setSetupOpen(true);
                window.requestAnimationFrame(() => document.getElementById("prediction-folder")?.focus());
              }} />
          </Suspense>
        </div>
      )}

      {activeTool === "diagnostics" ? (
        <main className="diagnostics-workspace" aria-labelledby="diagnostics-title">
          <section className="diagnostics-card">
            <div className="eyebrow">{t("MODEL DIAGNOSTICS", "模型診斷")}</div>
            <h1 id="diagnostics-title">{t("Diagnostics reference", "診斷來源")}</h1>
            {diagnosticReference ? <>
              <div
                className={`diagnostic-reference-status diagnostic-status-${diagnosticReference.status}`}
                data-testid="diagnostic-reference-status"
                role={diagnosticReference.status === "current" ? "status" : "alert"}
                aria-live="polite"
              >
                {t("Context", "分析背景")} {diagnosticReference.status}: {diagnosticReference.reason}
              </div>
              <dl className="diagnostic-reference-details">
                <div><dt>{t("Image", "影像")}</dt><dd data-testid="diagnostic-reference-image">{diagnosticReference.filename}</dd></div>
                <div><dt>{t("Label / split", "類別／資料分割")}</dt><dd>{diagnosticReference.label || "—"} / {diagnosticReference.split || "—"}</dd></div>
                <div><dt>{t("Model", "模型")}</dt><dd>{diagnosticReference.model_id}</dd></div>
                <div><dt>{t("Visualize run", "資料探索分析")}</dt><dd data-testid="diagnostic-reference-run">{diagnosticReference.run_id}</dd></div>
                <div><dt>{t("Source SHA-256", "來源 SHA-256")}</dt><dd data-testid="diagnostic-reference-hash">{diagnosticReference.source_sha256 || "Unavailable"}</dd></div>
                {diagnosticReference.object_index !== null && <div><dt>{t("Object", "物件")}</dt><dd>{diagnosticReference.object_index + 1}</dd></div>}
              </dl>
              <p className="diagnostics-no-auto-inference" data-testid="diagnostics-no-auto-inference">Opening this page only checks the selected source reference. It does not start model inference.</p>
              <section className="diagnostic-head-panel" aria-labelledby="diagnostic-head-title">
                <h2 id="diagnostic-head-title">{t("Classifier head", "分類頭")}</h2>
                <label htmlFor="diagnostic-resolution">{t("Analysis resolution", "分析解析度")}</label>
                <select
                  id="diagnostic-resolution"
                  data-testid="diagnostic-resolution"
                  value={diagnosticResolution}
                  onChange={(event) => {
                    setDiagnosticResolution(Number(event.target.value) as 224 | 336 | 448);
                    setDiagnosticHeadStatus(null);
                    setDiagnosticHeadError("");
                  }}
                >
                  <option value={224}>224×224 · 16×16 patches</option>
                  <option value={336}>336×336 · 24×24 patches</option>
                  <option value={448}>448×448 · 32×32 patches</option>
                </select>
                {diagnosticHeadStatus && <div
                  className={`diagnostic-head-status diagnostic-status-${diagnosticHeadStatus.status === "ready" ? "current" : diagnosticHeadStatus.status === "not_ready" ? "stale" : diagnosticHeadStatus.status}`}
                  data-testid="diagnostic-head-status"
                  role={diagnosticHeadStatus.status === "ready" || diagnosticHeadStatus.status === "not_ready" ? "status" : "alert"}
                  aria-live="polite"
                >
                  {diagnosticHeadStatus.status === "ready"
                    ? `Head ready: ${diagnosticHeadStatus.resolution}×${diagnosticHeadStatus.resolution} · ${diagnosticHeadStatus.training_samples} records · ${diagnosticHeadStatus.classes?.join(", ") || "no classes"}${diagnosticHeadStatus.reused ? " · reused" : ""}`
                    : diagnosticHeadStatus.status === "not_ready"
                      ? `Head not prepared: ${diagnosticHeadStatus.reason}`
                      : `Head ${diagnosticHeadStatus.status}: ${diagnosticHeadStatus.reason}`}
                </div>}
                {diagnosticHeadError && <div className="alert alert-error" role="alert">{diagnosticHeadError}</div>}
                <button
                  type="button"
                  className="secondary-action diagnostic-head-build"
                  data-testid="diagnostic-head-build"
                  disabled={diagnosticHeadLoading || diagnosticHeadStatus?.status !== "not_ready" || diagnosticReference.status !== "current" || currentRunId !== diagnosticReference.run_id}
                  onClick={buildDiagnosticHead}
                >
                  {diagnosticHeadLoading
                    ? `Preparing ${diagnosticResolution}×${diagnosticResolution} head…`
                    : diagnosticHeadStatus?.status === "ready"
                      ? `Head ready for ${diagnosticResolution}×${diagnosticResolution}`
                      : `Build ${diagnosticResolution}×${diagnosticResolution} classifier head`}
                </button>
                <p className="field-note">A head is created only after this button is pressed. Heads are tied to this Visualize run, model, unit, pooling, and exact resolution; no other resolution is substituted.</p>
              </section>
              <section className="diagnostic-explanation-panel" aria-labelledby="diagnostic-explanation-title">
                <h2 id="diagnostic-explanation-title">{t("Run classification evidence", "執行分類歸因")}</h2>
                <p className="field-note">Inference runs only when you press the button. Patch evidence is coarse and does not represent a defect mask or pixel-accurate localization.</p>
                <div className="diagnostic-explanation-controls">
                  <label>
                    {t("Evidence method", "歸因方法")}
                    <select
                      data-testid="diagnostic-method"
                      value={diagnosticMethod}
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
                    <label>
                      {t("Attention recipe", "Attention 設定")}
                      <select
                        data-testid="diagnostic-attention-method"
                        value={diagnosticAttentionMethod}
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
                        max={63}
                        value={diagnosticHeadIndex}
                        onChange={(event) => setDiagnosticHeadIndex(Math.max(0, Number(event.target.value) || 0))}
                      />
                    </label>}
                  </> : <>
                    <label>
                      {t("Target class", "目標類別")}
                      <select
                        data-testid="diagnostic-target-class"
                        value={diagnosticTargetClass}
                        onChange={(event) => {
                          setDiagnosticTargetClass(event.target.value);
                          setDiagnosticExplanation(null);
                        }}
                      >
                        <option value="">{t("Actual top-1 (automatic)", "實際最高分的類別（自動）")}</option>
                        {(diagnosticHeadStatus?.classes || []).map((name) => <option key={name} value={name}>{name}</option>)}
                      </select>
                    </label>
                    <label>
                      {t("Evidence view", "歸因呈現")}
                      <select
                        data-testid="diagnostic-display-mode"
                        value={diagnosticDisplayMode}
                        onChange={(event) => {
                          setDiagnosticDisplayMode(event.target.value as "signed" | "positive");
                          setDiagnosticExplanation(null);
                        }}
                      >
                        <option value="signed">{t("Signed: supports target / reference", "帶方向：支持目標／對照類別")}</option>
                        <option value="positive">{t("Positive target evidence only", "只看支持目標類別的證據")}</option>
                      </select>
                    </label>
                  </>}
                </div>
                {diagnosticExplanationError && <div className="alert alert-error" data-testid="diagnostic-explanation-error" role="alert">{diagnosticExplanationError}</div>}
                <button
                  type="button"
                  className="secondary-action diagnostic-explain-run"
                  data-testid="diagnostic-explain-run"
                  disabled={diagnosticExplanationLoading || diagnosticHeadStatus?.status !== "ready" || diagnosticReference.status !== "current" || currentRunId !== diagnosticReference.run_id}
                  onClick={runDiagnosticExplanation}
                >
                  {diagnosticExplanationLoading ? "Running explanation…" : "Run explanation"}
                </button>
                {diagnosticExplanation && <div className="diagnostic-explanation-result" data-testid="diagnostic-explanation-result">
                  <div className="diagnostic-explanation-summary">
                    <div>
                      <span className="eyebrow">{t("CLASSIFICATION", "分類結果")}</span>
                      <strong data-testid="diagnostic-predicted-class">{diagnosticExplanation.predicted_class}</strong>
                      <small>{(diagnosticExplanation.predicted_probability * 100).toFixed(1)}% top-1 confidence · {diagnosticExplanation.resolution}×{diagnosticExplanation.resolution} · {diagnosticExplanation.scope}</small>
                    </div>
                    {diagnosticExplanation.method === "gradcam" && <div>
                      <span className="eyebrow">{t("TARGET / REFERENCE", "目標／對照")}</span>
                      <strong data-testid="diagnostic-target-result">{diagnosticExplanation.target_class} / {diagnosticExplanation.reference_class}</strong>
                      <small>{diagnosticExplanation.is_predicted_target ? "Target matches actual top-1" : "Counterfactual target hypothesis"} · margin {diagnosticExplanation.target_score?.toFixed(4)}</small>
                    </div>}
                  </div>
                  <div className="diagnostic-export-actions">
                    <a
                      className="secondary-action"
                      data-testid="diagnostic-download-png"
                      href={`data:image/png;base64,${diagnosticExplanation.overlay_png_base64}`}
                      download="diagnostic-overlay.png"
                    >{t("Download overlay PNG", "下載疊圖 PNG")}</a>
                    <button
                      type="button"
                      className="secondary-action"
                      data-testid="diagnostic-download-json"
                      onClick={downloadDiagnosticJson}
                    >{t("Download evidence JSON", "下載證據 JSON")}</button>
                  </div>
                  <div className="diagnostic-evidence-layout">
                    <figure className="diagnostic-source-preview">
                      <img
                        src={`/api/v1/runs/${encodeURIComponent(diagnosticExplanation.run_id)}/images/${diagnosticExplanation.record_index}`}
                        alt={diagnosticReference.filename}
                      />
                      <figcaption>{t("Selected source image", "所選來源影像")}</figcaption>
                    </figure>
                    <figure className="diagnostic-source-preview">
                      <img
                        data-testid="diagnostic-model-input-image"
                        src={`data:image/png;base64,${diagnosticExplanation.model_input_png_base64}`}
                        alt={`Preprocessed ${diagnosticExplanation.scope} model input`}
                      />
                      <figcaption>{t("Exact preprocessed model input", "實際送入模型的影像")}</figcaption>
                    </figure>
                    <figure className="diagnostic-source-preview">
                      <img
                        data-testid="diagnostic-overlay-image"
                        src={`data:image/png;base64,${diagnosticExplanation.overlay_png_base64}`}
                        alt={`${diagnosticExplanation.method} evidence overlay`}
                      />
                      <figcaption>{diagnosticExplanation.method === "gradcam" && diagnosticExplanation.score_mode === "signed"
                        ? "Signed evidence: blue lowers target–reference margin, white is neutral, red raises it; not a segmentation mask"
                        : "Patch evidence overlay · not a segmentation mask"}</figcaption>
                    </figure>
                  </div>
                  <div className="diagnostic-grid-panel">
                    <div className="diagnostic-grid-heading">
                      <strong>{diagnosticExplanation.method === "gradcam" ? "Grad-CAM patch evidence" : "DINO Attention patch map"}</strong>
                      <span>{diagnosticExplanation.grid[0]}×{diagnosticExplanation.grid[1]} patches · {diagnosticExplanation.score_mode}</span>
                    </div>
                    <DiagnosticEvidenceGrid result={diagnosticExplanation} />
                    <p className="field-note">{diagnosticExplanation.warning}</p>
                  </div>
                  <ul className="diagnostic-class-probabilities" aria-label={t("Class probabilities", "各類別機率")}>
                    {diagnosticExplanation.class_probabilities.map((item) => <li key={item.class_name}>
                      <span>{item.class_name}</span><strong>{(item.probability * 100).toFixed(1)}%</strong>
                    </li>)}
                  </ul>
                  {diagnosticExplanation.faithfulness && <p className="diagnostic-faithfulness" data-testid="diagnostic-faithfulness">
                    {t("Occlusion faithfulness:", "遮罩驗證")} {String(diagnosticExplanation.faithfulness.status || "not available")}.
                  </p>}
                  <details className="diagnostic-warnings">
                    <summary>{t("Interpretation notes", "判讀說明")}</summary>
                    <ul>{diagnosticExplanation.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
                  </details>
                </div>}
              </section>
              <div className="diagnostics-actions">
                <button type="button" className="secondary-action" data-testid="diagnostic-recheck" onClick={recheckDiagnosticsReference}>{t("Check source again", "重新確認來源")}</button>
                <button type="button" className="secondary-action" onClick={() => setActiveTool("visualize")}>{t("Return to Visualize", "回到資料探索")}</button>
              </div>
            </> : <p>{t("Select a Visualize record to create a diagnostics reference.", "請在資料探索選一筆資料，建立診斷來源。")}</p>}
          </section>
        </main>
      ) : activeTool === "false_positive" ? (
        <Suspense fallback={<WorkspaceLoading title={t("False positive cases", "誤逮案件")} />}><LazyFalsePositiveCaseWorkspace /></Suspense>
      ) : activeTool === "label_quality" && run && currentRunId ? (
        <Suspense fallback={<WorkspaceLoading title={t("Label quality", "標錯偵測／類別混淆")} />}>
          <LazyLabelQualityWorkspace
            key={`${currentRunId}-${activeModelId}`}
            runId={currentRunId}
            modelId={activeModelId}
            unit={run.unit}
            records={run.records}
            onReturn={() => setActiveTool("visualize")}
            onOpenRecord={(index) => {
              setActiveTool("visualize");
              setSelectedIndex(index);
              setSelectedIndices((current) => current.includes(index) ? current : [...current, index]);
            }}
            onAddSelection={addSelection}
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
            onReturn={() => setActiveTool("visualize")}
            onOpenRecord={(index) => {
              setActiveTool("visualize");
              setSelectedIndex(index);
              setSelectedIndices((current) => current.includes(index) ? current : [...current, index]);
            }}
            onAddSelection={addSelection}
          />
        </Suspense>
      ) : activeTool === "evaluation" ? (
        <Suspense fallback={<WorkspaceLoading title={t("Evaluate predictions", "預測評估")} />}><LazyEvaluationWorkspace /></Suspense>
      ) : activeTool === "curation" ? (
        <Suspense fallback={<WorkspaceLoading title={t("Curation", "策展與匯出")} />}>
          <LazyCurationWorkspace onCountChange={setCurationCount} currentRunId={currentRunId} onRunUpdated={setRun}
            feedbackRequest={feedbackRequest}
            onOpenVisualize={() => navigateTo("visualize")} />
        </Suspense>
      ) : retainedWorkspaces.has(activeTool) ? null : <div className={`workspace visualize-workspace${setupOpen ? " visualize-setup-open" : ""}`}>
        <div className="visualize-mobile-setup">
          <button type="button" className="workspace-secondary" aria-controls="visualize-setup" aria-expanded={setupOpen}
            onClick={() => setSetupOpen(!setupOpen)}>{setupOpen ? t("Hide run setup", "收起分析設定") : t("Show run setup", "展開分析設定")}</button>
        </div>
        <aside className="control-panel" id="visualize-setup" aria-labelledby="run-setup-title">
          <h2 className="visualize-setup-title" id="run-setup-title">{t("Run setup", "分析設定")}</h2>
          <p className="intro">{t("Choose what to analyze and how to map it.", "設定資料來源、分析層級、模型與投影。")}</p>

          <section className="control-section">
            <div className="section-heading"><span className="step-number" aria-hidden="true">1</span><h3>{t("Analysis mode", "分析模式")}</h3></div>
            <label className="field-label" htmlFor="analysis-mode">{t("Visualize dataset type", "資料類型")}</label>
            <select
              id="analysis-mode"
              data-testid="analysis-mode"
              aria-label={t("Analysis mode", "分析模式")}
              value={analysisMode}
              onChange={(event) => changeAnalysisMode(event.target.value as "classifier" | "detector")}
              disabled={busy || objectPolicyTuning}
            >
              <option value="classifier">{t("Image Classifier", "影像分類")}</option>
              <option value="detector">{t("Object Detector (whole image)", "物件偵測")}</option>
            </select>
            {analysisMode === "detector" && (
              <>
                <label className="field-label field-label-spaced" htmlFor="detector-unit">{t("Detection unit", "分析單位")}</label>
                <select
                  id="detector-unit"
                  data-testid="detector-unit"
                  aria-label={t("Detection unit", "分析單位")}
                  value={analysisUnit}
                  onChange={(event) => {
                    const value = event.target.value as VisualizeUnit;
                    setAnalysisUnit(value);
                    if (value === "object") {
                      setUmapReferenceEnabled(false);
                      setUmapRebuildRequested(false);
                    }
                    clearDisplayedRun();
                  }}
                  disabled={busy || objectPolicyTuning}
                >
                  <option value="image">{t("Whole image", "整張影像")}</option>
                  <option value="object">{t("Each annotated object", "物件級（依標註框）")}</option>
                </select>
                {analysisUnit === "object" && (
                  <div className="object-policy-fields" aria-label={t("Object crop policy", "物件裁切設定")}>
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
                        <button
                          className="cancel-button"
                          type="button"
                          disabled={!objectPolicyJob?.job_id}
                          onClick={cancelObjectPolicyAutotune}
                        >
                          {t("Cancel tuning", "取消調校")}
                        </button>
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
                )}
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
                  placeholder={t("Used only when classes.txt is unavailable", "缺少 classes.txt 時使用")}
                  disabled={busy || objectPolicyTuning}
                />
                <div className="field-note">{t("The selected file takes priority. Without one, use the dataset classes.txt or enter fallback names.", "優先使用選取的類別檔，其次使用資料集的 classes.txt。若兩者皆無，可輸入備用類別名稱。")}</div>
              </>
            )}
          </section>

          <section className="control-section">
            <div className="section-heading"><span className="step-number" aria-hidden="true">2</span><h3>{t("Image folders", "影像資料夾")}</h3></div>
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
            <div className="field-note" id="source-folder-note">{t("Add multiple folders to map them together. Source images stay on this device.", "可加入多個資料夾一起分析，來源影像留在本機。")}</div>
            {(analysisMode === "detector" || run?.mode === "detector") && <>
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
            </>}
          </section>

          <section className="control-section model-section">
            <div className="section-heading"><span className="step-number" aria-hidden="true">3</span><h3 ref={modelSetupTitle} tabIndex={-1}>{t("Model and projection", "模型與投影")}</h3></div>
            <div className="field-label">{t("Feature models", "特徵模型")}</div>
            <div className="choice-list" aria-label={t("Feature models", "特徵模型")}>
              {models.map((model) => (
                <label className="choice-option" key={model.model_id}>
                  <input
                    type="checkbox"
                    data-testid={"model-choice-" + model.model_id}
                    aria-label={"Model " + model.name}
                    checked={selectedModelIds.includes(model.model_id)}
                    disabled={loadingModels || busy || objectPolicyTuning}
                    onChange={() => toggleModel(model.model_id)}
                  />
                  <span>{model.name}</span>
                </label>
              ))}
              {connected && !loadingModels && models.length === 0 && <div className="model-empty">
                <strong>{t("Install a supported LV model to enable analysis.", "先安裝 LV 支援的特徵模型，即可執行分析。")}</strong>
                <details><summary>{t("Model setup", "模型安裝方式")}</summary><p>{t("From the LV folder, run", "請在 LV 資料夾執行")} <code>python scripts/setup_models.py</code>{t(". Then select Retry below to refresh the model list.", "。接著按下方按鈕重新掃描模型。")}</p>
                  <button type="button" className="workspace-secondary" onClick={retryWorker}>{t("Retry model scan", "重新掃描模型")}</button>
                </details>
              </div>}
            </div>
            <div className="field-note">{t("Each selected model gets its own embedding cache and result view.", "各模型分開快取特徵，結果可在圖上切換。")}</div>

            <div className="field-label field-label-spaced">{t("Projection methods", "投影方法")}</div>
            <div className="choice-list projection-list" aria-label={t("Projection methods", "投影方法")}>
              {projectionOptions.map((option) => (
                <label className="choice-option" key={option.value}>
                  <input
                    type="checkbox"
                    data-testid={"projection-" + option.value}
                    aria-label={projectionLabel(option.value)}
                    checked={selectedMethods.includes(option.value)}
                    disabled={busy}
                    onChange={() => toggleMethod(option.value)}
                  />
                  <span>{projectionLabel(option.value)}</span>
                </label>
              ))}
            </div>
            <div className="field-note">{t("You can select several methods. LDA and Supervised UMAP use class labels to arrange points.", "可同時選擇多種方法。LDA 與監督式 UMAP 會依類別標籤排列資料點。")}</div>
            {analysisMode === "classifier" && analysisUnit === "image" && selectedMethods.includes("umap") && (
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
            {error && <div className="alert alert-error" role="alert">{error}</div>}
            {notice && <div className="alert alert-info" role="status">{notice}</div>}
            {modeUndo && <button type="button" className="workspace-secondary" onClick={modeUndo} disabled={busy || objectPolicyTuning}>
              {t("Restore previous mode and results", "復原上個模式與結果")}
            </button>}
            {!busy && runRequirement && <p className="visualize-run-requirement" id="run-requirement">{runRequirement}</p>}
            <button className="run-button" type="button" onClick={runAnalysis}
              aria-describedby={!busy && runRequirement ? "run-requirement" : undefined}
              disabled={busy || objectPolicyTuning || loadingModels || Boolean(runRequirement)}>
              <span aria-hidden="true">{busy ? "◌" : "▶"}</span>
              {busy ? t("Analysis running", "分析中") : t("Run analysis", "開始分析")}
            </button>
            {busy && <button className="cancel-button" type="button" onClick={cancelAnalysis}
              disabled={!job?.can_cancel || job.state === "cancelling"}>{t("Cancel analysis", "取消分析")}</button>}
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

          <RunReviewNavigation active={activeTool} canReview={canReviewRun} hasDiagnostics={hasDiagnostics} onNavigate={navigateTo} />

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
                  <div className="plot-title"><span className="chart-glyph" aria-hidden="true">⊙</span><div><h2>{run.unit === "object" ? t("Object embeddings", "物件特徵圖") : t("Image embeddings", "影像特徵圖")}</h2><small>{t("Select a point to inspect its source", "選擇資料點以查看來源")}{run.unit === "object" ? t(" object", "物件") : ""}</small></div></div>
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
                <div className="visualize-result-tools" aria-label={t("Selection actions", "選取操作")} role="group">
                  <span className="visualize-visible-count">{t(`${currentRecords.length.toLocaleString()} of ${currentView.points.length.toLocaleString()} visible`, `顯示 ${currentRecords.length.toLocaleString()}／${currentView.points.length.toLocaleString()} 筆`)}</span>
                  <span className="visualize-selection-count" data-testid="selection-count" aria-live="polite">{t(`${selectedIndices.length} selected`, `已選 ${selectedIndices.length} 筆`)}</span>
                  {filteredSelectionCount > 0 && <span>{t(`${filteredSelectionCount} outside filters`, `${filteredSelectionCount} 筆在篩選範圍外`)}</span>}
                  {selectedIndices.length > 0 && <button type="button" data-testid="add-selection-to-curation" className="add-curation-selection" disabled={addingToCuration || !currentRunId} onClick={() => void addSelectedToCuration()}>{addingToCuration ? t("Adding…", "正在加入…") : t("Add selected to curation", "將選取項目加入策展")}</button>}
                  {selectedIndices.length > 0 && <button type="button" className="clear-selection" onClick={clearSelection}>{t("Clear selection", "清除選取")}</button>}
                </div>
                {currentRecords.length > 0 && useDisagreement && !disagreement && <div className="empty-filter"><div>
                  {currentDisagreement ? <>
                    <p role="alert">{t("Label disagreement is unavailable for this result.", "目前的結果無法計算標籤分歧。")}</p>
                    <button type="button" className="workspace-secondary" onClick={() => setDisagreementResponse(null)}>{t("Retry label disagreement", "重新計算標籤分歧")}</button>
                  </> : <p role="status">{t("Loading label disagreement…", "正在計算標籤分歧…")}</p>}
                </div></div>}
                {currentRecords.length > 0 && (!useDisagreement || disagreement) && (
                  <ScatterPlot
                    points={currentRecords}
                    classColors={plotClassColors}
                    disagreement={disagreement}
                    selectedIndices={selectedIndices}
                    onToggleSelection={toggleSelection}
                    onAddSelection={addSelection}
                    dimension={dimension}
                    viewKey={activeModelId + "-" + currentView.method + "-" + splitFilter + "-" + labelFilter}
                    clusterCenters={dimension === 3 && usesKMeansBlocks ? blockData?.centers : undefined}
                  />
                )}
                {!currentRecords.length && <div className="empty-filter"><div>
                  <p>{t("No images match these filters.", "沒有符合這些篩選條件的影像。")}</p>
                  <button type="button" className="workspace-secondary" onClick={() => { setLabelFilter("all"); setSplitFilter("all"); }}>{t("Reset class and split filters", "重設類別與資料分割篩選")}</button>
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
                          <span>{blockData?.block_id === selectedBlock ? blockData.drilldown_points.length : 0} points</span>
                        </div>
                        {blockData?.block_id === selectedBlock && blockData.drilldown_points.length ? (
                          <ScatterPlot
                            points={blockData.drilldown_points}
                            classColors={plotClassColors}
                            selectedIndices={selectedIndices}
                            onToggleSelection={toggleSelection}
                            onAddSelection={addSelection}
                            dimension={2}
                            viewKey={`${activeModelId}-${currentView.method}-${selectedBlock}-${blockCount}`}
                            testIdPrefix="block"
                          />
                        ) : (
                          <div className="muted-line" role="status">載入區塊內的 2D 投影…</div>
                        )}
                      </div>
                    )}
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
                  <div className="visualize-legend-group" role="group" aria-label={t("Classes by color", "類別顏色")}>
                    <strong>{t("Class", "類別")}</strong>
                    {labels.map((label) => <span key={label}><i style={{ background: plotClassColors.get(label) }} />{label}</span>)}
                  </div>
                  <div className="visualize-legend-group" role="group" aria-label={t("Splits by shape", "資料分割形狀")}>
                    <strong>{t("Split", "資料分割")}</strong>
                    {splits.map((split) => <span key={split}><i className={`visualize-legend-symbol ${splitSymbol(split)}`} aria-hidden="true" />{split}</span>)}
                  </div>
                </div>}
                {selectedIndices.length > 0 && (
                  <section className="selection-gallery" data-testid="selection-gallery" aria-label={t("Selected image thumbnails", "選取影像縮圖")}>
                    <div className="selection-gallery-heading">
                      <strong>{t("Selected images", "已選取影像")}</strong><span>{selectedIndices.length}</span>
                    </div>
                    <div className="selection-gallery-items">
                      {selectedIndices.map((index) => {
                        const record = run.records[index];
                        if (!record) return null;
                        return (
                          <button
                            type="button"
                            key={index}
                            data-testid="selection-thumbnail"
                            data-index={index}
                            aria-label={`Open ${record.filename}`}
                            aria-pressed={selectedIndex === index}
                            onClick={() => { setRankedViewerContext(null); setSelectedIndex(index); }}
                          >
                            <img
                              src={`/api/v1/runs/${encodeURIComponent(currentRunId || "")}/images/${index}/thumbnail`}
                              alt=""
                              loading="lazy"
                            />
                            <span title={record.filename}>{record.filename}</span>
                          </button>
                        );
                      })}
                    </div>
                    {currentRunId && <VisualizeLabelingAction key={`${currentRunId}-${selectedIndices.join(",")}`} runId={currentRunId}
                      modelId={activeModelId} indices={selectedIndices} source="selection"
                      defaultTask={rankingMetric === "outlier" ? "verify" : "relabel"} />}
                  </section>
                )}
                {currentRunId && <CurationJournal key={currentRunId} runId={currentRunId} selection={selectedIndices}
                  onReselect={(indices) => {
                    setRankedViewerContext(null);
                    setSelectedIndices(indices);
                    setSelectedIndex(indices[0] ?? null);
                  }} />}
              </section>

              <section className="detail-card" aria-labelledby="selected-source-title">
                <div className="detail-card-heading"><div><h2 id="selected-source-title">{selectedRecord ? (run.unit === "object" ? t("Selected object", "選取的物件") : t("Selected image", "選取的影像")) : t("Select a point", "選取資料點")}</h2></div><span className="detail-count">{selectedRecord ? "#" + (selectedRecord.index + 1) : "—"}</span></div>
                {selectedRecord && run ? (
                  <>
                    <div className="image-preview"><div className="image-stage"><img
                      data-testid="selected-image"
                      src={selectedImageUrl}
                      alt={selectedRecord.filename}
                    />{run.unit === "object" && selectedRecord.bbox && <svg data-testid="selected-object-bbox" aria-label={t("Selected object bounding box", "所選物件框")} viewBox="0 0 1 1" preserveAspectRatio="none"><rect x={selectedRecord.bbox[0] - selectedRecord.bbox[2] / 2} y={selectedRecord.bbox[1] - selectedRecord.bbox[3] / 2} width={selectedRecord.bbox[2]} height={selectedRecord.bbox[3]} /></svg>}</div></div>
                    <div className="image-name" data-testid="selected-image-name" title={selectedRecord.filename}>{selectedRecord.filename}</div>
                    <SourceImagePreview key={selectedImageUrl} src={selectedImageUrl} filename={selectedRecord.filename}
                      box={run.unit === "object" ? selectedRecord.bbox : undefined} />
                    {selectedViewPosition >= 0 && (
                      <div className="selected-image-navigation" data-testid="selected-image-navigation">
                        <button type="button" aria-label={rankedViewerContext ? "Previous ranked image" : "Previous selected image"} data-testid="selected-image-previous" disabled={selectedViewPosition <= 0} onClick={() => moveSelectedImage(-1)}>◀</button>
                        <span>{selectedViewPosition + 1} / {viewerIndices.length} {rankedViewerContext ? "ranked" : "selected"}</span>
                        <button type="button" aria-label={rankedViewerContext ? "Next ranked image" : "Next selected image"} data-testid="selected-image-next" disabled={selectedViewPosition >= viewerIndices.length - 1} onClick={() => moveSelectedImage(1)}>▶</button>
                      </div>
                    )}
                    {run.mode === "detector" && run.unit === "image" && run.class_names.length > 0 && (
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
                    <button
                      type="button"
                      className="similar-start-button"
                      data-testid="open-diagnostics-reference"
                      onClick={() => openDiagnosticsReference(selectedRecord.index)}
                    >
                      {t("Open diagnostics reference", "開啟模型診斷")}
                    </button>
                    {currentRunId && <VisualizeLabelingAction key={`${currentRunId}-${selectedRecord.index}`} runId={currentRunId}
                      modelId={activeModelId} indices={[selectedRecord.index]} source="viewer" defaultTask="relabel" />}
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
                                      src={`/api/v1/runs/${encodeURIComponent(currentRunId || "")}/images/${index}`}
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
                ) : (
                  <div className="detail-empty"><div className="image-placeholder" aria-hidden="true">▧</div><p>{t("Select a point in the scatter plot to preview the matching image and its metadata.", "點選散點圖上的資料點，查看對應影像與資訊。")}</p></div>
                )}
              </section>
            </div>
            {currentRunId && <VisualizeReviewTools key={currentRunId + ":" + activeModelId} runId={currentRunId} run={run}
              modelId={activeModelId} selectedIndex={selectedIndex} predictionFolder={predictionFolder.trim()} addingToCuration={addingToCuration}
              onSelect={addSelection} onInspect={(index) => { setRankedViewerContext(null); setSelectedIndex(index); }}
              onCurate={(indices, source, scores) => void addRecordsToCuration(indices, source, scores)} />}
            {!!run.records.length && (
              <section className="search-workspace" data-testid="search-review-workspace" aria-label={t("Text search and duplicate review", "以文搜圖與重複覆核")}>
                <div className="search-workspace-heading">
                  <div><div className="eyebrow">{t("IMAGE DISCOVERY", "影像探索")}</div><h3>{t("Text search and duplicate review", "以文搜圖與重複覆核")}</h3></div>
                  <span>{t("Cosine and dHash matches are candidates for review.", "餘弦距離和 dHash 用來找出應覆核的候選。")}</span>
                </div>
                <div className="search-tool-grid">
                  {run.mode === "classifier" && run.unit === "image" && <section className="search-tool-card" aria-label={t("Text search", "以文搜圖")}>
                    <div className="search-tool-title"><div><div className="eyebrow">CHINESE-CLIP</div><h4>{t("Search by text", "以文字搜尋")}</h4></div></div>
                    <p className="search-tool-note">繁體與簡體中文查詢會沿用 Chinese-CLIP 文字塔；英文亦可查詢。</p>
                    <form className="search-form" onSubmit={(event) => void searchByText(event)}>
                      <label>
                        <span>{t("Text query", "輸入查詢文字")}</span>
                        <input
                          aria-label={t("Chinese-CLIP text query", "Chinese-CLIP 查詢文字")}
                          value={textQuery}
                          maxLength={512}
                          placeholder="例如：斑馬、夜間反光、zebra"
                          onChange={(event) => setTextQuery(event.target.value)}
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
                            if (Number.isInteger(value) && value >= 1) setTextResultCount(value);
                          }}
                        />
                      </label>
                      <button type="submit" disabled={!canSearchText || !textQuery.trim() || textLoading || busy}>
                        {textLoading ? "Searching…" : "Search images"}
                      </button>
                    </form>
                    {!canSearchText && <p className="search-tool-note" role="status">{t("Run Chinese-CLIP image embeddings and select that model above to enable text search.", "請先以 Chinese-CLIP 分析，再從上方選取模型以使用文字搜尋。")}</p>}
                    {textError && <div className="search-error" role="alert">{textError}</div>}
                    {textLoading && <div className="search-status" role="status">Encoding query with {activeModelId}…</div>}
                    {!textLoading && textResults && (
                      <>
                        <div className="search-status" data-testid="text-search-status" role="status">
                          “{textResults.query}” · {textResults.results.length} result(s) · {textResults.model_id} · cosine distance ascending
                        </div>
                        {textResults.results.length ? (
                          <div className="text-search-results">
                            {textResults.results.map(({ index, distance }) => {
                              const record = run.records[index];
                              return (
                                <article className="text-search-result" data-testid="text-search-result" data-index={index} key={index}>
                                  <img src={`/api/v1/runs/${encodeURIComponent(currentRunId || "")}/images/${index}/thumbnail`} alt={record.filename} loading="lazy" />
                                  <strong title={record.filename}>{record.filename}</strong>
                                  <small>{record.label} · {record.split} · d={distance.toFixed(4)}</small>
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
                  </section>}

                  <section className="search-tool-card" aria-label={t("Duplicate review", "重複覆核")}>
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
                    {!duplicateLoading && duplicateResults && (
                      <>
                        <div className="search-status" data-testid="duplicate-status" role="status">
                          {t(`${duplicateResults.results.length} pair(s)`, `${duplicateResults.results.length} 組配對`)} · {duplicateResults.method === "phash" ? "dHash" : `${duplicateResults.model_id} embedding`}
                          {duplicateResults.method === "phash" ? ` · Hamming ≤ ${duplicateScanUsed?.max_hamming}` : ` · cosine ≤ ${duplicateScanUsed?.max_distance?.toFixed(2)}`}
                          {duplicateResults.cross_split_only ? t(" · cross-split only", " · 僅跨資料分割") : t(" · all splits", " · 所有資料分割")}
                        </div>
                        {duplicateResults.results.length ? (
                          <div className="duplicate-results">
                            {duplicateResults.results.slice(0, 50).map(({ left_index, right_index, distance }) => {
                              return (
                                <article className="duplicate-pair" data-testid="duplicate-result" data-pair={`${left_index}-${right_index}`} key={`${left_index}-${right_index}`}>
                                  {[left_index, right_index].map((index) => {
                                    const record = run.records[index];
                                    return (
                                      <button type="button" className="duplicate-image" key={index} onClick={() => { setRankedViewerContext(null); setSelectedIndex(index); }} title={t(`Open ${record.filename}`, `開啟 ${record.filename}`)}>
                                        <img src={`/api/v1/runs/${encodeURIComponent(currentRunId || "")}/images/${index}/thumbnail`} alt="" loading="lazy" />
                                        <strong>{record.filename}</strong>
                                        <small>{record.label} · {record.split}</small>
                                      </button>
                                    );
                                  })}
                                  <span className="duplicate-distance">d={duplicateResults.method === "phash" ? distance : distance.toFixed(4)}</span>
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
              </section>
            )}
            {run.records.length >= 3 && (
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
                    <div className="search-status" role="status" data-testid="ranking-status">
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
                                  src={`/api/v1/runs/${encodeURIComponent(currentRunId || "")}/images/${index}/thumbnail`}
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
                                onClick={() => void addRecordsToCuration([index], rankingMetric, { [index]: score })}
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
              </section>
            )}
            </>
          ) : (
            <VisualizeStart busy={busy} cancelled={job?.state === "cancelled"} failed={Boolean(error)}
              folderAdded={hasFolders} canOpenFolder={!objectPolicyTuning} onOpenFolder={openSetupFromCanvas} onNavigate={navigateTo}
              onRunDemo={connected && models.length > 0 && !objectPolicyTuning ? () => void runDemoAnalysis() : undefined} />
          )}
        </main>
      </div>
      }
      </div>
    </div>
  );
}

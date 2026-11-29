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
  return <main className="workspace-loading" aria-busy="true">
    <h1>{title}</h1><p role="status">Loading workspace…</p>
  </main>;
}

const projectionOptions: { value: ProjectionMethod; label: string }[] = [
  { value: "pca", label: "PCA" },
  { value: "tsne", label: "t-SNE" },
  { value: "umap", label: "UMAP" },
  { value: "lda", label: "LDA (supervised)" },
  { value: "sumap", label: "Supervised UMAP" },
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
      <div className="selection-mode" role="group" aria-label="2D selection mode">
        <button type="button" data-testid="embedding-selection-mode-box" aria-pressed={selectionMode === "box"} onClick={() => setSelectionMode((mode) => mode === "box" ? false : "box")}>Box select</button>
        <button type="button" data-testid="embedding-selection-mode-lasso" aria-pressed={selectionMode === "lasso"} onClick={() => setSelectionMode((mode) => mode === "lasso" ? false : "lasso")}>Lasso</button>
      </div>
      <p className="chart-sr-only" id="embedding-plot-keyboard-help">Use the arrow keys to move between points. Press Enter or Space to select one.</p>
      <svg
        ref={plotRef}
        className={`scatter visualize-scatter ${selectionMode ? "scatter-selecting" : ""}`}
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        role="group"
        aria-label="Image embedding scatter plot"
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
  if (dimension === 3) {
    return (
      <Suspense fallback={<div className="plot-frame plot-loading" role="status">Loading 3D plot…</div>}>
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
    <Suspense fallback={<div className="plot-frame plot-loading" role="status">Loading 2D plot…</div>}>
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

export default function App() {
  const [analysisMode, setAnalysisMode] = useState<"classifier" | "detector">("classifier");
  const [analysisUnit, setAnalysisUnit] = useState<VisualizeUnit>("image");
  const [objectPolicy, setObjectPolicy] = useState<ComparisonObjectPolicy>({ pad: 0.12, target_res: 224, head: "cls" });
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
  const [classNamesDraft, setClassNamesDraft] = useState("");
  const [activeTool, setActiveTool] = useState<Workspace>("visualize");
  const [mountedWorkspaces, setMountedWorkspaces] = useState<Set<Workspace>>(() => new Set());
  const groupDiffScrollPosition = useRef(0);
  const [models, setModels] = useState<ModelOption[]>([]);
  const [selectedModelIds, setSelectedModelIds] = useState<string[]>([]);
  const [selectedMethods, setSelectedMethods] = useState<ProjectionMethod[]>(["sumap"]);
  const [umapReferenceEnabled, setUmapReferenceEnabled] = useState(false);
  const [umapRebuildRequested, setUmapRebuildRequested] = useState(false);
  const [activeModelId, setActiveModelId] = useState("");
  const [activeMethod, setActiveMethod] = useState<ProjectionMethod>("sumap");
  const [dimension, setDimension] = useState<2 | 3>(2);
  const [folders, setFolders] = useState<string[]>([]);
  const [folderDraft, setFolderDraft] = useState("");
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
    const classNames = classNamesDraft.split(",").map((name) => name.trim()).filter(Boolean);
    const scope = objectPolicyProfileScope(selectedFolders);
    setObjectPolicyProfileMatch(null);
    setObjectPolicyProfileMatching(true);
    api.matchObjectPolicyProfile({
      folders: selectedFolders,
      folderGrantIds: api.folderGrantIds(selectedFolders),
      classNames,
    }).then((match) => {
      if (active) setObjectPolicyProfileMatch({ scope, match });
    }).catch(() => {
      if (active) setObjectPolicyProfileMatch(null);
    }).finally(() => {
      if (active) setObjectPolicyProfileMatching(false);
    });
    return () => { active = false; };
  }, [connected, analysisMode, analysisUnit, folders, folderDraft, classNamesDraft]);

  useEffect(() => {
    if (!run) return;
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
  const canSearchSimilar = run?.mode === "classifier" && run.unit === "image";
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
      method: duplicateMethod,
      ...(duplicateMethod === "embedding" ? { model_id: activeModelId } : {}),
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
    if (!runId || run?.mode !== "classifier" || run.unit !== "image") return;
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
      classNames: classNamesDraft.split(",").map((name) => name.trim()).filter(Boolean),
    });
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
      setError("Choose an image folder before tuning object policy.");
      return;
    }
    if (!modelId) {
      setError("Choose an installed model before tuning object policy.");
      return;
    }
    const classNames = classNamesDraft.split(",").map((name) => name.trim()).filter(Boolean);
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
        setNotice("Object policy tuning cancelled.");
        return;
      }
      if (!latest.result) throw new Error("The worker completed without returning tuning results.");
      setObjectPolicyTuneResult({
        jobId: created.job_id,
        scope: objectPolicyScope(selectedFolders, modelId),
        result: latest.result,
      });
      setNotice("Object policy tuning completed. Review the candidate scores before applying a policy.");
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
      setNotice("Saved object policy profile “" + saved.name + "”.");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not save the object policy profile.");
    }
  }

  async function chooseFolder() {
    setError("");
    if (!window.cimHost?.chooseFile) {
      setNotice("Native folder picker is not connected. Enter a local folder path below.");
      return;
    }
    try {
      const result = await window.cimHost.chooseFile();
      if (result.canceled) return;
      const chosen = result.paths?.length ? result.paths : (result.path ? [result.path] : []);
      if (!chosen.length) throw new Error("The host did not return a folder path.");
      if (result.grant_id && chosen.length !== 1) {
        throw new Error("Choose one folder at a time so NativeApp can scope its permission.");
      }
      if (result.grant_id) api.rememberFolderGrant(chosen[0], result.grant_id);
      chosen.forEach((path) => addFolder(path));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The folder picker failed.");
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
    setAnalysisMode(mode);
    setAnalysisUnit("image");
    setUmapReferenceEnabled(false);
    setUmapRebuildRequested(false);
    setFolders([]);
    setFolderDraft("");
    setClassNamesDraft("");
    clearDisplayedRun();
    setError("");
    setNotice("Previous results and folder choices were cleared because the analysis mode changed.");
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
      setError("Choose at least one image folder.");
      return;
    }
    if (!selectedModelIds.length) {
      setError("Choose at least one installed model.");
      return;
    }
    if (!selectedMethods.length) {
      setError("Choose at least one projection method.");
      return;
    }
    if (draft) {
      setFolders(selectedFolders);
      setFolderDraft("");
    }
    setError("");
    setNotice("");
    setBusy(true);
    setJob(null);
    try {
      const classNames = classNamesDraft.split(",").map((name) => name.trim()).filter(Boolean);
      const created = await api.createJob(selectedFolders, selectedModelIds, selectedMethods, {
        mode: analysisMode,
        unit: analysisUnit,
        classNames,
        umapReference: umapReferenceEnabled,
        umapRebuild: umapReferenceEnabled && umapRebuildRequested,
        folderGrantIds: api.folderGrantIds(selectedFolders),
        ...(analysisUnit === "object" ? { objectPolicy } : {}),
      });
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
        setNotice("Analysis cancelled. You can update the selection and run it again.");
        return;
      }
      if (!latest.run_id) throw new Error("The worker completed without returning a run result.");
      const result = await api.run(latest.run_id);
      resetResultViewport();
      setRun(result);
      setCurrentRunId(latest.run_id);
      setLastRunSetup(currentSetup);
      if (window.matchMedia("(max-width: 640px)").matches) {
        setSetupOpen(false);
        requestAnimationFrame(() => visualizeHeading.current?.focus());
      }
      setPlotColorBy("class");
      setDisagreementResponse(null);
      if (umapReferenceEnabled && result.umap_reference?.enabled) setUmapRebuildRequested(false);
      setNotice(result.warnings.join(" "));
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

  function navigateTo(tool: Workspace) {
    if (activeTool === "groupdiff" && tool !== "groupdiff") groupDiffScrollPosition.current = window.scrollY;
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
    classNames: analysisMode === "detector" ? classNamesDraft.split(",").map((name) => name.trim()).filter(Boolean) : [],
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
  const runRequirement = workerStatus === "connecting" ? "Waiting for the local worker."
    : workerStatus === "offline" ? "Start the LV local worker, then select Retry in the header."
    : workerStatus === "incompatible" ? "Start the worker that came with this version of LV, then retry."
    : !models.length ? "A local feature model is required."
    : !hasFolders ? "Add at least one image folder."
    : !selectedModelIds.length ? "Select a feature model."
    : !selectedMethods.length ? "Select a projection method."
    : "";

  return (
    <div className="app-shell">
      <a className="workspace-skip" href="#lv-workspace-content">Skip to workspace</a>
      <WorkspaceNavigation active={activeTool} curationCount={curationCount} workerStatus={workerStatus}
        onNavigate={navigateTo} onRetry={retryWorker} />
      <div id="lv-workspace-content" className="workspace-content" tabIndex={-1}>
      {isRunReview(activeTool) && (
        <div className="workspace-review-strip">
          <RunReviewNavigation active={activeTool} canReview={canReviewRun} hasDiagnostics={hasDiagnostics} onNavigate={navigateTo} />
        </div>
      )}

      {mountedWorkspaces.has("coverage") && (
        <div className="coverage-layer" hidden={activeTool !== "coverage"}>
          <Suspense fallback={<WorkspaceLoading title="Coverage" />}>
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
          <Suspense fallback={<WorkspaceLoading title="Compare" />}>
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
          <Suspense fallback={<WorkspaceLoading title="Image differences" />}>
            <LazyGroupDiffWorkspace models={models} loadingModels={loadingModels} connected={connected} />
          </Suspense>
        </div>
      )}

      {mountedWorkspaces.has("fewshot") && (
        <div hidden={activeTool !== "fewshot"}>
          <Suspense fallback={<WorkspaceLoading title="Search by example" />}>
            <LazyFewshotSampleBankWorkspace models={models} connected={connected} />
          </Suspense>
        </div>
      )}

      {mountedWorkspaces.has("anomaly") && (
        <div hidden={activeTool !== "anomaly"}>
          <Suspense fallback={<WorkspaceLoading title="Anomaly detection" />}>
            <LazyAnomalyBankWorkspace models={models} connected={connected} onCurationCountChange={setCurationCount} />
          </Suspense>
        </div>
      )}

      {activeTool === "diagnostics" ? (
        <main className="diagnostics-workspace" aria-labelledby="diagnostics-title">
          <section className="diagnostics-card">
            <div className="eyebrow">MODEL DIAGNOSTICS</div>
            <h1 id="diagnostics-title">Diagnostics reference</h1>
            {diagnosticReference ? <>
              <div
                className={`diagnostic-reference-status diagnostic-status-${diagnosticReference.status}`}
                data-testid="diagnostic-reference-status"
                role={diagnosticReference.status === "current" ? "status" : "alert"}
                aria-live="polite"
              >
                Context {diagnosticReference.status}: {diagnosticReference.reason}
              </div>
              <dl className="diagnostic-reference-details">
                <div><dt>Image</dt><dd data-testid="diagnostic-reference-image">{diagnosticReference.filename}</dd></div>
                <div><dt>Label / split</dt><dd>{diagnosticReference.label || "—"} / {diagnosticReference.split || "—"}</dd></div>
                <div><dt>Model</dt><dd>{diagnosticReference.model_id}</dd></div>
                <div><dt>Visualize run</dt><dd data-testid="diagnostic-reference-run">{diagnosticReference.run_id}</dd></div>
                <div><dt>Source SHA-256</dt><dd data-testid="diagnostic-reference-hash">{diagnosticReference.source_sha256 || "Unavailable"}</dd></div>
                {diagnosticReference.object_index !== null && <div><dt>Object</dt><dd>{diagnosticReference.object_index + 1}</dd></div>}
              </dl>
              <p className="diagnostics-no-auto-inference" data-testid="diagnostics-no-auto-inference">Opening this page only checks the selected source reference. It does not start model inference.</p>
              <section className="diagnostic-head-panel" aria-labelledby="diagnostic-head-title">
                <h2 id="diagnostic-head-title">Classifier head</h2>
                <label htmlFor="diagnostic-resolution">Analysis resolution</label>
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
                <h2 id="diagnostic-explanation-title">Run classification evidence</h2>
                <p className="field-note">Inference runs only when you press the button. Patch evidence is coarse and does not represent a defect mask or pixel-accurate localization.</p>
                <div className="diagnostic-explanation-controls">
                  <label>
                    Evidence method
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
                      <option value="gradcam">Classifier Grad-CAM</option>
                    </select>
                  </label>
                  {diagnosticMethod === "attention" ? <>
                    <label>
                      Attention recipe
                      <select
                        data-testid="diagnostic-attention-method"
                        value={diagnosticAttentionMethod}
                        onChange={(event) => {
                          setDiagnosticAttentionMethod(event.target.value as DiagnosticExplanationInput["attention_method"]);
                          setDiagnosticExplanation(null);
                        }}
                      >
                        <option value="last_layer_head_mean">Last layer, mean of heads</option>
                        <option value="single_head">Single attention head</option>
                        <option value="rollout">Attention rollout (experimental)</option>
                      </select>
                    </label>
                    {diagnosticAttentionMethod === "single_head" && <label>
                      Attention head index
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
                      Target class
                      <select
                        data-testid="diagnostic-target-class"
                        value={diagnosticTargetClass}
                        onChange={(event) => {
                          setDiagnosticTargetClass(event.target.value);
                          setDiagnosticExplanation(null);
                        }}
                      >
                        <option value="">Actual top-1 (automatic)</option>
                        {(diagnosticHeadStatus?.classes || []).map((name) => <option key={name} value={name}>{name}</option>)}
                      </select>
                    </label>
                    <label>
                      Evidence view
                      <select
                        data-testid="diagnostic-display-mode"
                        value={diagnosticDisplayMode}
                        onChange={(event) => {
                          setDiagnosticDisplayMode(event.target.value as "signed" | "positive");
                          setDiagnosticExplanation(null);
                        }}
                      >
                        <option value="signed">Signed: supports target / reference</option>
                        <option value="positive">Positive target evidence only</option>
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
                      <span className="eyebrow">CLASSIFICATION</span>
                      <strong data-testid="diagnostic-predicted-class">{diagnosticExplanation.predicted_class}</strong>
                      <small>{(diagnosticExplanation.predicted_probability * 100).toFixed(1)}% top-1 confidence · {diagnosticExplanation.resolution}×{diagnosticExplanation.resolution} · {diagnosticExplanation.scope}</small>
                    </div>
                    {diagnosticExplanation.method === "gradcam" && <div>
                      <span className="eyebrow">TARGET / REFERENCE</span>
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
                    >Download overlay PNG</a>
                    <button
                      type="button"
                      className="secondary-action"
                      data-testid="diagnostic-download-json"
                      onClick={downloadDiagnosticJson}
                    >Download evidence JSON</button>
                  </div>
                  <div className="diagnostic-evidence-layout">
                    <figure className="diagnostic-source-preview">
                      <img
                        src={`/api/v1/runs/${encodeURIComponent(diagnosticExplanation.run_id)}/images/${diagnosticExplanation.record_index}`}
                        alt={diagnosticReference.filename}
                      />
                      <figcaption>Selected source image</figcaption>
                    </figure>
                    <figure className="diagnostic-source-preview">
                      <img
                        data-testid="diagnostic-model-input-image"
                        src={`data:image/png;base64,${diagnosticExplanation.model_input_png_base64}`}
                        alt={`Preprocessed ${diagnosticExplanation.scope} model input`}
                      />
                      <figcaption>Exact preprocessed model input</figcaption>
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
                  <ul className="diagnostic-class-probabilities" aria-label="Class probabilities">
                    {diagnosticExplanation.class_probabilities.map((item) => <li key={item.class_name}>
                      <span>{item.class_name}</span><strong>{(item.probability * 100).toFixed(1)}%</strong>
                    </li>)}
                  </ul>
                  {diagnosticExplanation.faithfulness && <p className="diagnostic-faithfulness" data-testid="diagnostic-faithfulness">
                    Occlusion faithfulness: {String(diagnosticExplanation.faithfulness.status || "not available")}.
                  </p>}
                  <details className="diagnostic-warnings">
                    <summary>Interpretation notes</summary>
                    <ul>{diagnosticExplanation.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
                  </details>
                </div>}
              </section>
              <div className="diagnostics-actions">
                <button type="button" className="secondary-action" data-testid="diagnostic-recheck" onClick={recheckDiagnosticsReference}>Check source again</button>
                <button type="button" className="secondary-action" onClick={() => setActiveTool("visualize")}>Return to Visualize</button>
              </div>
            </> : <p>Select a Visualize record to create a diagnostics reference.</p>}
          </section>
        </main>
      ) : activeTool === "false_positive" ? (
        <Suspense fallback={<WorkspaceLoading title="False positive cases" />}><LazyFalsePositiveCaseWorkspace /></Suspense>
      ) : activeTool === "label_quality" && run && currentRunId ? (
        <Suspense fallback={<WorkspaceLoading title="Label quality" />}>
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
        <Suspense fallback={<WorkspaceLoading title="Class similarity" />}>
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
        <Suspense fallback={<WorkspaceLoading title="Evaluate predictions" />}><LazyEvaluationWorkspace /></Suspense>
      ) : activeTool === "curation" ? (
        <Suspense fallback={<WorkspaceLoading title="Curation" />}>
          <LazyCurationWorkspace onCountChange={setCurationCount} currentRunId={currentRunId} onRunUpdated={setRun}
            onOpenVisualize={() => navigateTo("visualize")} />
        </Suspense>
      ) : retainedWorkspaces.has(activeTool) ? null : <div className={`workspace visualize-workspace${setupOpen ? " visualize-setup-open" : ""}`}>
        <div className="visualize-mobile-setup">
          <button type="button" className="workspace-secondary" aria-controls="visualize-setup" aria-expanded={setupOpen}
            onClick={() => setSetupOpen(!setupOpen)}>{setupOpen ? "Hide run setup" : "Show run setup"}</button>
        </div>
        <aside className="control-panel" id="visualize-setup" aria-labelledby="run-setup-title">
          <h2 className="visualize-setup-title" id="run-setup-title">Run setup</h2>
          <p className="intro">Choose what to analyze and how to map it.</p>

          <section className="control-section">
            <div className="section-heading"><span className="step-number" aria-hidden="true">1</span><h3>Analysis mode</h3></div>
            <label className="field-label" htmlFor="analysis-mode">Visualize dataset type</label>
            <select
              id="analysis-mode"
              data-testid="analysis-mode"
              aria-label="Analysis mode"
              value={analysisMode}
              onChange={(event) => changeAnalysisMode(event.target.value as "classifier" | "detector")}
              disabled={busy || objectPolicyTuning}
            >
              <option value="classifier">Image Classifier</option>
              <option value="detector">Object Detector (whole image)</option>
            </select>
            {analysisMode === "detector" && (
              <>
                <label className="field-label field-label-spaced" htmlFor="detector-unit">Detection unit</label>
                <select
                  id="detector-unit"
                  data-testid="detector-unit"
                  aria-label="Detection unit"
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
                  <option value="image">Whole image</option>
                  <option value="object">Each annotated object</option>
                </select>
                {analysisUnit === "object" && (
                  <div className="object-policy-fields" aria-label="Object crop policy">
                    <label className="field-label" htmlFor="object-pad">Crop padding</label>
                    <input
                      id="object-pad"
                      aria-label="Object crop padding"
                      type="number"
                      min="0"
                      max="0.5"
                      step="0.01"
                      value={objectPolicy.pad}
                      onChange={(event) => setObjectPolicy((current) => ({ ...current, pad: Number(event.target.value) }))}
                      disabled={busy || objectPolicyTuning}
                    />
                    <label className="field-label" htmlFor="object-resolution">Crop resolution</label>
                    <select
                      id="object-resolution"
                      aria-label="Object crop resolution"
                      value={objectPolicy.target_res}
                      onChange={(event) => setObjectPolicy((current) => ({ ...current, target_res: Number(event.target.value) as ComparisonObjectPolicy["target_res"] }))}
                      disabled={busy || objectPolicyTuning}
                    >
                      {[168, 196, 224, 280, 336, 392, 448].map((resolution) => <option key={resolution} value={resolution}>{resolution}px</option>)}
                    </select>
                    <label className="field-label" htmlFor="object-head">Embedding head</label>
                    <select
                      id="object-head"
                      aria-label="Object embedding head"
                      value={objectPolicy.head}
                      onChange={(event) => setObjectPolicy((current) => ({ ...current, head: event.target.value as ComparisonObjectPolicy["head"] }))}
                      disabled={busy || objectPolicyTuning}
                    >
                      <option value="cls">CLS token</option>
                      <option value="meanpool">Mean pool</option>
                    </select>
                    <div className="field-note">Each YOLO box uses this crop policy. Autotune scores six candidates by macro kNN class purity using the first selected feature model.</div>
                    {objectPolicyProfileMatching && (
                      <div className="field-note" data-testid="object-policy-profile-check" role="status">
                        Checking for a saved profile that matches this dataset…
                      </div>
                    )}
                    {visibleObjectPolicyProfileMatch && (
                      <>
                        <div className="field-note" data-testid="object-policy-fingerprint">
                          {visibleObjectPolicyProfileMatch.fingerprint.n_objects.toLocaleString()} labeled objects · {visibleObjectPolicyProfileMatch.fingerprint.n_classes} classes · median short side {Math.round(visibleObjectPolicyProfileMatch.fingerprint.size_q[1] || 0)} px
                        </div>
                        {visibleObjectPolicyProfileMatch.similar_profile && (
                          <div className="alert alert-info" data-testid="object-policy-profile-suggestion" role="status">
                            Similar saved profile: {visibleObjectPolicyProfileMatch.similar_profile.name} ({visibleObjectPolicyProfileMatch.similar_profile.similarity.toFixed(2)}).
                            <button
                              className="secondary-action"
                              type="button"
                              data-testid="object-policy-apply-profile"
                              onClick={() => {
                                setObjectPolicy(visibleObjectPolicyProfileMatch.similar_profile!.policy);
                                setNotice("Applied the similar saved profile. Run analysis to use it.");
                              }}
                            >
                              Apply saved profile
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
                      {objectPolicyTuning ? "Tuning object policy…" : "Find best object policy"}
                    </button>
                    {objectPolicyTuning && (
                      <div className="progress-card" data-testid="object-policy-autotune-progress" role="status">
                        <div className="progress-row">
                          <span>{objectPolicyJob?.message || "Preparing object policy search"}</span>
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
                          Cancel tuning
                        </button>
                      </div>
                    )}
                    {visibleObjectPolicyResult && objectPolicyTuneResult && (
                      <div className="object-policy-results" data-testid="object-policy-autotune-results">
                        <div className="field-note">
                          {visibleObjectPolicyResult.fingerprint.n_objects.toLocaleString()} labeled objects · {visibleObjectPolicyResult.fingerprint.n_classes} classes · median short side {Math.round(visibleObjectPolicyResult.fingerprint.size_q[1] || 0)} px
                        </div>
                        {visibleObjectPolicyResult.similar_profile && !visibleObjectPolicyProfileMatch?.similar_profile && (
                          <div className="alert alert-info" data-testid="object-policy-profile-suggestion" role="status">
                            Similar saved profile: {visibleObjectPolicyResult.similar_profile.name} ({visibleObjectPolicyResult.similar_profile.similarity.toFixed(2)}).
                            <button
                              className="secondary-action"
                              type="button"
                              data-testid="object-policy-apply-profile"
                              onClick={() => {
                                setObjectPolicy(visibleObjectPolicyResult.similar_profile!.policy);
                                setNotice("Applied the similar saved profile. Run analysis to use it.");
                              }}
                            >
                              Apply saved profile
                            </button>
                          </div>
                        )}
                        <div className="object-policy-table-wrap">
                          <table className="object-policy-table">
                            <thead><tr><th>Policy</th><th>Macro</th><th>&lt;32</th><th>32–96</th><th>96–224</th><th>&gt;224</th></tr></thead>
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
                        <div className="field-note">Higher macro kNN purity is better. This weak-label tuning signal is not a model-quality guarantee.</div>
                        <button
                          className="secondary-action"
                          type="button"
                          data-testid="object-policy-apply-best"
                          onClick={() => {
                            setObjectPolicy(visibleObjectPolicyResult.best_policy);
                            setNotice("Applied recommended policy " + objectPolicyLabel(visibleObjectPolicyResult.best_policy) + ". Run analysis to use it.");
                          }}
                        >
                          Apply recommended {objectPolicyLabel(visibleObjectPolicyResult.best_policy)}
                        </button>
                        <label className="field-label" htmlFor="object-policy-profile-name">Profile name</label>
                        <input
                          id="object-policy-profile-name"
                          aria-label="Object policy profile name"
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
                          Save recommended policy as profile
                        </button>
                      </div>
                    )}
                  </div>
                )}
                <label className="field-label field-label-spaced" htmlFor="detector-class-names">Class names fallback</label>
                <input
                  id="detector-class-names"
                  data-testid="detector-class-names"
                  aria-label="Detector class names fallback"
                  value={classNamesDraft}
                  onChange={(event) => setClassNamesDraft(event.target.value)}
                  placeholder="Used only when classes.txt is unavailable"
                  disabled={busy || objectPolicyTuning}
                />
                <div className="field-note">A dataset classes.txt takes priority. Enter comma-separated names only when the dataset has no class file.</div>
              </>
            )}
          </section>

          <section className="control-section">
            <div className="section-heading"><span className="step-number" aria-hidden="true">2</span><h3>Image folders</h3></div>
            {canPickFolder && <button className="host-picker" type="button" onClick={chooseFolder} disabled={busy || objectPolicyTuning}>
              <span className="folder-icon" aria-hidden="true">▱</span>
              Choose folder from device
            </button>}
            <label className="field-label" htmlFor="folder-path">Image folder</label>
            <div className="folder-input-row">
              <input
                id="folder-path"
                ref={folderPathInput}
                value={folderDraft}
                onChange={(event) => setFolderDraft(event.target.value)}
                onKeyDown={(event) => event.key === "Enter" && addFolder()}
                placeholder="Paste a local folder path"
                aria-describedby="source-folder-note"
                autoComplete="off"
                disabled={busy || objectPolicyTuning}
              />
              <button type="button" className="add-folder" onClick={() => addFolder()} aria-label="Add folder" disabled={busy || objectPolicyTuning}>+</button>
            </div>
            {folders.length > 0 && (
              <ul className="folder-list" aria-label="Selected folders">
                {folders.map((folder) => (
                  <li key={folder} title={folder}>
                    <span className="folder-chip-dot" />
                    <span className="folder-chip-name">{folder.split(/[\\/]/).filter(Boolean).at(-1) || folder}</span>
                    <button type="button" aria-label={"Remove " + folder} onClick={() => setFolders((current) => current.filter((item) => item !== folder))} disabled={busy || objectPolicyTuning}>×</button>
                  </li>
                ))}
              </ul>
            )}
            <div className="field-note" id="source-folder-note">Add multiple folders to map them together. Source images stay on this device.</div>
          </section>

          <section className="control-section model-section">
            <div className="section-heading"><span className="step-number" aria-hidden="true">3</span><h3 ref={modelSetupTitle} tabIndex={-1}>Model and projection</h3></div>
            <div className="field-label">Feature models</div>
            <div className="choice-list" aria-label="Feature models">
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
                <strong>Install a supported LV model to enable analysis.</strong>
                <details><summary>Model setup</summary><p>From the LV folder, run <code>python scripts/setup_models.py</code>. Then select Retry below to refresh the model list.</p>
                  <button type="button" className="workspace-secondary" onClick={retryWorker}>Retry model scan</button>
                </details>
              </div>}
            </div>
            <div className="field-note">Each selected model gets its own embedding cache and result view.</div>

            <div className="field-label field-label-spaced">Projection methods</div>
            <div className="choice-list projection-list" aria-label="Projection methods">
              {projectionOptions.map((option) => (
                <label className="choice-option" key={option.value}>
                  <input
                    type="checkbox"
                    data-testid={"projection-" + option.value}
                    aria-label={option.label}
                    checked={selectedMethods.includes(option.value)}
                    disabled={busy}
                    onChange={() => toggleMethod(option.value)}
                  />
                  <span>{option.label}</span>
                </label>
              ))}
            </div>
            <div className="field-note">LDA and Supervised UMAP use class labels to arrange points. Their layout is a visual aid, not proof of separability.</div>
            {analysisMode === "classifier" && analysisUnit === "image" && selectedMethods.includes("umap") && (
              <div className="umap-reference-controls" data-testid="umap-reference-controls">
                <label className="choice-option">
                  <input
                    type="checkbox"
                    aria-label="Keep UMAP reference frame"
                    checked={umapReferenceEnabled}
                    disabled={busy}
                    onChange={(event) => {
                      setUmapReferenceEnabled(event.target.checked);
                      if (!event.target.checked) setUmapRebuildRequested(false);
                    }}
                  />
                  <span>Keep UMAP reference frame</span>
                </label>
                <div className="field-note">Freeze the first UMAP layout in the app cache. Later images are transformed into it, so existing points stay fixed. Rebuild after a major dataset change.</div>
                {umapReferenceEnabled && (
                  <button
                    className="secondary-action"
                    type="button"
                    disabled={busy}
                    onClick={() => setUmapRebuildRequested(true)}
                  >
                    Rebuild UMAP reference next run
                  </button>
                )}
                {umapRebuildRequested && <p className="umap-rebuild-pending" role="status">The next analysis will refit and replace each selected model's reference frame.</p>}
              </div>
            )}
          </section>

          <div className="visualize-run-actions">
            {error && <div className="alert alert-error" role="alert">{error}</div>}
            {notice && <div className="alert alert-info" role="status">{notice}</div>}
            {!busy && runRequirement && <p className="visualize-run-requirement" id="run-requirement">{runRequirement}</p>}
            <button className="run-button" type="button" onClick={runAnalysis}
              aria-describedby={!busy && runRequirement ? "run-requirement" : undefined}
              disabled={busy || objectPolicyTuning || loadingModels || Boolean(runRequirement)}>
              <span aria-hidden="true">{busy ? "◌" : "▶"}</span>
              {busy ? "Analysis running" : "Run analysis"}
            </button>
            {busy && <button className="cancel-button" type="button" onClick={cancelAnalysis}
              disabled={!job?.can_cancel || job.state === "cancelling"}>Cancel analysis</button>}
          </div>
        </aside>

        <main className="results-area" aria-labelledby="visualize-heading">
          <div className="results-header">
            <div>
              <h1 id="visualize-heading" ref={visualizeHeading} tabIndex={-1}>{run ? "Embedding distribution" : "Visualize embeddings"}</h1>
              <p>{run && currentView ? run.records.length.toLocaleString() + (run.unit === "object" ? " objects" : " images") + " · " + activeModelId + " · " + (projectionOptions.find(({ value }) => value === currentView.method)?.label || currentView.method.toUpperCase()) : "Explore the structure of a local image collection."}</p>
            </div>
            {run && <div className={`run-badge${displayingPreviousRun || setupChanged ? " run-badge-previous" : ""}`} aria-live="polite">
              <span className="badge-dot" /> {displayingPreviousRun ? "Previous result" : setupChanged ? "Setup changed · rerun to update" : "Result ready"}
            </div>}
          </div>

          <RunReviewNavigation active={activeTool} canReview={canReviewRun} hasDiagnostics={hasDiagnostics} onNavigate={navigateTo} />

          {run?.umap_reference?.enabled && currentView?.method === "umap" && (
            <div className="umap-reference-result" data-testid="umap-reference-result" role="status">
              {run.umap_reference.by_model[activeModelId]?.refitted
                ? `UMAP reference fitted for ${activeModelId}.`
                : run.umap_reference.by_model[activeModelId]
                  ? `UMAP reference reused for ${activeModelId}; ${run.umap_reference.by_model[activeModelId].new_points} new point(s) transformed.`
                  : `UMAP reference was unavailable for ${activeModelId}. Check the run warning.`}
            </div>
          )}

          {busy && (
            <div className="progress-card" data-testid="job-status" role="status">
              <div className="progress-row"><span>{job?.message || "Preparing analysis"}</span><strong>{Math.round(job?.percent || 0)}%</strong></div>
              <div className="progress-track" role="progressbar" aria-label="Analysis progress" aria-valuenow={Math.round(job?.percent || 0)}><div className="progress-fill" style={{ width: Math.max(3, job?.percent || 0) + "%" }} /></div>
              <div className="progress-foot">{job?.done || 0} / {job?.total || "—"} model-{analysisUnit === "object" ? "object" : "image"} embeddings</div>
            </div>
          )}
          {!busy && !displayingPreviousRun && job?.state === "completed" && job.run_id === currentRunId && <div className="completion-label" data-testid="job-status"><span className="completion-check">✓</span> Completed</div>}
          {!busy && job?.state === "cancelled" && <div className="completion-label" data-testid="job-status">Cancelled</div>}

          {run && currentView ? (
            <>
            <div className="result-grid">
              <section className="plot-card">
                <div className="plot-toolbar">
                  <div className="plot-title"><span className="chart-glyph" aria-hidden="true">⊙</span><div><h2>{run.unit === "object" ? "Object embeddings" : "Image embeddings"}</h2><small>Select a point to inspect its source{run.unit === "object" ? " object" : ""}</small></div></div>
                  <div className="filters">
                    <label><span>Model</span><select aria-label="Display model" value={activeModelId} onChange={(event) => selectActiveModel(event.target.value)}>{run.models.map((model) => <option key={model}>{model}</option>)}</select></label>
                    <label><span>Method</span><select aria-label="Display method" value={currentView.method} onChange={(event) => setActiveMethod(event.target.value as ProjectionMethod)}>{activeViews.map((view) => <option key={view.method} value={view.method}>{projectionOptions.find((option) => option.value === view.method)?.label || view.method}</option>)}</select></label>
                    <label><span>Split</span><select aria-label="Filter by split" value={splitFilter} onChange={(event) => setSplitFilter(event.target.value)}><option value="all">All splits</option>{splits.map((split) => <option key={split}>{split}</option>)}</select></label>
                  </div>
                </div>
                <div className="plot-subtoolbar">
                  <label><span>Class</span><select aria-label="Filter by class" value={labelFilter} onChange={(event) => setLabelFilter(event.target.value)}><option value="all">All classes</option>{labels.map((label) => <option key={label}>{label}</option>)}</select></label>
                  {canShowDisagreement && <label><span>Color by</span><select aria-label="Color embedding by" value={plotColorBy} onChange={(event) => setPlotColorBy(event.target.value === "disagreement" ? "disagreement" : "class")}>
                    <option value="class">Class</option><option value="disagreement">標籤分歧</option>
                  </select></label>}
                  <div className="dimension-switch" role="group" aria-label="Projection dimension">
                    <button type="button" data-testid="dimension-2d" aria-pressed={dimension === 2} onClick={() => setDimension(2)}>2D</button>
                    <button type="button" data-testid="dimension-3d" aria-pressed={dimension === 3} onClick={() => setDimension(3)}>3D</button>
                  </div>
                </div>
                <div className="visualize-result-tools" aria-label="Selection actions" role="group">
                  <span className="visualize-visible-count">{currentRecords.length.toLocaleString()} of {currentView.points.length.toLocaleString()} visible</span>
                  <span className="visualize-selection-count" data-testid="selection-count" aria-live="polite">{selectedIndices.length} selected</span>
                  {filteredSelectionCount > 0 && <span>{filteredSelectionCount} outside filters</span>}
                  {selectedIndices.length > 0 && <button type="button" data-testid="add-selection-to-curation" className="add-curation-selection" disabled={addingToCuration || !currentRunId} onClick={() => void addSelectedToCuration()}>{addingToCuration ? "Adding…" : "Add selected to curation"}</button>}
                  {selectedIndices.length > 0 && <button type="button" className="clear-selection" onClick={clearSelection}>Clear selection</button>}
                </div>
                {currentRecords.length > 0 && useDisagreement && !disagreement && <div className="empty-filter"><div>
                  {currentDisagreement ? <>
                    <p role="alert">Label disagreement is unavailable for this result.</p>
                    <button type="button" className="workspace-secondary" onClick={() => setDisagreementResponse(null)}>Retry label disagreement</button>
                  </> : <p role="status">Loading label disagreement…</p>}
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
                  <p>No images match these filters.</p>
                  <button type="button" className="workspace-secondary" onClick={() => { setLabelFilter("all"); setSplitFilter("all"); }}>Reset class and split filters</button>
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
                          aria-label="KMeans block count"
                          data-testid="kmeans-count"
                          onChange={(event) => setBlockCount(Number(event.target.value))}
                        />
                      </label>
                      <label>
                        <span>進入 3D 區塊</span>
                        <select
                          aria-label="Enter KMeans block"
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
                {disagreement && <div className="plot-legend visualize-legend visualize-disagreement-legend" role="group" aria-label="Label disagreement legend" data-testid="visualize-disagreement-legend">
                  <div className="visualize-disagreement-scale"><strong>分歧</strong>
                    <div className="visualize-disagreement-ramp" style={{ backgroundImage: `linear-gradient(to right, ${disagreementColorscale.map(([, color]) => color).join(", ")})` }} aria-hidden="true" />
                    <span className="visualize-disagreement-ticks"><span>0</span><span>0.5</span><span>1</span></span>
                  </div>
                  <span><i className="visualize-disagreement-line-key" aria-hidden="true" />相鄰異類</span>
                  <small>分歧是原始特徵中 {disagreement.k} 個近鄰的異類比例。紅線連接不同類的最近鄰。</small>
                </div>}
                {!useDisagreement && <div className="plot-legend visualize-legend" role="group" aria-label="Class and split legend">
                  <div className="visualize-legend-group" role="group" aria-label="Classes by color">
                    <strong>Class</strong>
                    {labels.map((label) => <span key={label}><i style={{ background: plotClassColors.get(label) }} />{label}</span>)}
                  </div>
                  <div className="visualize-legend-group" role="group" aria-label="Splits by shape">
                    <strong>Split</strong>
                    {splits.map((split) => <span key={split}><i className={`visualize-legend-symbol ${splitSymbol(split)}`} aria-hidden="true" />{split}</span>)}
                  </div>
                </div>}
                {selectedIndices.length > 0 && (
                  <section className="selection-gallery" data-testid="selection-gallery" aria-label="Selected image thumbnails">
                    <div className="selection-gallery-heading">
                      <strong>Selected images</strong><span>{selectedIndices.length}</span>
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
                  </section>
                )}
              </section>

              <section className="detail-card" aria-labelledby="selected-source-title">
                <div className="detail-card-heading"><div><h2 id="selected-source-title">{selectedRecord ? (run.unit === "object" ? "Selected object" : "Selected image") : "Select a point"}</h2></div><span className="detail-count">{selectedRecord ? "#" + (selectedRecord.index + 1) : "—"}</span></div>
                {selectedRecord && run ? (
                  <>
                    <div className="image-preview"><div className="image-stage"><img
                      data-testid="selected-image"
                      src={selectedImageUrl}
                      alt={selectedRecord.filename}
                    />{run.unit === "object" && selectedRecord.bbox && <svg data-testid="selected-object-bbox" aria-label="Selected object bounding box" viewBox="0 0 1 1" preserveAspectRatio="none"><rect x={selectedRecord.bbox[0] - selectedRecord.bbox[2] / 2} y={selectedRecord.bbox[1] - selectedRecord.bbox[3] / 2} width={selectedRecord.bbox[2]} height={selectedRecord.bbox[3]} /></svg>}</div></div>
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
                          aria-label="Show annotation boxes"
                          checked={showAnnotationOverlay}
                          onChange={(event) => setShowAnnotationOverlay(event.target.checked)}
                        />
                        <span>Show annotation boxes</span>
                      </label>
                    )}
                    <div className="metadata-list">
                      <div><span>Class</span><strong>{selectedRecord.label}</strong></div>
                      <div><span>Split</span><strong>{selectedRecord.split}</strong></div>
                      {run.unit === "object" && <>
                        <div><span>Object</span><strong data-testid="selected-object-index">{(selectedRecord.obj_index ?? 0) + 1}</strong></div>
                        <div><span>Box (cx, cy, w, h)</span><strong data-testid="selected-object-box">{selectedRecord.bbox?.map((value) => value.toFixed(3)).join(", ")}</strong></div>
                      </>}
                      <div><span>Model</span><strong>{activeModelId}</strong></div>
                      <div><span>Method</span><strong>{currentView.method.toUpperCase()}</strong></div>
                    </div>
                    <button
                      type="button"
                      className="similar-start-button"
                      data-testid="open-diagnostics-reference"
                      onClick={() => openDiagnosticsReference(selectedRecord.index)}
                    >
                      Open diagnostics reference
                    </button>
                    {canSearchSimilar && (
                      <button
                        type="button"
                        className="similar-start-button"
                        data-testid="similar-start"
                        onClick={() => startSimilarSearch(selectedRecord.index)}
                      >
                        Find similar images
                      </button>
                    )}
                    {canSearchSimilar && similarChain.length > 0 && (
                      <section className="similar-panel" data-testid="similar-panel" aria-label="Similar images">
                        <div className="similar-heading">
                          <div><div className="eyebrow">IMAGE SEARCH</div><h4>Similar images</h4></div>
                          <button type="button" aria-label="Close similar search" onClick={closeSimilarSearch}>×</button>
                        </div>
                        <div className="similar-chain" aria-label="Query history">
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
                          Query: {run.records[similarQueryIndex ?? selectedRecord.index]?.filename}. Cosine distance is sorted ascending.
                        </p>
                        <label className="similar-k-field">
                          <span>Results (k)</span>
                          <input
                            aria-label="Similar result count"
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
                        {similarLoading && <div className="similar-status" role="status">Searching {activeModelId} embeddings…</div>}
                        {similarError && <div className="similar-error" role="alert">{similarError}</div>}
                        {!similarLoading && similarResults && (
                          <>
                            <div className="similar-status" data-testid="similar-status">
                              {similarResults.results.length} result(s) · {similarResults.model_id}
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
                                      aria-label={`Use ${record.filename} as query`}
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
                                      Add to Curation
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
                              Export query and results CSV
                            </button>
                          </>
                        )}
                      </section>
                    )}
                  </>
                ) : (
                  <div className="detail-empty"><div className="image-placeholder" aria-hidden="true">▧</div><p>Select a point in the scatter plot to preview the matching image and its metadata.</p></div>
                )}
              </section>
            </div>
            {run.mode === "classifier" && run.unit === "image" && (
              <section className="search-workspace" data-testid="search-review-workspace" aria-label="Text search and duplicate review">
                <div className="search-workspace-heading">
                  <div><div className="eyebrow">IMAGE DISCOVERY</div><h3>Text search and duplicate review</h3></div>
                  <span>Cosine and dHash matches are review candidates, not automatic decisions.</span>
                </div>
                <div className="search-tool-grid">
                  <section className="search-tool-card" aria-label="Text search">
                    <div className="search-tool-title"><div><div className="eyebrow">CHINESE-CLIP</div><h4>Search by text</h4></div></div>
                    <p className="search-tool-note">繁體與簡體中文查詢會沿用 Chinese-CLIP 文字塔；英文亦可查詢。</p>
                    <form className="search-form" onSubmit={(event) => void searchByText(event)}>
                      <label>
                        <span>Text query</span>
                        <input
                          aria-label="Chinese-CLIP text query"
                          value={textQuery}
                          maxLength={512}
                          placeholder="例如：斑馬、夜間反光、zebra"
                          onChange={(event) => setTextQuery(event.target.value)}
                        />
                      </label>
                      <label className="search-count-field">
                        <span>Results</span>
                        <input
                          aria-label="Text result count"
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
                    {!canSearchText && <p className="search-tool-note" role="status">Run Chinese-CLIP image embeddings and select that model above to enable text search.</p>}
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
                                  <button type="button" aria-label={`Use ${record.filename} as visual search query`} onClick={() => startSimilarSearch(index)}>Find similar images</button>
                                  <button
                                    type="button"
                                    className="result-curation-button"
                                    data-testid={`curate-text-${index}`}
                                    disabled={addingToCuration || !currentRunId}
                                    onClick={() => void addRecordsToCuration([index], "search", { [index]: distance })}
                                  >
                                    Add to Curation
                                  </button>
                                </article>
                              );
                            })}
                          </div>
                        ) : <p className="search-tool-note">No matching images were found.</p>}
                        <button type="button" className="search-export-button" data-testid="text-search-export" onClick={() => void exportTextSearch()}>Export text-search CSV</button>
                      </>
                    )}
                  </section>

                  <section className="search-tool-card" aria-label="Duplicate review">
                    <div className="search-tool-title"><div><div className="eyebrow">REVIEW CANDIDATES</div><h4>Duplicates and split leakage</h4></div></div>
                    <p className="search-tool-note">dHash finds visual near-copies; embedding finds semantic near-duplicates. Review each pair before taking action.</p>
                    <div className="duplicate-controls">
                      <label>
                        <span>Method</span>
                        <select aria-label="Duplicate method" value={duplicateMethod} onChange={(event) => setDuplicateMethod(event.target.value as "phash" | "embedding")}>
                          <option value="phash">dHash (visual)</option>
                          <option value="embedding">Embedding (semantic)</option>
                        </select>
                      </label>
                      {duplicateMethod === "phash" ? (
                        <label>
                          <span>Hamming ≤ {duplicateHamming}</span>
                          <input aria-label="dHash distance threshold" type="range" min={0} max={16} value={duplicateHamming} onChange={(event) => setDuplicateHamming(Number(event.target.value))} />
                        </label>
                      ) : (
                        <label>
                          <span>Cosine ≤ {duplicateDistance.toFixed(2)}</span>
                          <input aria-label="Embedding distance threshold" type="range" min={0} max={0.5} step={0.01} value={duplicateDistance} onChange={(event) => setDuplicateDistance(Number(event.target.value))} />
                        </label>
                      )}
                      <label className="duplicate-cross-split">
                        <input type="checkbox" aria-label="Only cross-split pairs" checked={duplicateCrossSplit} onChange={(event) => setDuplicateCrossSplit(event.target.checked)} />
                        <span>Only cross-split pairs</span>
                      </label>
                      <button type="button" onClick={() => void scanDuplicateCandidates()} disabled={duplicateLoading || busy}>
                        {duplicateLoading ? "Scanning…" : "Scan candidates"}
                      </button>
                    </div>
                    {duplicateError && <div className="search-error" role="alert">{duplicateError}</div>}
                    {duplicateLoading && <div className="search-status" role="status">Comparing {duplicateMethod === "phash" ? "perceptual hashes" : `${activeModelId} embeddings`}…</div>}
                    {!duplicateLoading && duplicateResults && (
                      <>
                        <div className="search-status" data-testid="duplicate-status" role="status">
                          {duplicateResults.results.length} pair(s) · {duplicateResults.method === "phash" ? "dHash" : duplicateResults.model_id + " embedding"}
                          {duplicateResults.method === "phash" ? ` · Hamming ≤ ${duplicateScanUsed?.max_hamming}` : ` · cosine ≤ ${duplicateScanUsed?.max_distance?.toFixed(2)}`}
                          {duplicateResults.cross_split_only ? " · cross-split only" : " · all splits"}
                        </div>
                        {duplicateResults.results.length ? (
                          <div className="duplicate-results">
                            {duplicateResults.results.slice(0, 50).map(({ left_index, right_index, distance }) => {
                              return (
                                <article className="duplicate-pair" data-testid="duplicate-result" data-pair={`${left_index}-${right_index}`} key={`${left_index}-${right_index}`}>
                                  {[left_index, right_index].map((index) => {
                                    const record = run.records[index];
                                    return (
                                      <button type="button" className="duplicate-image" key={index} onClick={() => { setRankedViewerContext(null); setSelectedIndex(index); }} title={`Open ${record.filename}`}>
                                        <img src={`/api/v1/runs/${encodeURIComponent(currentRunId || "")}/images/${index}/thumbnail`} alt="" loading="lazy" />
                                        <strong>{record.filename}</strong>
                                        <small>{record.label} · {record.split}</small>
                                      </button>
                                    );
                                  })}
                                  <span className="duplicate-distance">d={duplicateMethod === "phash" ? distance : distance.toFixed(4)}</span>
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
                                    Add pair to Curation
                                  </button>
                                </article>
                              );
                            })}
                          </div>
                        ) : <p className="search-tool-note">No duplicate candidates under the current settings.</p>}
                        {duplicateResults.results.length > 0 && <button type="button" className="search-export-button" data-testid="duplicate-export" onClick={() => void exportDuplicateCandidates()}>Export candidate pairs CSV</button>}
                        {duplicateResults.results.length > 0 && (
                          <div className="duplicate-handoff-controls" data-testid="duplicate-handoff-controls">
                            <label>
                              <input
                                type="checkbox"
                                aria-label="Include previously reviewed images"
                                checked={duplicateIncludeHandled}
                                onChange={(event) => setDuplicateIncludeHandled(event.target.checked)}
                              />
                              <span>Include previously reviewed images</span>
                            </label>
                            <label>
                              <input
                                type="checkbox"
                                aria-label="Record as a new duplicate review round"
                                checked={duplicateNewRound}
                                onChange={(event) => setDuplicateNewRound(event.target.checked)}
                              />
                              <span>Record as a new round</span>
                            </label>
                            {!duplicateNewRound && duplicateRounds.length > 0 && (
                              <label>
                                <span>Round to continue</span>
                                <select aria-label="Duplicate review round to continue" value={duplicateRoundId} onChange={(event) => setDuplicateRoundId(event.target.value)}>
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
                              {duplicateHandoffLoading ? "Preparing review…" : "Send pairs to Labeling"}
                            </button>
                          </div>
                        )}
                        {duplicateHandoff && (
                          <p className="search-status" data-testid="duplicate-handoff-status" role="status">
                            Saved {duplicateHandoff.pair_count} pair(s) with {duplicateHandoff.sent} unique image(s) to the Labeling inbox · round {duplicateHandoff.round_id}
                            {duplicateHandoff.skipped_pairs ? ` · skipped ${duplicateHandoff.skipped_pairs} pair(s) already handled` : ""}
                            {duplicateHandoff.skipped_handled ? ` · ${duplicateHandoff.skipped_handled} previously handled image(s) excluded` : ""}
                          </p>
                        )}
                      </>
                    )}
                  </section>
                </div>
              </section>
            )}
            {run.records.length >= 3 && (
              <section className="ranking-workspace" data-testid="ranking-workspace" aria-label="Review ranking">
                <div className="search-workspace-heading">
                  <div><div className="eyebrow">REVIEW CLUES</div><h3>Outlier and label-disagreement ranking</h3></div>
                  <label className="ranking-criterion">
                    <span>Rank by</span>
                    <select
                      aria-label="Ranking criterion"
                      data-testid="ranking-criterion"
                      value={rankingMetric}
                      onChange={(event) => setRankingMetric(event.target.value as RankingMetric)}
                    >
                      <option value="outlier">Outlier distance</option>
                      <option value="disagreement">Label disagreement</option>
                    </select>
                  </label>
                </div>
                <p className="ranking-caveat" data-testid="ranking-interpretation">
                  Higher values are review clues only. They do not determine image quality or confirm a labeling error.
                </p>
                {rankingError && <div className="search-error" role="alert">{rankingError}</div>}
                {rankingLoading && <div className="search-status" role="status" data-testid="ranking-loading">Calculating ranking…</div>}
                {!rankingLoading && rankingResults && (
                  <>
                    <div className="search-status" role="status" data-testid="ranking-status">
                      {rankingResults.results.length} record(s) · {rankingResults.model_id} · k={rankingResults.k} · highest first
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
                                aria-label={`Open rank ${rank}: ${record.filename}`}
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
                                Add to Curation
                              </button>
                            </article>
                          );
                        })}
                      </div>
                    ) : (
                      <p className="search-tool-note">No records match the current class and split filters.</p>
                    )}
                    <div className="ranking-actions">
                      {rankingVisibleCount < rankingResults.results.length && (
                        <button type="button" onClick={() => setRankingVisibleCount((count) => count + 24)}>
                          Show more ({rankingResults.results.length - rankingVisibleCount} remaining)
                        </button>
                      )}
                      <button type="button" data-testid="ranking-export" onClick={() => void exportRanking()}>
                        Export ranked CSV
                      </button>
                    </div>
                  </>
                )}
              </section>
            )}
            </>
          ) : (
            <VisualizeStart busy={busy} cancelled={job?.state === "cancelled"} failed={Boolean(error)}
              folderAdded={hasFolders} canOpenFolder={!objectPolicyTuning} onOpenFolder={openSetupFromCanvas} onNavigate={navigateTo} />
          )}
        </main>
      </div>
      }
      </div>
    </div>
  );
}

import { lazy, Suspense, useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import "./comparisonCharts.css";
import { useChartWidth } from "./useChartWidth";
import {
  api,
  type ComparisonBlocks,
  type ComparisonPoint,
  type ComparisonCurationSelection,
  type ComparisonObjectPolicy,
  type ComparisonProjection,
  type ComparisonRecord,
  type ComparisonRun,
  type DriftRow,
  type JobStatus,
  type ModelOption,
  type ProjectionMethod,
} from "./api";

const LazyCompareScatter3D = lazy(() => import("./CompareScatter3D"));
const policyResolutions = [168, 196, 224, 280, 336, 392, 448] as const;
const defaultObjectPolicy: ComparisonObjectPolicy = { pad: 0.12, target_res: 224, head: "cls" };
const objectSizeBuckets = ["<32", "32-96", "96-224", ">224"] as const;
const methods: Array<{ value: ProjectionMethod; label: string }> = [
  { value: "pca", label: "PCA" },
  { value: "tsne", label: "t-SNE" },
  { value: "umap", label: "UMAP" },
  { value: "lda", label: "LDA (supervised)" },
  { value: "sumap", label: "Supervised UMAP" },
];
const narrowComparison = "(max-width: 800px)";
type Side = "a" | "b";
type PointRef = { group: "A" | "B"; index: number };
export type ComparisonGroups = Record<PointRef["group"], { name: string; color: string; symbol: "circle" | "square" }>;
type ProjectionResult = { key: string; data: ComparisonProjection | null; error: string };
type BlockResult = { key: string; blockId: number | null; layout: ComparisonBlocks; error: string };
const tickFormat = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 3 });
const scientificTickFormat = new Intl.NumberFormat("en-US", { notation: "scientific", maximumSignificantDigits: 3 });

function formatTick(value: number) {
  const magnitude = Math.abs(value);
  if (magnitude < 1e-12) return "0";
  return (magnitude < 0.001 || magnitude >= 100000 ? scientificTickFormat : tickFormat).format(value);
}

function pointKey(point: PointRef) {
  return point.group + ":" + point.index;
}

function chartGeometry(points: ComparisonPoint[], width: number, height: number) {
  const left = 80, right = width - 28, top = 18, bottom = height - 54;
  const tickCount = width < 440 ? 4 : 5;
  const range = points.reduce((bounds, point) => ({
    xMin: Math.min(bounds.xMin, point.x),
    xMax: Math.max(bounds.xMax, point.x),
    yMin: Math.min(bounds.yMin, point.y),
    yMax: Math.max(bounds.yMax, point.y),
  }), { xMin: 0, xMax: 0, yMin: 0, yMax: 0 });
  const xPad = (range.xMax - range.xMin || 1) * 0.07;
  const yPad = (range.yMax - range.yMin || 1) * 0.07;
  const xMin = range.xMin - xPad;
  const yMin = range.yMin - yPad;
  const xSpan = range.xMax + xPad - xMin;
  const ySpan = range.yMax + yPad - yMin;
  return {
    bounds: { left, right, top, bottom },
    coordinates: new Map(points.map((point) => [pointKey(point), {
      x: left + ((point.x - xMin) / xSpan) * (right - left),
      y: bottom - ((point.y - yMin) / ySpan) * (bottom - top),
    }])),
    ticks: Array.from({ length: tickCount }, (_, index) => {
      const step = index / (tickCount - 1);
      return {
        x: left + step * (right - left), y: bottom - step * (bottom - top),
        xLabel: formatTick(xMin + step * xSpan), yLabel: formatTick(yMin + step * ySpan),
      };
    }),
  };
}

function CompareScatter2D({
  points,
  groups,
  blockId,
  axisTitles = ["Component 1", "Component 2"],
  selected,
  onSelect,
  onSelectMany,
}: {
  points: ComparisonPoint[];
  groups: ComparisonGroups;
  blockId?: number;
  axisTitles?: readonly [string, string];
  selected: string[];
  onSelect: (point: ComparisonPoint, additive: boolean) => void;
  onSelectMany: (points: ComparisonPoint[], additive: boolean) => void;
}) {
  const { ref: plotRef, width } = useChartWidth(860);
  const height = Math.max(300, Math.min(600, Math.round(width * 480 / 860)));
  const { coordinates, ticks, bounds: { left, right, top, bottom } } = useMemo(() => chartGeometry(points, width, height), [points, width, height]);
  const [keyboardPoint, setKeyboardPoint] = useState<string | null>(null);
  const tabbablePoint = keyboardPoint && coordinates.has(keyboardPoint) ? keyboardPoint : points[0] ? pointKey(points[0]) : null;
  const testPrefix = blockId === undefined ? "comparison" : "comparison-block";
  const origin = useRef<{
    pointerId: number;
    x: number;
    y: number;
    startX: number;
    startY: number;
    additive: boolean;
  } | null>(null);
  const dragged = useRef(false);
  const [box, setBox] = useState<{ x: number; y: number; w: number; h: number } | null>(null);

  function onPointKeyDown(event: ReactKeyboardEvent<SVGGElement>, position: number) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onSelect(points[position], event.ctrlKey || event.metaKey);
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
    const target = points[next];
    plotRef.current?.querySelector<SVGGElement>(`[data-group="${target.group}"][data-index="${target.index}"]`)?.focus();
  }

  function toViewBox(svg: SVGSVGElement, clientX: number, clientY: number) {
    const transform = svg.getScreenCTM();
    return transform && new DOMPoint(clientX, clientY).matrixTransform(transform.inverse());
  }

  function onPointerDown(event: React.PointerEvent<SVGSVGElement>) {
    if (event.button !== 0 || !event.isPrimary) return;
    const p = toViewBox(event.currentTarget, event.clientX, event.clientY);
    if (!p) return;
    origin.current = {
      pointerId: event.pointerId,
      x: p.x,
      y: p.y,
      startX: event.clientX,
      startY: event.clientY,
      additive: event.ctrlKey || event.metaKey,
    };
    dragged.current = false;
    if (event.target instanceof Element) {
      event.target.setPointerCapture(event.pointerId);
    }
  }

  function onPointerMove(event: React.PointerEvent<SVGSVGElement>) {
    if (origin.current?.pointerId !== event.pointerId) return;
    if (Math.hypot(event.clientX - origin.current.startX, event.clientY - origin.current.startY) > 7) {
      dragged.current = true;
    }
    if (!dragged.current) return;
    const p = toViewBox(event.currentTarget, event.clientX, event.clientY);
    if (!p) return;
    setBox({
      x: Math.min(origin.current.x, p.x),
      y: Math.min(origin.current.y, p.y),
      w: Math.abs(p.x - origin.current.x),
      h: Math.abs(p.y - origin.current.y),
    });
  }

  function onPointerUp(event: React.PointerEvent<SVGSVGElement>) {
    if (origin.current?.pointerId !== event.pointerId) return;
    const start = origin.current;
    const p = toViewBox(event.currentTarget, event.clientX, event.clientY);
    if (dragged.current && p) {
      const selection = {
        x: Math.min(start.x, p.x),
        y: Math.min(start.y, p.y),
        w: Math.abs(p.x - start.x),
        h: Math.abs(p.y - start.y),
      };
      const picked = points.filter((point) => {
        const at = coordinates.get(pointKey(point));
        return at && at.x >= selection.x && at.x <= selection.x + selection.w
          && at.y >= selection.y && at.y <= selection.y + selection.h;
      });
      if (picked.length) onSelectMany(picked, start.additive);
    }
    origin.current = null;
    setBox(null);
    window.setTimeout(() => { dragged.current = false; }, 0);
  }

  function onPointerCancel(event: React.PointerEvent<SVGSVGElement>) {
    if (origin.current?.pointerId !== event.pointerId) return;
    origin.current = null;
    dragged.current = false;
    setBox(null);
  }

  return (
    <div className="plot-frame" data-testid={`${testPrefix}-plot-2d`}>
      <svg
        className="scatter compare-scatter comparison-chart"
        ref={plotRef}
        viewBox={`0 0 ${width} ${height}`}
        role="group"
        aria-label={`${groups.A.name} and ${groups.B.name} embedding comparison scatter plot${blockId === undefined ? "" : `, block ${blockId}`}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerCancel}
      >
        <rect width={width} height={height} fill="transparent" aria-hidden="true" />
        <g aria-hidden="true">
          {ticks.map(({ x, y, xLabel, yLabel }) => (
            <g key={x}>
              <line className="comparison-chart-grid" x1={x} y1={top} x2={x} y2={bottom} />
              <line className="comparison-chart-grid" x1={left} y1={y} x2={right} y2={y} />
              <text className="comparison-chart-tick" x={x} y={bottom + 19} textAnchor="middle">{xLabel}</text>
              <text className="comparison-chart-tick" x={left - 8} y={y} dominantBaseline="middle" textAnchor="end">{yLabel}</text>
            </g>
          ))}
          <path className="comparison-chart-axis" d={`M ${left} ${top} V ${bottom} H ${right}`} />
        </g>
        <text className="comparison-chart-label" x={(left + right) / 2} y={height - 13} textAnchor="middle">{axisTitles[0]}</text>
        <text className="comparison-chart-label" transform={`translate(16 ${(top + bottom) / 2}) rotate(-90)`} textAnchor="middle">{axisTitles[1]}</text>
        {points.map((point, position) => {
          const key = pointKey(point);
          const at = coordinates.get(key);
          if (!at) return null;
          const active = selected.includes(key);
          const group = groups[point.group];
          return (
            <g
              key={key}
              role="button"
              tabIndex={key === tabbablePoint ? 0 : -1}
              aria-label={`Select ${point.filename} from group ${point.group}`}
              data-testid={`${testPrefix}-point`}
              data-group={point.group}
              data-index={point.index}
              className={"point " + (active ? "point-active" : "")}
              transform={`translate(${at.x} ${at.y})`}
              aria-pressed={active}
              onFocus={() => setKeyboardPoint(key)}
              onClick={(event) => {
                event.stopPropagation();
                if (!dragged.current) onSelect(point, event.ctrlKey || event.metaKey);
              }}
              onKeyDown={(event) => onPointKeyDown(event, position)}
            >
              <title>{`${group.name} · ${point.filename}`}</title>
              {active && <circle r={11} className="point-selection-ring" />}
              {group.symbol === "circle" ? <circle r={6} fill={group.color} /> : <rect x={-5} y={-5} width={10} height={10} rx={1} fill={group.color} />}
            </g>
          );
        })}
        {box && <rect x={box.x} y={box.y} width={box.w} height={box.h} className="selection-box" />}
      </svg>
      <div className="chart-hint">Ctrl/⌘-click to add or remove a point. Use Tab, then Arrow keys to move and Enter or Space to select.</div>
    </div>
  );
}

function FolderList({
  side,
  folders,
  draft,
  setDraft,
  add,
  remove,
  choose,
  disabled,
}: {
  side: Side;
  folders: string[];
  draft: string;
  setDraft: (value: string) => void;
  add: () => void;
  remove: (path: string) => void;
  choose: () => void;
  disabled: boolean;
}) {
  const title = side === "a" ? "Folder A" : "Folder B";
  return (
    <section className="compare-folder-section">
      <div className="section-heading"><h2>{title}</h2></div>
      <button className="host-picker" type="button" onClick={choose} disabled={disabled}>
        Choose {title} from device
      </button>
      <label className="field-label" htmlFor={`compare-${side}-folder`}>Image folder</label>
      <div className="folder-input-row">
        <input
          id={`compare-${side}-folder`}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => event.key === "Enter" && add()}
          placeholder="Paste a local folder path"
          autoComplete="off"
          disabled={disabled}
        />
        <button type="button" className="add-folder" onClick={add} aria-label={`Add ${title}`} disabled={disabled}>+</button>
      </div>
      {folders.length > 0 && (
        <ul className="folder-list" aria-label={`${title} folders`}>
          {folders.map((folder) => (
            <li key={folder} title={folder}>
              <span className="folder-chip-dot" />
              <span className="folder-chip-name">{folder.split(/[\\/]/).filter(Boolean).at(-1) || folder}</span>
              <button type="button" aria-label={`Remove ${folder}`} onClick={() => remove(folder)} disabled={disabled}>×</button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function selectedRecord(
  point: PointRef | null,
  run: ComparisonRun,
): { record: ComparisonRecord; side: Side } | null {
  if (!point) return null;
  const side: Side = point.group === "A" ? "a" : "b";
  const record = (side === "a" ? run.records_a : run.records_b)[point.index];
  return record ? { record, side } : null;
}

function uniqueRecords(points: ComparisonPoint[], run: ComparisonRun, side: Side) {
  const group = side === "a" ? "A" : "B";
  const relevant = points.filter((point) => point.group === group);
  const source = side === "a" ? run.records_a : run.records_b;
  const seen = new Set<string>();
  return relevant.flatMap((point) => {
    const record = source[point.index];
    if (!record || seen.has(record.source_id)) return [];
    seen.add(record.source_id);
    return [{ point, record }];
  }).slice(0, 60);
}

function ImageCard({
  runId,
  side,
  record,
  point,
  onSelect,
}: {
  runId: string;
  side: Side;
  record: ComparisonRecord;
  point: ComparisonPoint;
  onSelect: () => void;
}) {
  const bbox = record.bbox;
  return (
    <button className="compare-image-card" type="button" onClick={onSelect} title={record.filename}>
      <span className="compare-image-canvas">
        <img src={api.comparisonImageUrl(runId, side, record.index)} alt={record.filename} loading="lazy" />
        {bbox && <i style={{ left: `${(bbox[0] - bbox[2] / 2) * 100}%`, top: `${(bbox[1] - bbox[3] / 2) * 100}%`, width: `${bbox[2] * 100}%`, height: `${bbox[3] * 100}%` }} />}
      </span>
      <strong>{record.filename}</strong>
      <small>{record.label}{record.score === null ? "" : ` · conf ${record.score.toFixed(2)}`}</small>
      <span className="sr-only">At {point.x.toFixed(2)}, {point.y.toFixed(2)}</span>
    </button>
  );
}

export default function CompareDistributions({
  models,
  loadingModels,
  connected,
  onCurationCountChange,
  onOpenCuration,
  onOpenGroupDiff,
}: {
  models: ModelOption[];
  loadingModels: boolean;
  connected: boolean;
  onCurationCountChange: (count: number) => void;
  onOpenCuration: () => void;
  onOpenGroupDiff: () => void;
}) {
  const [foldersA, setFoldersA] = useState<string[]>([]);
  const [foldersB, setFoldersB] = useState<string[]>([]);
  const [draftA, setDraftA] = useState("");
  const [draftB, setDraftB] = useState("");
  const [modelId, setModelId] = useState("");
  const [unit, setUnit] = useState<"object" | "whole">("object");
  const [classNamesText, setClassNamesText] = useState("");
  const [policyDraft, setPolicyDraft] = useState<ComparisonObjectPolicy>(defaultObjectPolicy);
  const [appliedObjectPolicy, setAppliedObjectPolicy] = useState<ComparisonObjectPolicy | null>(null);
  const [cropSettingsOpen, setCropSettingsOpen] = useState(() => !window.matchMedia(narrowComparison).matches);
  const [busy, setBusy] = useState(false);
  const [addingToCuration, setAddingToCuration] = useState(false);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [runId, setRunId] = useState("");
  const [run, setRun] = useState<ComparisonRun | null>(null);
  const [projectionResult, setProjectionResult] = useState<ProjectionResult | null>(null);
  const [selectedLabel, setSelectedLabel] = useState("");
  const [method, setMethod] = useState<ProjectionMethod>("sumap");
  const [dimension, setDimension] = useState<2 | 3>(2);
  const [blockCount, setBlockCount] = useState(12);
  const [selectedBlock, setSelectedBlock] = useState<{ key: string; id: number } | null>(null);
  const [blockResult, setBlockResult] = useState<BlockResult | null>(null);
  const [minConfidence, setMinConfidence] = useState(0);
  const [maxConfidence, setMaxConfidence] = useState(1);
  const [minShortPx, setMinShortPx] = useState(0);
  const [selectedPoints, setSelectedPoints] = useState<PointRef[]>([]);
  const [focus, setFocus] = useState<PointRef | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [curationFeedback, setCurationFeedback] = useState<{ message: string; complete: boolean } | null>(null);
  const resultHeading = useRef<HTMLHeadingElement>(null);

  function invalidateResult() {
    setRun(null);
    setRunId("");
    setProjectionResult(null);
    setSelectedLabel("");
    setSelectedPoints([]);
    setFocus(null);
    setJob(null);
    setNotice("");
    setError("");
    setCurationFeedback(null);
  }

  function applyManualObjectPolicy() {
    const policy = { ...policyDraft, pad: Number(policyDraft.pad.toFixed(2)) };
    setAppliedObjectPolicy(policy);
    invalidateResult();
    setNotice("Manual object settings applied. Run the comparison again to use them.");
  }

  function restoreAutomaticObjectPolicy() {
    setAppliedObjectPolicy(null);
    invalidateResult();
    setNotice("Automatic object tuning restored. Run the comparison again to retune.");
  }

  useEffect(() => {
    if (!modelId && models.length) {
      const preferred = models.find((model) => model.model_id === "dinov2_vits14") || models[0];
      setModelId(preferred.model_id);
    }
    if (modelId && !models.some((model) => model.model_id === modelId) && models.length) {
      setModelId(models[0].model_id);
    }
  }, [models, modelId]);

  useEffect(() => {
    const heading = resultHeading.current;
    if (!run || !window.matchMedia(narrowComparison).matches || !heading?.getClientRects().length) return;
    heading.focus({ preventScroll: true });
    heading.scrollIntoView({ block: "start" });
  }, [run]);

  const rows = run?.rows ?? [];
  const availableConfidence = Boolean(run?.unit === "object" && [...(run.records_a ?? []), ...(run.records_b ?? [])].some((record) => record.score !== null));
  const projectionKey = run && runId && selectedLabel
    ? JSON.stringify([runId, selectedLabel, method, dimension, minConfidence, maxConfidence, minShortPx]) : "";
  const currentProjection = projectionResult?.key === projectionKey ? projectionResult : null;
  const projection = currentProjection?.data ?? null;
  const projectionError = currentProjection?.error ?? "";
  const loadingProjection = Boolean(projectionKey && !currentProjection);

  useEffect(() => {
    if (!projectionKey) return;
    let active = true;
    api.projectComparison(runId, selectedLabel, method, dimension, {
      min_confidence: minConfidence,
      max_confidence: maxConfidence,
      min_short_px: minShortPx,
    }).then((value) => {
      if (active) setProjectionResult({ key: projectionKey, data: value, error: "" });
    }).catch((reason: unknown) => {
      if (active) {
        const error = reason instanceof Error ? reason.message : "The selected comparison view could not be projected.";
        setProjectionResult({ key: projectionKey, data: null, error });
      }
    });
    return () => { active = false; };
  }, [projectionKey, runId, selectedLabel, method, dimension, minConfidence, maxConfidence, minShortPx]);

  const maxBlockCount = Math.min(30, projection?.points.length || 1);
  const requestedBlockCount = Math.max(4, Math.min(blockCount, maxBlockCount));
  const blockRequest = useMemo(() => ({
    label: selectedLabel, method, k: requestedBlockCount,
    min_confidence: minConfidence, max_confidence: maxConfidence, min_short_px: minShortPx,
  }), [selectedLabel, method, requestedBlockCount, minConfidence, maxConfidence, minShortPx]);
  const blockKey = runId && dimension === 3 && !loadingProjection && projection?.dimension === 3
    ? JSON.stringify([runId, blockRequest]) : "";
  const selectedBlockId = selectedBlock?.key === blockKey ? selectedBlock.id : null;
  const currentBlockResult = blockResult?.key === blockKey ? blockResult : null;
  const blockCenters = currentBlockResult?.layout.centers ?? [];
  const hasDrilldown = selectedBlockId !== null && currentBlockResult?.blockId === selectedBlockId;

  useEffect(() => {
    if (!blockKey) return;
    let active = true;
    api.comparisonBlocks(runId, { ...blockRequest, block_id: selectedBlockId ?? undefined }).then((layout) => {
      if (active) setBlockResult({ key: blockKey, blockId: selectedBlockId, layout, error: "" });
    }).catch((reason: unknown) => {
      if (!active) return;
      const error = reason instanceof Error ? reason.message : "Could not locate the comparison blocks.";
      setBlockResult((current) => ({
        key: blockKey, blockId: selectedBlockId, error,
        layout: { centers: current?.key === blockKey ? current.layout.centers : [], drilldown_points: [] },
      }));
    });
    return () => { active = false; };
  }, [runId, blockKey, blockRequest, selectedBlockId]);

  function addFolder(side: Side) {
    const draft = side === "a" ? draftA : draftB;
    const path = draft.trim();
    if (!path) return;
    invalidateResult();
    if (side === "a") {
      setFoldersA((current) => current.includes(path) ? current : [...current, path]);
      setDraftA("");
    } else {
      setFoldersB((current) => current.includes(path) ? current : [...current, path]);
      setDraftB("");
    }
  }

  function addChosenFolder(side: Side, path: string) {
    if (side === "a") setFoldersA((current) => current.includes(path) ? current : [...current, path]);
    else setFoldersB((current) => current.includes(path) ? current : [...current, path]);
    invalidateResult();
  }

  async function chooseFolder(side: Side) {
    setError("");
    if (!window.cimHost?.chooseFile) {
      document.getElementById(`compare-${side}-folder`)?.focus();
      return;
    }
    try {
      const result = await window.cimHost.chooseFile();
      if (result.canceled) return;
      const chosen = result.paths?.length ? result.paths : result.path ? [result.path] : [];
      if (!chosen.length) throw new Error("The host did not return a folder path.");
      if (result.grant_id && chosen.length !== 1) {
        throw new Error("The NativeApp picker returned one folder permission for multiple folders. Choose one folder at a time.");
      }
      if (result.grant_id) api.rememberFolderGrant(chosen[0], result.grant_id);
      chosen.forEach((path) => addChosenFolder(side, path));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The folder picker failed.");
    }
  }

  async function runComparison() {
    const selectedA = [...foldersA];
    const selectedB = [...foldersB];
    if (draftA.trim() && !selectedA.includes(draftA.trim())) selectedA.push(draftA.trim());
    if (draftB.trim() && !selectedB.includes(draftB.trim())) selectedB.push(draftB.trim());
    if (!selectedA.length || !selectedB.length) {
      setError("Add at least one folder to both Folder A and Folder B.");
      return;
    }
    if (!modelId) {
      setError("Install a supported LV model to enable comparison.");
      return;
    }
    setError("");
    setNotice("");
    setCurationFeedback(null);
    setRun(null);
    setRunId("");
    setProjectionResult(null);
    setSelectedPoints([]);
    setFocus(null);
    setBusy(true);
    setJob(null);
    try {
      const created = await api.createComparisonJob({
        folders_a: selectedA,
        folder_grant_ids_a: api.folderGrantIds(selectedA),
        folders_b: selectedB,
        folder_grant_ids_b: api.folderGrantIds(selectedB),
        model_id: modelId,
        unit,
        class_names: classNamesText.split(/[\n,，]/).map((name) => name.trim()).filter(Boolean),
        ...(unit === "object" && appliedObjectPolicy ? { object_policy: appliedObjectPolicy } : {}),
      });
      setJob({
        job_id: created.job_id, state: "queued", phase: "queued", done: 0, total: 0,
        percent: 0, message: "Waiting to start", run_id: null, error: null, can_cancel: true,
      });
      let latest: JobStatus | null = null;
      for (let attempt = 0; attempt < 18_000; attempt += 1) {
        latest = await api.comparisonJob(created.job_id);
        setJob(latest);
        if (["completed", "failed", "cancelled"].includes(latest.state)) break;
        await new Promise((resolve) => window.setTimeout(resolve, 350));
      }
      if (!latest || !["completed", "failed", "cancelled"].includes(latest.state)) {
        throw new Error("The comparison is taking too long. Cancel it and retry with a smaller dataset.");
      }
      if (latest.state === "failed") throw new Error(latest.error?.message || "The comparison failed.");
      if (latest.state === "cancelled") {
        setNotice("Comparison cancelled. Update the folders or settings and try again.");
        return;
      }
      if (!latest.run_id) throw new Error("The worker completed without returning a comparison result.");
      const value = await api.comparison(latest.run_id);
      setRun(value);
      setRunId(latest.run_id);
      if (value.policy) setPolicyDraft(value.policy);
      setSelectedLabel(value.rows[0]?.label ?? "");
      setMethod("sumap");
      setDimension(2);
      setMinConfidence(0);
      setMaxConfidence(1);
      setMinShortPx(0);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The comparison failed.");
    } finally {
      setBusy(false);
    }
  }

  async function cancelComparison() {
    if (!job?.job_id) return;
    try {
      await api.cancelComparison(job.job_id);
      setJob((current) => current ? { ...current, state: "cancelling", message: "Cancellation requested" } : current);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not cancel the comparison.");
    }
  }

  function selectPoint(point: ComparisonPoint, additive: boolean) {
    const ref = { group: point.group, index: point.index };
    setFocus(ref);
    setSelectedPoints((current) => {
      if (!additive) return [ref];
      const key = pointKey(ref);
      return current.some((item) => pointKey(item) === key)
        ? current.filter((item) => pointKey(item) !== key)
        : [...current, ref];
    });
  }

  function selectMany(points: ComparisonPoint[], additive: boolean) {
    const refs = points.map(({ group, index }) => ({ group, index }));
    setFocus(refs[0] ?? null);
    setSelectedPoints((current) => {
      if (!additive) return refs;
      const merged = new Map(current.map((item) => [pointKey(item), item]));
      refs.forEach((item) => merged.set(pointKey(item), item));
      return [...merged.values()];
    });
  }

  async function addSelectedToCuration() {
    if (!runId || !selectedPoints.length || addingToCuration) return;
    setAddingToCuration(true);
    setCurationFeedback(null);
    try {
      const selections: ComparisonCurationSelection[] = selectedPoints.map(({ group, index }) => ({ group, index }));
      const result = await api.addComparisonCuration(runId, selections);
      onCurationCountChange(result.total);
      setCurationFeedback({ message: `Added ${result.added} image(s) to curation; skipped ${result.skipped} duplicate(s).`, complete: true });
    } catch (reason) {
      setCurationFeedback({ message: reason instanceof Error ? reason.message : "Could not add selected images to curation.", complete: false });
    } finally {
      setAddingToCuration(false);
    }
  }

  const focused = run ? selectedRecord(focus, run) : null;
  const groups: ComparisonGroups = {
    A: { name: run?.name_a || "Folder A", color: "#3498db", symbol: "circle" },
    B: { name: run?.name_b || "Folder B", color: "#e74c3c", symbol: "square" },
  };
  const projectionLabel = methods.find((option) => option.value === projection?.method)?.label;
  const requestedProjectionLabel = methods.find((option) => option.value === projection?.requested_method)?.label;
  const hasFolderA = Boolean(foldersA.length || draftA.trim());
  const hasFolderB = Boolean(foldersB.length || draftB.trim());
  const hasBothGroups = hasFolderA && hasFolderB;
  const runRequirement = !hasBothGroups ? "Add at least one folder to each group."
    : loadingModels ? "Loading local feature models…"
    : !connected ? "Connect to the local worker to run a comparison."
    : !modelId ? "Select an available feature model."
    : "";
  const largestDrift = Math.max(0.05, ...rows.map((row) => row.drift));
  const pointRefs = useMemo(() => selectedPoints.map(pointKey), [selectedPoints]);
  const selectedGroups = [...new Set(selectedPoints.map((point) => point.group))];
  const cardsA = run && projection
    ? uniqueRecords(selectedPoints.length ? projection.points.filter((point) => pointRefs.includes(pointKey(point))) : projection.points, run, "a")
    : [];
  const cardsB = run && projection
    ? uniqueRecords(selectedPoints.length ? projection.points.filter((point) => pointRefs.includes(pointKey(point))) : projection.points, run, "b")
    : [];

  return (
    <div className="compare-workspace">
      <aside className="compare-controls">
        <h1>Compare image groups</h1>
        <p className="intro">Measure how much two datasets differ overall or compare their shared object classes.</p>
        <FolderList side="a" folders={foldersA} draft={draftA} setDraft={setDraftA} add={() => addFolder("a")} remove={(path) => { setFoldersA((current) => current.filter((item) => item !== path)); invalidateResult(); }} choose={() => void chooseFolder("a")} disabled={busy} />
        <FolderList side="b" folders={foldersB} draft={draftB} setDraft={setDraftB} add={() => addFolder("b")} remove={(path) => { setFoldersB((current) => current.filter((item) => item !== path)); invalidateResult(); }} choose={() => void chooseFolder("b")} disabled={busy} />

        <section className="compare-config">
          <div className="section-heading"><h2>Comparison setup</h2></div>
          <label className="field-label" htmlFor="compare-model">Feature model</label>
          <select id="compare-model" value={modelId} onChange={(event) => { invalidateResult(); setModelId(event.target.value); }} disabled={loadingModels || busy}>
            {models.map((model) => <option key={model.model_id} value={model.model_id}>{model.name}</option>)}
          </select>
          {!loadingModels && models.length === 0 && <div className="model-empty">Install a supported LV model to enable comparison.</div>}
          <label className="field-label field-label-spaced" htmlFor="compare-unit">Comparison unit</label>
          <select id="compare-unit" value={unit} onChange={(event) => { invalidateResult(); setUnit(event.target.value as "object" | "whole"); }} disabled={busy}>
            <option value="object">Object by class (YOLO / supported boxes)</option>
            <option value="whole">Whole image (no labels required)</option>
          </select>
          {unit === "object" ? (
            <>
              <details className="comparison-disclosure" open={cropSettingsOpen} onToggle={(event) => setCropSettingsOpen(event.currentTarget.open)}>
                <summary>Object crop settings{appliedObjectPolicy ? " · Manual" : " · Automatic"}</summary>
                <fieldset className="object-policy-editor" aria-label="Object embedding settings" data-testid="object-policy-editor" disabled={busy}>
                <div className="object-policy-grid">
                  <label className="field-label" htmlFor="compare-policy-pad">Padding</label>
                  <input id="compare-policy-pad" aria-label="Object padding" type="number" min="0" max="0.5" step="0.02" value={policyDraft.pad} onChange={(event) => setPolicyDraft((current) => ({ ...current, pad: Math.max(0, Math.min(0.5, Number(event.target.value))) }))} />
                  <label className="field-label" htmlFor="compare-policy-resolution">Resolution</label>
                  <select id="compare-policy-resolution" aria-label="Object resolution" value={policyDraft.target_res} onChange={(event) => setPolicyDraft((current) => ({ ...current, target_res: Number(event.target.value) as ComparisonObjectPolicy["target_res"] }))}>
                    {policyResolutions.map((resolution) => <option key={resolution} value={resolution}>{resolution}</option>)}
                  </select>
                  <label className="field-label" htmlFor="compare-policy-head">Embedding head</label>
                  <select id="compare-policy-head" aria-label="Object embedding head" value={policyDraft.head} onChange={(event) => setPolicyDraft((current) => ({ ...current, head: event.target.value as ComparisonObjectPolicy["head"] }))}>
                    <option value="cls">CLS token</option>
                    <option value="meanpool">Mean pool</option>
                  </select>
                </div>
                <div className="policy-actions">
                  <button type="button" className="secondary-action" onClick={applyManualObjectPolicy} disabled={busy}>Apply manual settings</button>
                  {appliedObjectPolicy && <button type="button" className="text-action" onClick={restoreAutomaticObjectPolicy}>Use automatic tuning</button>}
                </div>
                <p className="field-note">{appliedObjectPolicy ? `Manual policy active: pad ${appliedObjectPolicy.pad} · ${appliedObjectPolicy.target_res} · ${appliedObjectPolicy.head}.` : "Automatic tuning runs on the smaller group; apply a manual policy here when needed."}</p>
                </fieldset>
              </details>
              <label className="field-label field-label-spaced" htmlFor="compare-classes">Class names override (optional)</label>
              <textarea id="compare-classes" rows={3} value={classNamesText} onChange={(event) => { invalidateResult(); setClassNamesText(event.target.value); }} placeholder="One class name per line" disabled={busy} />
              <p className="field-note">Leave blank to use the classes.txt or data.yaml found beside each dataset.</p>
            </>
          ) : <p className="field-note">Use whole images when your datasets have different labels or no labels.</p>}
        </section>

        {(error || notice) && <div className={"alert " + (error ? "alert-error" : "alert-info")} role={error ? "alert" : "status"}>{error || notice}</div>}
        <button className="run-button" type="button" onClick={() => void runComparison()}
          disabled={busy || Boolean(runRequirement)} aria-describedby={runRequirement ? "compare-run-requirement" : undefined}>
          {busy ? "Comparison running…" : "Run comparison"}
        </button>
        {runRequirement && !busy && <p id="compare-run-requirement" className="field-note">{runRequirement}</p>}
        {busy && <button className="cancel-button" type="button" onClick={() => void cancelComparison()}>Cancel comparison</button>}
      </aside>

      <main className="compare-results">
        <div className="results-header">
          <div><h2 ref={resultHeading} tabIndex={-1}>{run ? `${run.name_a} vs ${run.name_b}` : "Your comparison workspace is ready"}</h2><p>{run ? `${run.unit === "whole" ? "Whole images" : "Objects by class"} · ${models.find((model) => model.model_id === run.model)?.name || run.model}` : "Compare overall distributions for dataset versions, training splits or sources."}</p></div>
        </div>
        {busy && <div className="progress-card" data-testid="compare-job-status" role="status"><div className="progress-row"><span>{job?.message || "Preparing comparison"}</span><strong>{Math.round(job?.percent || 0)}%</strong></div><div className="progress-track"><div className="progress-fill" style={{ width: Math.max(3, job?.percent || 0) + "%" }} /></div><div className="progress-foot">{job?.done || 0} / {job?.total || "—"} images or objects</div></div>}
        {!busy && job?.state === "completed" && <div className="completion-label" data-testid="compare-job-status">✓ Completed</div>}
        {!busy && job?.state === "cancelled" && <div className="completion-label" data-testid="compare-job-status">Cancelled</div>}

        {run ? (
          <>
            {run.warnings.map((warning) => <p key={warning} className="alert alert-warning" role="status">{warning}</p>)}
            {run.a_only && Object.keys(run.a_only).length > 0 || run.b_only && Object.keys(run.b_only).length > 0 ? (
              <div className="alert alert-warning" role="status">
                Classes only in {run.name_a}: {Object.entries(run.a_only).map(([label, count]) => `${label} (${count})`).join(", ") || "—"}
                {" · "}only in {run.name_b}: {Object.entries(run.b_only).map(([label, count]) => `${label} (${count})`).join(", ") || "—"}
              </div>
            ) : null}
            {run.policy && <div className="policy-summary" data-testid="compare-policy">{run.policy_source === "manual" ? "Manual object policy" : "Automatic object policy"}: pad {run.policy.pad} · resolution {run.policy.target_res} · {run.policy.head} head</div>}
            {run.unit === "object" && run.autotune_rows.length > 0 && <details className="autotune-details" data-testid="autotune-results"><summary>Automatic tuning candidates ({run.autotune_rows.length})</summary><div className="drift-table-wrap"><table className="drift-table"><thead><tr><th>Policy</th><th>Overall</th>{objectSizeBuckets.map((bucket) => <th key={bucket}>{bucket}px</th>)}</tr></thead><tbody>{run.autotune_rows.map((candidate) => <tr key={`${candidate.policy.pad}-${candidate.policy.target_res}-${candidate.policy.head}`}><td>pad{Math.round(candidate.policy.pad * 100)}_r{candidate.policy.target_res}_{candidate.policy.head}</td><td>{candidate.macro_purity === null ? "—" : `${(candidate.macro_purity * 100).toFixed(1)}%`}</td>{objectSizeBuckets.map((bucket) => { const score = candidate.buckets[bucket]?.purity; return <td key={bucket}>{score === null || score === undefined ? "—" : `${(score * 100).toFixed(1)}%`}</td>; })}</tr>)}</tbody></table></div></details>}
            <section className="drift-card comparison-evidence" aria-labelledby="compare-drift-title">
              <h2 id="compare-drift-title">{run.unit === "whole" ? "Overall image drift" : "Drift by shared class"}</h2>
              <p className="comparison-chart-caption">A higher cosine distance between the groups’ centers means more drift. {run.unit === "object" && "Choose a class to inspect it below."}</p>
              <div className="drift-table-wrap"><table className="drift-table"><thead><tr><th scope="col">{run.unit === "whole" ? "Comparison" : "Class"}</th><th scope="col">{run.name_a}</th><th scope="col">{run.name_b}</th><th scope="col">Drift score</th></tr></thead><tbody>
                {rows.map((row: DriftRow) => <tr key={row.label} className={selectedLabel === row.label ? "selected-row" : ""}>
                  <th scope="row"><button type="button" className="class-select" aria-pressed={selectedLabel === row.label} onClick={() => { setSelectedLabel(row.label); setSelectedPoints([]); setFocus(null); }}>{row.label}</button></th>
                  <td>{row.a_count.toLocaleString()}</td><td>{row.b_count.toLocaleString()}</td><td><strong className="comparison-drift-value">{row.drift.toFixed(4)}</strong><span className="drift-track" aria-hidden="true"><i style={{ width: `${Math.min(100, (row.drift / largestDrift) * 100)}%` }} /></span></td>
                </tr>)}
              </tbody></table></div>
            </section>

            <section className="comparison-plot-card">
              <div className="plot-toolbar">
                <div className="plot-title"><div><strong>A vs B embedding projection</strong><small>{dimension === 2 ? "Drag to select a group of points and see its images below" : "Rotate the plot or select a point to see its image"}</small></div></div>
                <div className="filters">
                  <label><span>Class</span><select aria-label="Comparison class" value={selectedLabel} onChange={(event) => { setSelectedLabel(event.target.value); setSelectedPoints([]); setFocus(null); }}>{rows.map((row) => <option key={row.label}>{row.label}</option>)}</select></label>
                  <label><span>Method</span><select aria-label="Comparison projection" value={method} onChange={(event) => { setMethod(event.target.value as ProjectionMethod); setSelectedPoints([]); setFocus(null); }}>{methods.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}</select></label>
                </div>
              </div>
              <div className="plot-subtoolbar">
                <div className="dimension-switch" role="group" aria-label="Comparison projection dimension"><button type="button" aria-pressed={dimension === 2} onClick={() => { setDimension(2); setSelectedPoints([]); setFocus(null); }}>2D</button><button type="button" aria-pressed={dimension === 3} onClick={() => { setDimension(3); setSelectedPoints([]); setFocus(null); }}>3D</button></div>
                {availableConfidence && <div className="object-filters"><label>Confidence {minConfidence.toFixed(2)}–{maxConfidence.toFixed(2)}<div><input aria-label="Minimum confidence" type="range" min="0" max="0.95" step="0.05" value={minConfidence} onChange={(event) => { setMinConfidence(Math.min(Number(event.target.value), maxConfidence)); setSelectedPoints([]); setFocus(null); }} /><input aria-label="Maximum confidence" type="range" min="0.05" max="1" step="0.05" value={maxConfidence} onChange={(event) => { setMaxConfidence(Math.max(Number(event.target.value), minConfidence)); setSelectedPoints([]); setFocus(null); }} /></div></label><label>Hide objects with source short edge below {minShortPx}px<input aria-label="Minimum object short edge" type="range" min="0" max="64" step="4" value={minShortPx} onChange={(event) => { setMinShortPx(Number(event.target.value)); setSelectedPoints([]); setFocus(null); }} /></label></div>}
                {selectedPoints.length > 0 && <button type="button" className="clear-selection" onClick={() => { setSelectedPoints([]); setFocus(null); }}>Clear selection ({selectedPoints.length})</button>}
                {selectedPoints.length > 0 && <button type="button" className="compare-add-curation" data-testid="add-comparison-selection-to-curation" disabled={addingToCuration || !runId} onClick={() => void addSelectedToCuration()}>{addingToCuration ? "Adding…" : `Add to Curation (${selectedPoints.length})`}</button>}
              </div>
              {curationFeedback && <div className={`alert comparison-action-feedback ${curationFeedback.complete ? "alert-info" : "alert-error"}`} role={curationFeedback.complete ? "status" : "alert"}>
                <span>{curationFeedback.message}</span>
                {curationFeedback.complete && <button type="button" className="comparison-text-action" onClick={onOpenCuration}>Open Curation</button>}
              </div>}
              {loadingProjection ? <div className="plot-frame plot-loading" role="status">Computing {method.toUpperCase()} projection…</div>
                : projectionError ? <p className="alert alert-error" role="alert">{projectionError}</p>
                : projection?.points.length ? <>
                  <ul className="comparison-chart-legend" aria-label="Comparison plot legend">
                    {Object.entries(groups).map(([key, group]) => (
                      <li key={key}><i aria-hidden="true" data-symbol={group.symbol} style={{ background: group.color }} />{group.name}</li>
                    ))}
                  </ul>
                  {dimension === 3
                    ? <Suspense fallback={<div className="plot-frame plot-loading" role="status">Loading 3D plot…</div>}>
                      <LazyCompareScatter3D points={projection.points} groups={groups} blockCenters={blockCenters} selected={pointRefs} onSelect={(point) => selectPoint(point, false)} viewKey={`${runId}-${selectedLabel}-${projection.method}-${dimension}-${minConfidence}-${maxConfidence}-${minShortPx}`} />
                    </Suspense>
                    : <CompareScatter2D points={projection.points} groups={groups} selected={pointRefs} onSelect={selectPoint} onSelectMany={selectMany} />}
                  {blockKey && <section className="comparison-block-panel" aria-labelledby="compare-3d-block-title">
                    <h3 id="compare-3d-block-title">Inspect a numbered block</h3>
                    <p className="comparison-chart-caption">Blocks group nearby points in the 3D projection. Open a block to inspect and select those records in 2D.</p>
                    <div className="comparison-block-controls">
                      {maxBlockCount > 4 && <label>Number of blocks: {requestedBlockCount}
                        <input type="range" min={4} max={maxBlockCount} value={requestedBlockCount} aria-label="Number of blocks" onChange={(event) => {
                          setBlockCount(Number(event.target.value));
                          setSelectedBlock(null);
                        }} />
                      </label>}
                      <label>Block to inspect
                        <select value={selectedBlockId ?? ""} disabled={!blockCenters.length} onChange={(event) => {
                          setSelectedBlock(event.target.value ? { key: blockKey, id: Number(event.target.value) } : null);
                        }}>
                          <option value="">Choose a block</option>
                          {blockCenters.map((center) => <option key={center.block_id} value={center.block_id}>#{center.block_id} · {center.count} records</option>)}
                        </select>
                      </label>
                    </div>
                    {!currentBlockResult && <p className="comparison-chart-caption" role="status">Finding blocks…</p>}
                    {currentBlockResult?.error && <p className="alert alert-error" role="alert">{currentBlockResult.error}</p>}
                    {selectedBlockId !== null && !hasDrilldown && <p className="comparison-chart-caption" role="status">Opening block #{selectedBlockId}…</p>}
                    {hasDrilldown && currentBlockResult.layout.drilldown_points.length > 0 && <>
                      <h4>Block #{selectedBlockId}</h4>
                      <CompareScatter2D points={currentBlockResult.layout.drilldown_points} blockId={selectedBlockId}
                        axisTitles={currentBlockResult.layout.drilldown_points.length > 2 ? ["PC1", "PC2"] : undefined}
                        groups={groups} selected={pointRefs} onSelect={selectPoint} onSelectMany={selectMany} />
                    </>}
                  </section>}
                  <p className="comparison-chart-caption">
                    {projection.method !== projection.requested_method ? `Showing ${projectionLabel} in place of ${requestedProjectionLabel}. ` : ""}
                    {projection.method === "lda" || projection.method === "sumap" ? "This supervised projection uses the A/B group labels and can emphasize separation. " : ""}
                    Centroid drift is measured in the original embedding space.
                  </p>
                  {projection.warnings.map((warning) => <p key={warning} className="comparison-chart-caption">{warning}</p>)}
                </> : <div className="plot-frame plot-loading">No points match the selected class and filters.</div>}
            </section>

            <section className="compare-galleries">
              <div className="gallery-heading"><h2>{selectedPoints.length ? `Selected records (${selectedPoints.length})` : "Sample records"}</h2><span>{selectedGroups.length === 1 ? groups[selectedGroups[0]].name : "Both groups"}</span></div>
              <div className="compare-gallery-columns">
                {(["a", "b"] as const).map((side) => {
                  const cards = side === "a" ? cardsA : cardsB;
                  const name = side === "a" ? run.name_a : run.name_b;
                  return <div className={`compare-gallery ${side}`} key={side}><h3>{name} <small>{cards.length} images</small></h3><div className="compare-gallery-grid">{cards.map(({ point, record }) => <ImageCard key={record.source_id} runId={runId} side={side} record={record} point={point} onSelect={() => selectPoint(point, false)} />)}</div>{!cards.length && <p className="field-note">No selected images from this group.</p>}</div>;
                })}
              </div>
            </section>
            {focused && <aside className="compare-focus" data-testid="comparison-focused-record"><strong>{focused.record.filename}</strong><span>Group {focused.side.toUpperCase()} · {focused.record.label}</span>{focused.record.bbox && <span>Box {focused.record.bbox.map((value) => value.toFixed(3)).join(", ")}</span>}</aside>}
          </>
        ) : (
          !busy && <section className="comparison-start" aria-labelledby="compare-start-title">
            <h3 id="compare-start-title">Start with two datasets</h3>
            <p>Choose folders for A and B and pick a unit of comparison.</p>
            <dl className="comparison-start-options">
              <div><dt>Whole image</dt><dd>Compare entire folders. Labels are optional.</dd></div>
              <div><dt>Object by class</dt><dd>Compare matching classes from annotated images.</dd></div>
            </dl>
            <button type="button" className="comparison-primary-action" onClick={() => {
              if (!hasFolderA) void chooseFolder("a");
              else if (!hasFolderB) void chooseFolder("b");
              else document.getElementById("compare-unit")?.focus();
            }}>{!hasFolderA ? "Set up Folder A" : !hasFolderB ? "Set up Folder B" : "Choose comparison unit"}</button>
            <div className="comparison-related-tool"><span>Need to find where two aligned groups differ?</span><button type="button" className="comparison-text-action" onClick={onOpenGroupDiff}>Open Image differences</button></div>
          </section>
        )}
      </main>
    </div>
  );
}

import { lazy, Suspense, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import "./comparisonCharts.css";
import { boxProjectionViewport, isUsableProjectionViewport, panProjectionViewport, zoomProjectionViewport, type ProjectionViewport } from "./projectionViewport";
import { useChartWidth } from "./useChartWidth";
import { useUiLanguage } from "./UiLanguage";
import { objectConfidenceLabel, stepObjectConfidence } from "./objectFilters";
import {
  api,
  type ComparisonBlocks,
  type ComparisonJobStatus,
  type ComparisonPoint,
  type ComparisonCurationSelection,
  type ComparisonObjectPolicy,
  type ComparisonProjection,
  type ComparisonRecord,
  type ComparisonRun,
  type DriftRow,
  type ModelOption,
  type ProjectionMethod,
} from "./api";

const LazyCompareScatter3D = lazy(() => import("./CompareScatter3D"));
const policyResolutions = [168, 196, 224, 280, 336, 392, 448] as const;
const defaultObjectPolicy: ComparisonObjectPolicy = { pad: 0.12, target_res: 224, head: "cls" };
const objectSizeBuckets = ["<32", "32-96", "96-224", ">224"] as const;
const methods: Array<{ value: ProjectionMethod; label: string; zh: string }> = [
  { value: "pca", label: "PCA", zh: "PCA" },
  { value: "tsne", label: "t-SNE", zh: "t-SNE" },
  { value: "umap", label: "UMAP", zh: "UMAP" },
  { value: "lda", label: "LDA (supervised)", zh: "監督式 LDA" },
  { value: "sumap", label: "Supervised UMAP", zh: "監督式 UMAP" },
];
const narrowComparison = "(max-width: 800px)";

function downloadComparisonCsv(rows: DriftRow[], nameA: string, nameB: string) {
  const escape = (value: string | number) => `"${String(value).replace(/"/g, '""')}"`;
  const lines = [
    ["類別", `${nameA} 數量`, `${nameB} 數量`, "漂移"],
    ...rows.map((row) => [row.label, row.a_count, row.b_count, row.drift]),
  ];
  const url = URL.createObjectURL(new Blob(["\ufeff", lines.map((line) => line.map(escape).join(",")).join("\r\n")], { type: "text/csv;charset=utf-8" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "comparison_drift.csv";
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadComparisonPlot(svg: SVGSVGElement, filename: string, groups: ComparisonGroups) {
  const clone = svg.cloneNode(true) as SVGSVGElement;
  const originalNodes = [svg, ...svg.querySelectorAll<SVGElement>("*")];
  const clonedNodes = [clone, ...clone.querySelectorAll<SVGElement>("*")];
  originalNodes.forEach((node, index) => {
    const style = window.getComputedStyle(node);
    for (const property of ["fill", "stroke", "stroke-width", "stroke-dasharray", "opacity", "font-family", "font-size", "font-weight", "text-anchor"]) {
      clonedNodes[index].style.setProperty(property, style.getPropertyValue(property));
    }
  });
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const viewBox = svg.viewBox.baseVal;
  const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(clone)], { type: "image/svg+xml;charset=utf-8" }));
  const image = new Image();
  image.onload = () => {
    const canvas = document.createElement("canvas");
    canvas.width = Math.ceil(viewBox.width * 2);
    canvas.height = Math.ceil((viewBox.height + 58) * 2);
    const context = canvas.getContext("2d");
    if (context) {
      context.fillStyle = "white";
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.scale(2, 2);
      context.font = "14px sans-serif";
      const legend = [groups.A, groups.B];
      legend.forEach((group, index) => {
        const x = 16;
        const y = 18 + index * 21;
        context.fillStyle = group.color;
        if (group.symbol === "circle") {
          context.beginPath();
          context.arc(x + 5, y, 5, 0, Math.PI * 2);
          context.fill();
        } else {
          context.fillRect(x, y - 5, 10, 10);
        }
        context.fillStyle = "#17263e";
        context.fillText(group.name, x + 19, y + 5, viewBox.width - 40);
      });
      context.drawImage(image, 0, 58, viewBox.width, viewBox.height);
      const anchor = document.createElement("a");
      anchor.href = canvas.toDataURL("image/png");
      anchor.download = filename;
      anchor.click();
    }
    URL.revokeObjectURL(url);
  };
  image.onerror = () => URL.revokeObjectURL(url);
  image.src = url;
}

function comparisonWarningZh(warning: string) {
  const overlap = warning.match(/^Groups A and B share (\d+) image\(s\); the drift may be understated\.$/);
  if (overlap) return `A、B 兩組共用 ${overlap[1]} 張影像，漂移分數可能偏低。`;
  const unreadable = warning.match(/^Skipped (\d+) unreadable image\(s\)\.$/);
  if (unreadable) return `已略過 ${unreadable[1]} 張無法讀取的影像。`;
  const nested = warning.match(/^Found (\d+) images in nested folders\.$/);
  if (nested) return `在子資料夾找到 ${nested[1]} 張影像。`;
  if (warning === "Object settings used the best available fallback policy; no class purity score was available.") {
    return "沒有可用的類別純度分數，已採用可用的備用裁切設定。";
  }
  if (warning === "No object settings could be measured; the default crop settings are ready.") {
    return "無法量測物件設定，已備妥預設裁切設定。";
  }
  if (warning === "PCA was used because none of the selected projections were available.") {
    return "選取的投影方式無法使用，已改用 PCA。";
  }
  const projection = warning.match(/^(pca|tsne|umap|lda|sumap) (.+)$/);
  if (projection) {
    const method = methods.find((option) => option.value === projection[1])?.zh ?? projection[1];
    const message = projection[2];
    if (message === "skipped because at least four images are required.") return `${method} 至少需要四張影像，已略過。`;
    if (message.includes("because the labels have one class") || message.includes("at least two classes")) return `${method} 至少需要兩個類別，已略過。`;
    if (message === "did not return one coordinate row per image.") return `${method} 的座標筆數與影像數量不符。`;
    if (message === "returned invalid coordinates.") return `${method} 回傳無效的座標。`;
    if (message === "is unavailable in this local runtime.") return `本機運算環境無法使用 ${method}。`;
    if (message.startsWith("could not be computed:")) return `無法計算 ${method} 投影。`;
  }
  return warning;
}

function comparisonErrorZh(error: string) {
  if (error === "Groups A and B have no shared detection classes. Check the class names or use the same classes.txt.") {
    return "A、B 兩組沒有共有的偵測類別。請確認類別名稱，或為兩組指定同一個 classes.txt。";
  }
  const group = error.match(/(?:Group|group) ([AB])/);
  if (group && /has no readable /.test(error)) return `${group[1]} 組沒有可讀取的 JPG、JPEG 或 PNG 影像。`;
  if (group && /has no supported detection boxes/.test(error)) {
    return `${group[1]} 組找不到支援的物件標註框。請選擇有標註的資料集，或改用整張影像比較。`;
  }
  if (group && /A selected (?:folder|path)/.test(error)) return `${group[1]} 組的資料夾無法開啟。請重新選取。`;
  return error;
}

function comparisonProgressZh(job: ComparisonJobStatus | null) {
  if (!job) return "準備比較";
  if (job.state === "cancelling") return "正在取消";
  if (job.phase === "queued") return "等待開始";
  if (job.phase === "discovery") return "掃描兩組影像";
  if (job.phase === "autotune") {
    const counts = job.message.match(/\((\d+\/\d+)\) · (\d+\/\d+)/);
    return counts ? `量測物件裁切設定（候選 ${counts[1]}，物件 ${counts[2]}）` : "量測物件裁切設定";
  }
  if (job.phase === "embedding") {
    const group = job.message.match(/^Embedding ([AB]) objects \((\d+\/\d+)\)$/);
    return group ? `擷取 ${group[1]} 組物件特徵（${group[2]}）` : "擷取特徵";
  }
  return "比較中";
}

function AutotuneCandidates({ rows, expanded = false }: { rows: ComparisonRun["autotune_rows"]; expanded?: boolean }) {
  const { t } = useUiLanguage();
  const percentage = (value: number | null | undefined) => value == null ? "—" : (value * 100).toFixed(1) + "%";
  if (!rows.length) return null;
  return <details className="autotune-details" data-testid="autotune-results" open={expanded || undefined}>
    <summary>{t(`Automatic tuning candidates (${rows.length})`, `自動調校候選（${rows.length}）`)}</summary>
    <div className="drift-table-wrap"><table className="drift-table">
      <thead><tr><th>{t("Policy", "裁切設定")}</th><th>{t("Overall", "整體")}</th>{objectSizeBuckets.map((bucket) => <th key={bucket}>{bucket}px</th>)}</tr></thead>
      <tbody>{rows.map(({ policy, macro_purity, buckets }) => <tr key={`${policy.pad}-${policy.target_res}-${policy.head}`}>
        <th scope="row">pad{Math.round(policy.pad * 100)}_r{policy.target_res}_{policy.head}</th>
        <td>{percentage(macro_purity)}</td>{objectSizeBuckets.map((bucket) => <td key={bucket}>{percentage(buckets[bucket]?.purity)}</td>)}
      </tr>)}</tbody>
    </table></div>
  </details>;
}
type Side = "a" | "b";
type PointRef = { group: "A" | "B"; index: number };
type ScreenPoint = { x: number; y: number };
type ComparisonDragMode = "box" | "lasso" | "pan" | "zoom";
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

function foldersWithDraft(folders: string[], draft: string) {
  const path = draft.trim();
  return path && !folders.includes(path) ? [...folders, path] : folders;
}

function containsPoint(polygon: readonly ScreenPoint[], point: ScreenPoint) {
  let inside = false;
  for (let index = 0, previous = polygon.length - 1; index < polygon.length; previous = index++) {
    const a = polygon[previous], b = polygon[index];
    if ((a.y > point.y) !== (b.y > point.y) && point.x < a.x + (b.x - a.x) * (point.y - a.y) / (b.y - a.y)) {
      inside = !inside;
    }
  }
  return inside;
}

function fitComparisonViewport(points: ComparisonPoint[]): ProjectionViewport {
  const range = points.reduce((bounds, point) => ({
    xMin: Math.min(bounds.xMin, point.x),
    xMax: Math.max(bounds.xMax, point.x),
    yMin: Math.min(bounds.yMin, point.y),
    yMax: Math.max(bounds.yMax, point.y),
  }), { xMin: 0, xMax: 0, yMin: 0, yMax: 0 });
  const xPad = (range.xMax - range.xMin || 1) * 0.07;
  const yPad = (range.yMax - range.yMin || 1) * 0.07;
  return { x: { min: range.xMin - xPad, max: range.xMax + xPad }, y: { min: range.yMin - yPad, max: range.yMax + yPad } };
}

function chartGeometry(points: ComparisonPoint[], width: number, height: number, viewport: ProjectionViewport) {
  const left = 80, right = width - 28, top = 18, bottom = height - 54;
  const tickCount = width < 440 ? 4 : 5;
  const { x: { min: xMin, max: xMax }, y: { min: yMin, max: yMax } } = viewport;
  const xSpan = xMax - xMin;
  const ySpan = yMax - yMin;
  const visible = points.filter(({ x, y }) => x >= xMin && x <= xMax && y >= yMin && y <= yMax);
  return {
    bounds: { left, right, top, bottom },
    visible,
    coordinates: new Map(visible.map((point) => [pointKey(point), {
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
  axisTitles,
  selected,
  mode,
  onSelect,
  onSelectMany,
}: {
  points: ComparisonPoint[];
  groups: ComparisonGroups;
  blockId?: number;
  axisTitles?: readonly [string, string];
  selected: string[];
  mode: ComparisonDragMode;
  onSelect: (point: ComparisonPoint, additive: boolean) => void;
  onSelectMany: (points: ComparisonPoint[], additive: boolean) => void;
}) {
  const { t } = useUiLanguage();
  const axes = axisTitles ?? [t("Component 1", "成分 1"), t("Component 2", "成分 2")];
  const { ref: plotRef, width } = useChartWidth(860);
  const height = Math.max(300, Math.min(600, Math.round(width * 480 / 860)));
  const clipId = useId();
  const fittedViewport = useMemo(() => fitComparisonViewport(points), [points]);
  const [viewport, setViewport] = useState<ProjectionViewport | null>(null);
  const activeViewport = viewport ?? fittedViewport;
  const { coordinates, ticks, bounds, visible } = useMemo(() => chartGeometry(points, width, height, activeViewport), [points, width, height, activeViewport]);
  const { left, right, top, bottom } = bounds;
  const [keyboardPoint, setKeyboardPoint] = useState<string | null>(null);
  const tabbablePoint = keyboardPoint && coordinates.has(keyboardPoint) ? keyboardPoint : visible[0] ? pointKey(visible[0]) : null;
  const testPrefix = blockId === undefined ? "comparison" : "comparison-block";
  const origin = useRef<{
    pointerId: number;
    x: number;
    y: number;
    startX: number;
    startY: number;
    additive: boolean;
    path: ScreenPoint[];
    viewport: ProjectionViewport;
  } | null>(null);
  const dragged = useRef(false);
  const [box, setBox] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  const [freeform, setFreeform] = useState("");

  function moveViewport(next: ProjectionViewport | null) {
    if (next && isUsableProjectionViewport(next, fittedViewport)) setViewport(next);
  }

  function onPointKeyDown(event: ReactKeyboardEvent<SVGGElement>, position: number) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onSelect(visible[position], event.ctrlKey || event.metaKey);
      return;
    }
    let next: number;
    switch (event.key) {
      case "ArrowRight":
      case "ArrowDown": next = Math.min(visible.length - 1, position + 1); break;
      case "ArrowLeft":
      case "ArrowUp": next = Math.max(0, position - 1); break;
      case "Home": next = 0; break;
      case "End": next = visible.length - 1; break;
      default: return;
    }
    event.preventDefault();
    const target = visible[next];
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
      path: [{ x: p.x, y: p.y }],
      viewport: activeViewport,
    };
    dragged.current = false;
    if (mode !== "pan" && event.target instanceof Element) {
      event.target.setPointerCapture(event.pointerId);
    }
  }

  function onPointerMove(event: React.PointerEvent<SVGSVGElement>) {
    if (origin.current?.pointerId !== event.pointerId) return;
    const start = origin.current;
    if (!dragged.current && Math.hypot(event.clientX - start.startX, event.clientY - start.startY) > 7) {
      dragged.current = true;
      if (mode === "pan") event.currentTarget.setPointerCapture(event.pointerId);
    }
    if (!dragged.current) return;
    const p = toViewBox(event.currentTarget, event.clientX, event.clientY);
    if (!p) return;
    if (mode === "pan") {
      moveViewport(panProjectionViewport(start.viewport, bounds, start, p));
      return;
    }
    if (mode === "lasso") {
      const path = origin.current.path;
      const last = path[path.length - 1];
      if (Math.hypot(p.x - last.x, p.y - last.y) >= 2) {
        path.push({ x: p.x, y: p.y });
        setFreeform(path.map(({ x, y }) => `${x},${y}`).join(" "));
      }
      return;
    }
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
      if (mode === "pan") {
        moveViewport(panProjectionViewport(start.viewport, bounds, start, p));
      } else if (mode === "zoom") {
        moveViewport(boxProjectionViewport(start.viewport, bounds, start, p));
      } else {
        const selection = {
          x: Math.min(start.x, p.x),
          y: Math.min(start.y, p.y),
          w: Math.abs(p.x - start.x),
          h: Math.abs(p.y - start.y),
        };
        const polygon = [...start.path, { x: p.x, y: p.y }];
        const picked = visible.filter((point) => {
          const at = coordinates.get(pointKey(point));
          if (!at) return false;
          if (mode === "lasso") return polygon.length >= 3 && containsPoint(polygon, at);
          return at.x >= selection.x && at.x <= selection.x + selection.w
            && at.y >= selection.y && at.y <= selection.y + selection.h;
        });
        if (picked.length) onSelectMany(picked, start.additive);
      }
    }
    origin.current = null;
    setBox(null);
    setFreeform("");
    window.setTimeout(() => { dragged.current = false; }, 0);
  }

  function onPointerCancel(event: React.PointerEvent<SVGSVGElement>) {
    if (origin.current?.pointerId !== event.pointerId) return;
    origin.current = null;
    dragged.current = false;
    setBox(null);
    setFreeform("");
  }

  return (
    <div className="plot-frame" data-testid={`${testPrefix}-plot-2d`}>
      <div className="dimension-switch comparison-viewport-tools" role="group" aria-label={t("Comparison view", "比較圖視野")}>
        <button type="button" aria-label={t("Zoom in", "放大")} title={t("Zoom in", "放大")} onClick={() => moveViewport(zoomProjectionViewport(activeViewport, 0.5))}>+</button>
        <button type="button" aria-label={t("Zoom out", "縮小")} title={t("Zoom out", "縮小")} onClick={() => moveViewport(zoomProjectionViewport(activeViewport, 2))}>−</button>
        <button type="button" disabled={viewport === null} onClick={() => setViewport(null)}>{t("Reset view", "重設視野")}</button>
        <button type="button" onClick={() => plotRef.current && downloadComparisonPlot(plotRef.current, blockId === undefined ? "comparison.png" : `comparison-block-${blockId}.png`, groups)}>{t("Download PNG", "下載 PNG")}</button>
      </div>
      <svg
        className="scatter compare-scatter comparison-chart"
        data-drag-mode={mode}
        ref={plotRef}
        viewBox={`0 0 ${width} ${height}`}
        role="group"
        aria-label={t(`${groups.A.name} and ${groups.B.name} embedding comparison scatter plot${blockId === undefined ? "" : `, block ${blockId}`}`,
          `${groups.A.name} 與 ${groups.B.name} 的特徵比較散點圖${blockId === undefined ? "" : `，區塊 ${blockId}`}`)}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerCancel}
      >
        <rect width={width} height={height} fill="transparent" aria-hidden="true" />
        <defs><clipPath id={clipId}><rect x={left} y={top} width={right - left} height={bottom - top} /></clipPath></defs>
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
        <text className="comparison-chart-label" x={(left + right) / 2} y={height - 13} textAnchor="middle">{axes[0]}</text>
        <text className="comparison-chart-label" transform={`translate(16 ${(top + bottom) / 2}) rotate(-90)`} textAnchor="middle">{axes[1]}</text>
        <g clipPath={`url(#${clipId})`}>
        {visible.map((point, position) => {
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
              aria-label={t(`Select ${point.filename} from group ${point.group}`, `選取 ${point.group} 組的 ${point.filename}`)}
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
        {freeform && <polygon points={freeform} className="selection-box" />}
        </g>
      </svg>
      <div className="chart-hint">{t("Ctrl/⌘-click to add or remove a point. Use Tab, then Arrow keys to move and Enter or Space to select.", "按住 Ctrl 或 ⌘ 點選可增減選取。也可用 Tab 和方向鍵移動，再按 Enter 或空白鍵選取。")}</div>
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
  const { t } = useUiLanguage();
  const group = side.toUpperCase();
  const title = t(`Folder ${group}`, `資料夾 ${group}`);
  return (
    <section className="compare-folder-section">
      <div className="section-heading"><h2>{title}</h2></div>
      <button className="host-picker" type="button" onClick={choose} disabled={disabled}>
        {t(`Choose ${title} from device`, `從裝置選擇${title}`)}
      </button>
      <label className="field-label" htmlFor={`compare-${side}-folder`}>{t("Image folder", "影像資料夾")}</label>
      <div className="folder-input-row">
        <input
          id={`compare-${side}-folder`}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => event.key === "Enter" && add()}
          placeholder={t("Paste a local folder path", "貼上本機資料夾路徑")}
          autoComplete="off"
          disabled={disabled}
        />
        <button type="button" className="add-folder" onClick={add} aria-label={t(`Add ${title}`, `加入${title}`)} disabled={disabled}>+</button>
      </div>
      {folders.length > 0 && (
        <ul className="folder-list" aria-label={t(`${title} folders`, `群組 ${group} 的資料夾`)}>
          {folders.map((folder) => (
            <li key={folder} title={api.folderTitle(folder)}>
              <span className="folder-chip-dot" />
              <span className="folder-chip-name">{api.folderName(folder)}</span>
              <button type="button" aria-label={t(`Remove ${api.folderTitle(folder)}`, `移除 ${api.folderTitle(folder)}`)} onClick={() => remove(folder)} disabled={disabled}>×</button>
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

function galleryRecords(points: ComparisonPoint[], run: ComparisonRun, side: Side, crop: boolean, limit: number) {
  const group = side === "a" ? "A" : "B";
  const source = side === "a" ? run.records_a : run.records_b;
  const seen = new Set<string>();
  const records = [];
  for (const point of points) {
    if (point.group !== group) continue;
    const record = source[point.index];
    if (!record || (!crop && seen.has(record.source_id))) continue;
    seen.add(record.source_id);
    records.push({ point, record });
    if (records.length === limit) break;
  }
  return records;
}

function ImageCard({
  runId,
  side,
  record,
  point,
  crop,
  onSelect,
}: {
  runId: string;
  side: Side;
  record: ComparisonRecord;
  point: ComparisonPoint;
  crop: boolean;
  onSelect: () => void;
}) {
  const { t } = useUiLanguage();
  const bbox = crop ? null : record.bbox;
  return (
    <button className="compare-image-card" type="button" onClick={onSelect} title={record.filename}>
      <span className="compare-image-canvas">
        <img src={api.comparisonImageUrl(runId, side, record.index, crop)} alt={record.filename} loading="lazy" />
        {bbox && <i style={{ left: `${(bbox[0] - bbox[2] / 2) * 100}%`, top: `${(bbox[1] - bbox[3] / 2) * 100}%`, width: `${bbox[2] * 100}%`, height: `${bbox[3] * 100}%` }} />}
      </span>
      <strong>{record.filename}</strong>
      <small>{record.label}{record.score === null ? "" : t(` · conf ${record.score.toFixed(2)}`, ` · 信心 ${record.score.toFixed(2)}`)}</small>
      <span className="sr-only">{t(`At ${point.x.toFixed(2)}, ${point.y.toFixed(2)}`, `座標 ${point.x.toFixed(2)}, ${point.y.toFixed(2)}`)}</span>
    </button>
  );
}

export default function CompareDistributions({
  objectFilters,
  models,
  loadingModels,
  connected,
  active = true,
  onCurationCountChange,
  onOpenCuration,
  onOpenGroupDiff,
}: {
  objectFilters: import("./objectFilters").ObjectFilters;
  models: ModelOption[];
  loadingModels: boolean;
  connected: boolean;
  active?: boolean;
  onCurationCountChange: (count: number) => void;
  onOpenCuration: () => void;
  onOpenGroupDiff: () => void;
}) {
  const { t } = useUiLanguage();
  const [foldersA, setFoldersA] = useState<string[]>([]);
  const [foldersB, setFoldersB] = useState<string[]>([]);
  const [draftA, setDraftA] = useState("");
  const [draftB, setDraftB] = useState("");
  const [modelId, setModelId] = useState("");
  const [unit, setUnit] = useState<"object" | "whole">("object");
  const [classNamesText, setClassNamesText] = useState("");
  const [classNamesFile, setClassNamesFile] = useState<{ name: string; names: string[] } | null>(null);
  const [loadingClassNames, setLoadingClassNames] = useState(false);
  const [policyDraft, setPolicyDraft] = useState<ComparisonObjectPolicy>(defaultObjectPolicy);
  const [manualPolicy, setManualPolicy] = useState<{ key: string; policy: ComparisonObjectPolicy } | null>(null);
  const [setupOpen, setSetupOpen] = useState(true);
  const [busy, setBusy] = useState(false);
  const [addingToCuration, setAddingToCuration] = useState(false);
  const [job, setJob] = useState<ComparisonJobStatus | null>(null);
  const [tuningOnly, setTuningOnly] = useState(false);
  const [runId, setRunId] = useState("");
  const [run, setRun] = useState<ComparisonRun | null>(null);
  const [driftSort, setDriftSort] = useState<{ column: keyof DriftRow; direction: "ascending" | "descending" }>({ column: "drift", direction: "descending" });
  const [projectionResult, setProjectionResult] = useState<ProjectionResult | null>(null);
  const [selectedLabel, setSelectedLabel] = useState("");
  const [method, setMethod] = useState<ProjectionMethod>("sumap");
  const [dimension, setDimension] = useState<2 | 3>(2);
  const [galleryView, setGalleryView] = useState<"crop" | "source">("crop");
  const [selectionMode, setSelectionMode] = useState<ComparisonDragMode>("box");
  const [visibility, setVisibility] = useState<{ key: string; hidden: PointRef["group"][] }>({ key: "", hidden: [] });
  const [blockCount, setBlockCount] = useState(12);
  const [selectedBlock, setSelectedBlock] = useState<{ key: string; id: number } | null>(null);
  const [blockResult, setBlockResult] = useState<BlockResult | null>(null);
  const { minShortPx, confidenceMin: minConfidence, confidenceMax: maxConfidence,
    setMinShortPx, setConfidenceMin: setMinConfidence, setConfidenceMax: setMaxConfidence } = objectFilters;
  const [selectedPoints, setSelectedPoints] = useState<PointRef[]>([]);
  const [focus, setFocus] = useState<PointRef | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [curationFeedback, setCurationFeedback] = useState<{ message: string; complete: boolean } | null>(null);
  const resultHeading = useRef<HTMLHeadingElement>(null);
  const selectionFilterKey = JSON.stringify([minShortPx, minConfidence, maxConfidence]);
  const previousSelectionFilterKey = useRef(selectionFilterKey);
  useLayoutEffect(() => {
    if (previousSelectionFilterKey.current === selectionFilterKey) return;
    previousSelectionFilterKey.current = selectionFilterKey;
    setSelectedPoints([]);
    setFocus(null);
    setSelectedBlock(null);
    setCurationFeedback(null);
  }, [selectionFilterKey]);
  const effectiveA = foldersWithDraft(foldersA, draftA);
  const effectiveB = foldersWithDraft(foldersB, draftB);
  const policyKey = JSON.stringify([effectiveA, effectiveB, modelId]);
  const appliedObjectPolicy = manualPolicy?.key === policyKey ? manualPolicy.policy : null;

  useEffect(() => {
    if (active) setSetupOpen(true);
  }, [active]);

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

  // Streamlit keeps the last comparison visible while setup controls are edited.
  // Only explicit object-policy changes or a new run invalidate that result.
  function prepareSettingsEdit() {
    setJob(null);
    setNotice("");
    setError("");
    setCurationFeedback(null);
  }

  function applyManualObjectPolicy() {
    const policy = { ...policyDraft, pad: Number(policyDraft.pad.toFixed(2)) };
    setManualPolicy({ key: policyKey, policy });
    invalidateResult();
    setNotice(t("Manual object settings applied. Run the comparison again to use them.", "已套用手動物件設定。請重新執行比較以使用這些設定。"));
  }

  function restoreAutomaticObjectPolicy() {
    setManualPolicy(null);
    invalidateResult();
    setNotice(t("Automatic object tuning restored. Run the comparison again to retune.", "已恢復自動物件調校。請重新執行比較以再次量測。"));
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
  const sortedRows = useMemo(() => [...rows].sort((left, right) => {
    const key = driftSort.column;
    const order = key === "label" ? left.label.localeCompare(right.label) : left[key] - right[key];
    return driftSort.direction === "ascending" ? order : -order;
  }), [rows, driftSort]);
  const availableConfidence = Boolean(run?.unit === "object" && [...(run.records_a ?? []), ...(run.records_b ?? [])].some((record) => record.score !== null));
  const projectionKey = run && runId && selectedLabel
    ? JSON.stringify([runId, selectedLabel, method, dimension, minConfidence, maxConfidence, minShortPx]) : "";
  const currentProjection = projectionResult?.key === projectionKey ? projectionResult : null;
  const projection = currentProjection?.data ?? null;
  const hiddenGroups = visibility.key === projectionKey ? visibility.hidden : [];
  const visiblePoints = projection?.points.filter((point) => !hiddenGroups.includes(point.group)) ?? [];
  const projectionError = currentProjection?.error ?? "";
  const filteredOut = projectionError === "The current filters hide every object in this class.";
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
  const currentBlockResult = blockResult?.key === blockKey ? blockResult : null;
  const blockCenters = currentBlockResult?.layout.centers ?? [];
  const selectedBlockId = selectedBlock?.key === blockKey ? selectedBlock.id : blockCenters[0]?.block_id ?? null;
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
    prepareSettingsEdit();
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
    prepareSettingsEdit();
  }

  async function chooseFolder(side: Side) {
    setError("");
    if (!window.cimHost?.chooseFile) {
      requestAnimationFrame(() => document.getElementById(`compare-${side}-folder`)?.focus());
      return;
    }
    try {
      (await api.chooseNativeFolders()).forEach((path) => addChosenFolder(side, path));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("The folder picker failed.", "無法開啟資料夾選擇器。"));
    }
  }

  async function runComparison(tuneOnly = false) {
    const selectedA = effectiveA;
    const selectedB = effectiveB;
    if (!selectedA.length || !selectedB.length) {
      setError(t("Add at least one folder to both Folder A and Folder B.", "請為 A、B 各加入至少一個資料夾。"));
      return;
    }
    if (!modelId) {
      setError(t("Install a supported LV model to enable comparison.", "請安裝支援的 LV 模型後再比較。"));
      return;
    }
    setError("");
    setNotice("");
    setCurationFeedback(null);
    setBusy(true);
    setTuningOnly(tuneOnly);
    setJob(null);
    try {
      const created = await api.createComparisonJob({
        folders_a: selectedA,
        folder_grant_ids_a: api.folderGrantIds(selectedA),
        folders_b: selectedB,
        folder_grant_ids_b: api.folderGrantIds(selectedB),
        model_id: modelId,
        unit,
        class_names: classNamesFile?.names ?? classNamesText.split(/[\n,，]/).map((name) => name.trim()).filter(Boolean),
        ...(tuneOnly ? { tune_only: true } : unit === "object" && appliedObjectPolicy ? { object_policy: appliedObjectPolicy } : {}),
      });
      if (!tuneOnly) {
        setSetupOpen(false);
        requestAnimationFrame(() => resultHeading.current?.focus());
      }
      setJob({
        job_id: created.job_id, state: "queued", phase: "queued", done: 0, total: 0,
        percent: 0, message: "Waiting to start", run_id: null, error: null, can_cancel: true,
      });
      let latest: ComparisonJobStatus | null = null;
      for (let attempt = 0; attempt < 18_000; attempt += 1) {
        latest = await api.comparisonJob(created.job_id);
        setJob(latest);
        if (["completed", "failed", "cancelled"].includes(latest.state)) break;
        await new Promise((resolve) => window.setTimeout(resolve, 350));
      }
      if (!latest || !["completed", "failed", "cancelled"].includes(latest.state)) {
        throw new Error(t("The comparison is taking too long. Retry with a smaller dataset.", "比較耗時過長。請改用較小的資料集再試。"));
      }
      if (latest.state === "failed") throw new Error(latest.error?.message || t("The comparison failed.", "比較失敗。"));
      if (latest.state === "cancelled") {
        setSetupOpen(true);
        setNotice(t("Comparison cancelled. Update the folders or settings and try again.", "已取消比較。請調整資料夾或設定後再試。"));
        return;
      }
      if (tuneOnly) {
        if (!latest.tuning_result) throw new Error(t("The worker did not return tuning results.", "本機運算服務未回傳量測結果。"));
        setManualPolicy(null);
        setPolicyDraft(latest.tuning_result.policy);
        return;
      }
      if (!latest.run_id) throw new Error(t("The worker completed without returning a comparison result.", "本機運算服務已完成，但未回傳比較結果。"));
      const value = await api.comparison(latest.run_id);
      setRun(value);
      setRunId(latest.run_id);
      setProjectionResult(null);
      setSelectedPoints([]);
      setFocus(null);
      if (value.policy) setPolicyDraft(value.policy);
      setSelectedLabel(value.rows[0]?.label ?? "");
    } catch (reason) {
      setSetupOpen(true);
      setError(reason instanceof Error ? reason.message : t("The comparison failed.", "比較失敗。"));
    } finally {
      setBusy(false);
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
      setCurationFeedback({ message: t(`Added ${result.added} image(s) to curation; skipped ${result.skipped} duplicate(s).`, `已將 ${result.added} 張影像加入策展清單，略過 ${result.skipped} 張重複影像。`), complete: true });
    } catch (reason) {
      setCurationFeedback({ message: reason instanceof Error ? reason.message : t("Could not add selected images to curation.", "無法將選取的影像加入策展清單。"), complete: false });
    } finally {
      setAddingToCuration(false);
    }
  }

  const focused = run ? selectedRecord(focus, run) : null;
  const groups: ComparisonGroups = {
    A: { name: run?.name_a || t("Folder A", "資料夾 A"), color: "#3498db", symbol: "circle" },
    B: { name: run?.name_b || t("Folder B", "資料夾 B"), color: "#e74c3c", symbol: "square" },
  };
  const projectionOption = methods.find((option) => option.value === projection?.method);
  const requestedProjectionOption = methods.find((option) => option.value === projection?.requested_method);
  const projectionLabel = projectionOption && t(projectionOption.label, projectionOption.zh);
  const requestedProjectionLabel = requestedProjectionOption && t(requestedProjectionOption.label, requestedProjectionOption.zh);
  const hasFolderA = Boolean(foldersA.length || draftA.trim());
  const hasFolderB = Boolean(foldersB.length || draftB.trim());
  const hasBothGroups = hasFolderA && hasFolderB;
  const runRequirement = !hasBothGroups ? t("Add at least one folder to each group.", "請為 A、B 各加入至少一個資料夾。")
    : loadingClassNames ? t("Reading class names…", "正在讀取類別名稱…")
    : loadingModels ? t("Loading local feature models…", "正在載入本機特徵模型…")
    : !connected ? t("Connect to the local worker to run a comparison.", "請連線本機運算服務後再比較。")
    : !modelId ? t("Select an available feature model.", "請選擇可用的特徵模型。")
    : "";
  const largestDrift = Math.max(0.05, ...rows.map((row) => row.drift));
  const pointRefs = useMemo(() => selectedPoints.map(pointKey), [selectedPoints]);
  const selectedGroups = [...new Set(selectedPoints.map((point) => point.group))];
  const selectedSources = new Set(selectedPoints.flatMap((point) => {
    const record = run && selectedRecord(point, run)?.record;
    return record ? [record.source_id] : [];
  })).size;
  const objectCropGallery = run?.unit === "object" && galleryView === "crop";
  const selectedPlotPoints = projection?.points.filter((point) => pointRefs.includes(pointKey(point))) ?? [];
  const failedClasses = error && job?.error?.code === "NO_COMMON_CLASSES" ? job.error : null;
  const feedback = (error || notice) && <div className={"alert " + (error ? "alert-error" : "alert-info")} role={error ? "alert" : "status"}>
    {error ? t(error, comparisonErrorZh(error)) : notice}
    {failedClasses && <div>{t("Only in A", "只在 A")}：{failedClasses.only_in_a?.join("、") || "—"} · {t("Only in B", "只在 B")}：{failedClasses.only_in_b?.join("、") || "—"}</div>}
  </div>;

  return (
    <div className={`compare-workspace compare-distributions${setupOpen ? " compare-setup-open" : ""}`}>
      <div className="compare-setup-toolbar">
        <button type="button" className="workspace-secondary" aria-controls="compare-setup" aria-expanded={setupOpen} onClick={() => setSetupOpen((open) => !open)}>
          {setupOpen ? t("Hide comparison setup", "收起比較設定") : t("Show comparison setup", "展開比較設定")}
        </button>
      </div>
      <aside id="compare-setup" className="compare-controls" hidden={!setupOpen}>
        <h1>{t("Compare image groups", "資料分布比較")}</h1>
        <p className="intro">{t("Measure how much two datasets differ overall or compare their shared object classes.", "比較兩組資料的整體漂移，或針對共有物件類別比較。")}</p>
        <FolderList side="a" folders={foldersA} draft={draftA} setDraft={setDraftA} add={() => addFolder("a")} remove={(path) => { setFoldersA((current) => current.filter((item) => item !== path)); prepareSettingsEdit(); }} choose={() => void chooseFolder("a")} disabled={busy} />
        <FolderList side="b" folders={foldersB} draft={draftB} setDraft={setDraftB} add={() => addFolder("b")} remove={(path) => { setFoldersB((current) => current.filter((item) => item !== path)); prepareSettingsEdit(); }} choose={() => void chooseFolder("b")} disabled={busy} />

        <section className="compare-config">
          <div className="section-heading"><h2>{t("Comparison setup", "比較設定")}</h2></div>
          <label className="field-label" htmlFor="compare-model">{t("Feature model", "特徵模型")}</label>
          <select id="compare-model" value={modelId} onChange={(event) => { prepareSettingsEdit(); setModelId(event.target.value); }} disabled={loadingModels || busy}>
            {models.map((model) => <option key={model.model_id} value={model.model_id}>{model.name}</option>)}
          </select>
          {!loadingModels && models.length === 0 && <div className="model-empty">{t("Install a supported LV model to enable comparison.", "請先安裝 LV 支援的特徵模型，再進行比較。")}</div>}
          <fieldset className="compare-radio-group" disabled={busy}>
            <legend>{t("Comparison unit", "比較單位")}</legend>
            <label><input type="radio" name="compare-unit" value="object" checked={unit === "object"}
              onChange={() => { prepareSettingsEdit(); setUnit("object"); }} />
              <span><strong>{t("Object by class (YOLO / supported boxes)", "物件級・按類別（YOLO 或支援的標註框）")}</strong>
                <small>{t("Compare drift class by class using annotation boxes.", "讀取標註框裁出物件，逐類別比較漂移。")}</small></span></label>
            <label><input type="radio" name="compare-unit" value="whole" checked={unit === "whole"}
              onChange={() => { prepareSettingsEdit(); setUnit("whole"); }} />
              <span><strong>{t("Whole image (no labels required)", "整張影像（免標註）")}</strong>
                <small>{t("Compare the overall image distribution without labels.", "不需標註，比較兩組整體影像分布。")}</small></span></label>
          </fieldset>
          {unit === "object" ? (
            <>

              <details className="comparison-disclosure" data-testid="compare-class-source">
              <summary>{t("Class source", "類別來源")} <small>{t("Automatic by default", "預設自動偵測 classes.txt")}</small></summary>
              <label className="field-label field-label-spaced" htmlFor="compare-classes">{t("Class names override (optional)", "手動指定類別名稱（選填）")}</label>
              <textarea id="compare-classes" rows={3} value={classNamesText} onChange={(event) => { prepareSettingsEdit(); setClassNamesText(event.target.value); }} placeholder={t("One class name per line", "每行一個類別名稱")} disabled={busy} />
              <label className="field-label field-label-spaced">
                {t("Choose a classes.txt file", "選擇 classes.txt")}
                <input type="file" accept=".txt,text/plain" disabled={busy || loadingClassNames}
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    event.currentTarget.value = "";
                    if (!file) return;
                    setLoadingClassNames(true);
                    void file.text().then((contents) => {
                      const names = contents.replace(/^\uFEFF/, "").split(/\r?\n/).map((name) => name.trim()).filter(Boolean);
                      if (!names.length) {
                        setError(t("Use a classes.txt with at least one name.", "請選擇至少包含一個類別名稱的 classes.txt。"));
                        return;
                      }
                      prepareSettingsEdit();
                      setClassNamesFile({ name: file.name, names });
                    }).catch(() => setError(t("Could not read classes.txt.", "無法讀取 classes.txt。")))
                      .finally(() => setLoadingClassNames(false));
                  }} />
              </label>
              {classNamesFile && <button type="button" className="workspace-secondary" disabled={busy}
                onClick={() => { prepareSettingsEdit(); setClassNamesFile(null); }}>
                {t(`Clear ${classNamesFile.name}`, `清除 ${classNamesFile.name}`)}
              </button>}
              <p className="field-note">{t("An uploaded file takes precedence over manually entered names.", "優先使用選取的檔案，其次使用手動輸入。")}</p>
              <p className="field-note">{t("Leave blank to use the classes.txt or data.yaml found beside each dataset.", "留空時使用各資料集的 classes.txt 或 data.yaml。")}</p>
              </details>
            </>
          ) : <p className="field-note">{t("Use whole images when your datasets have different labels or no labels.", "資料沒有標註或類別系統不同時，可比較整張影像。")}</p>}
        </section>

        {setupOpen && feedback}
        <p className="field-note">{t("For differences in specific regions, use Group difference exploration.", "要找出差異發生在哪些位置，請使用「差異探索」。")}</p>
        <button className="run-button" type="button" onClick={() => void runComparison()}
          disabled={busy || loadingModels || loadingClassNames || !connected || !modelId} aria-describedby={runRequirement ? "compare-run-requirement" : undefined}>
          {busy ? tuningOnly ? t("Measuring object settings…", "量測物件設定中…") : t("Comparison running…", "比較中…") : t("Run comparison", "開始比較")}
        </button>
        {runRequirement && !busy && <p id="compare-run-requirement" className="field-note">{runRequirement}</p>}
        {unit === "object" && (
              <details className="comparison-disclosure compare-object-settings-after-run" data-testid="compare-object-settings">
                <summary>{t("Object crop settings", "物件裁切設定")}{appliedObjectPolicy ? t(" · Manual", "・手動") : t(" · Automatic", "・自動")}</summary>
                <fieldset className="object-policy-editor" aria-label={t("Object embedding settings", "物件特徵設定")} data-testid="object-policy-editor" disabled={busy}>
                <div className="object-policy-grid">
                  <label className="field-label" htmlFor="compare-policy-pad">{t("Padding", "裁切留白")}</label>
                  <input id="compare-policy-pad" aria-label={t("Object padding", "物件裁切留白")} type="number" min="0" max="0.5" step="0.02" value={policyDraft.pad} onChange={(event) => setPolicyDraft((current) => ({ ...current, pad: Math.max(0, Math.min(0.5, Number(event.target.value))) }))} />
                  <label className="field-label" htmlFor="compare-policy-resolution">{t("Resolution", "解析度")}</label>
                  <select id="compare-policy-resolution" aria-label={t("Object resolution", "物件裁切解析度")} value={policyDraft.target_res} onChange={(event) => setPolicyDraft((current) => ({ ...current, target_res: Number(event.target.value) as ComparisonObjectPolicy["target_res"] }))}>
                    {policyResolutions.map((resolution) => <option key={resolution} value={resolution}>{resolution}</option>)}
                  </select>
                  <label className="field-label" htmlFor="compare-policy-head">{t("Embedding head", "特徵擷取方式")}</label>
                  <select id="compare-policy-head" aria-label={t("Object embedding head", "物件特徵擷取方式")} value={policyDraft.head} onChange={(event) => setPolicyDraft((current) => ({ ...current, head: event.target.value as ComparisonObjectPolicy["head"] }))}>
                    <option value="cls">CLS token</option>
                    <option value="meanpool">{t("Mean pool", "平均池化")}</option>
                  </select>
                </div>
                <div className="policy-actions">
                  <button type="button" className="secondary-action" data-testid="compare-retune"
                    onClick={() => void runComparison(true)} disabled={busy || Boolean(runRequirement)}>
                    {t("Retune object settings", "重新量測")}
                  </button>
                  <button type="button" className="secondary-action" onClick={applyManualObjectPolicy} disabled={busy}>{t("Apply manual settings", "套用手動設定")}</button>
                  {appliedObjectPolicy && <button type="button" className="text-action" onClick={restoreAutomaticObjectPolicy}>{t("Use automatic tuning", "改用自動調校")}</button>}
                </div>
                <p className="field-note">{appliedObjectPolicy ? t(`Manual policy active: pad ${appliedObjectPolicy.pad} · ${appliedObjectPolicy.target_res} · ${appliedObjectPolicy.head}.`, `已套用手動設定・留白 ${appliedObjectPolicy.pad}・解析度 ${appliedObjectPolicy.target_res}・${appliedObjectPolicy.head}。`) : t("Automatic tuning runs on the smaller group; apply a manual policy here when needed.", "自動調校會在資料量較小的組別量測。有需要時可在此套用手動設定。")}</p>
                </fieldset>
              </details>
        )}
      </aside>

      <main className="compare-results">
        <div className="results-header">
          <div><h2 ref={resultHeading} tabIndex={-1}>{run ? t(`${run.name_a} vs ${run.name_b}`, `${run.name_a} 與 ${run.name_b}`) : t("Your comparison workspace is ready", "比較工作區已就緒")}</h2><p>{run ? `${run.unit === "whole" ? t("Whole images", "整張影像") : t("Objects by class", "物件級・按類別")} · ${models.find((model) => model.model_id === run.model)?.name || run.model}` : t("Compare overall distributions for dataset versions, training splits or sources.", "比較不同版本、資料分割或來源的整體分布。")}</p></div>
        </div>
        {!setupOpen && feedback}
        {busy && <div className="progress-card" data-testid="compare-job-status" role="status"><div className="progress-row"><span>{t(job?.message || "Preparing comparison", comparisonProgressZh(job))}</span><strong>{Math.round(job?.percent || 0)}%</strong></div><div className="progress-track"><div className="progress-fill" style={{ width: Math.max(3, job?.percent || 0) + "%" }} /></div><div className="progress-foot">{job?.done || 0} / {job?.total || "—"} {t("images or objects", "筆（影像或物件）")}</div></div>}
        {!busy && job?.state === "completed" && <div className="completion-label" data-testid="compare-job-status">
          {job.tuning_result ? t("✓ Tuning complete", "✓ 量測完成") : t("✓ Completed", "✓ 比較完成")}
        </div>}
        {!busy && job?.state === "cancelled" && <div className="completion-label" data-testid="compare-job-status">{t("Cancelled", "已取消")}</div>}
        {!busy && job?.tuning_result && <section className="drift-card" aria-label={t("Object tuning results", "物件設定量測結果")}>
          <p>{t(`Measured on the smaller group (${job.tuning_result.group}). Use Run comparison to compare both groups.`,
            `已於較小的 ${job.tuning_result.group} 組量測。按「開始比較」即可比較兩組資料。`)}</p>
          {job.tuning_result.warnings.map((warning) => <p key={warning} className="comparison-chart-caption">{t(warning, comparisonWarningZh(warning))}</p>)}
          <AutotuneCandidates rows={job.tuning_result.autotune_rows} expanded />
        </section>}

        {run ? (
          <>
            {run.warnings.map((warning) => <p key={warning} className="alert alert-warning" role="status">{t(warning, comparisonWarningZh(warning))}</p>)}
            {run.a_only && Object.keys(run.a_only).length > 0 || run.b_only && Object.keys(run.b_only).length > 0 ? (
              <div className="alert alert-warning" role="status">
                {t(`Classes only in ${run.name_a}:`, `${run.name_a} 獨有類別`)} {Object.entries(run.a_only).map(([label, count]) => `${label} (${count})`).join(", ") || "—"}
                {" · "}{t(`only in ${run.name_b}:`, `${run.name_b} 獨有類別`)} {Object.entries(run.b_only).map(([label, count]) => `${label} (${count})`).join(", ") || "—"}
              </div>
            ) : null}
            {run.policy && <div className="policy-summary" data-testid="compare-policy">{t(
              `${run.policy_source === "manual" ? "Manual object policy" : "Automatic object policy"}: pad ${run.policy.pad} · resolution ${run.policy.target_res} · ${run.policy.head} head`,
              `${run.policy_source === "manual" ? "手動物件設定" : "自動物件設定"}・留白 ${run.policy.pad}・解析度 ${run.policy.target_res}・${run.policy.head}`,
            )}</div>}
            {run.unit === "object" && <AutotuneCandidates rows={run.autotune_rows} />}
            <section className="drift-card comparison-evidence" aria-labelledby="compare-drift-title">
              <h2 id="compare-drift-title">{run.unit === "whole" ? t("Overall image drift", "整體影像漂移") : t("Drift by shared class", "共有類別的分布漂移")}</h2>
              <p className="comparison-chart-caption">{t("A higher cosine distance between the groups’ centers means more drift.", "兩組中心的餘弦距離越大，代表分布漂移越大。")} {run.unit === "object" && t("Choose a class to inspect it below.", "點選類別即可在下方查看。")}</p>
              <button type="button" className="secondary-action" onClick={() => downloadComparisonCsv(sortedRows, run.name_a, run.name_b)}>{t("Download drift CSV", "下載漂移表 CSV")}</button>
              <div className="drift-table-wrap"><table className="drift-table"><thead><tr>{([
                { key: "label", label: run.unit === "whole" ? t("Comparison", "比較項目") : t("Class", "類別") },
                { key: "a_count", label: run.name_a }, { key: "b_count", label: run.name_b },
                { key: "drift", label: t("Drift score", "漂移分數") },
              ] as { key: keyof DriftRow; label: string }[]).map(({ key, label }) => <th scope="col" key={key} aria-sort={driftSort.column === key ? driftSort.direction : undefined}>
                <button type="button" className="class-select" aria-label={t(`Sort by ${label}`, `依${label}排序`)} onClick={() => setDriftSort((current) => ({
                  column: key, direction: current.column === key && current.direction === "ascending" ? "descending" : "ascending",
                }))}>{label} <span aria-hidden="true">{driftSort.column !== key ? "↕" : driftSort.direction === "ascending" ? "↑" : "↓"}</span></button>
              </th>)}</tr></thead><tbody>
                {sortedRows.map((row: DriftRow) => <tr key={row.label} className={selectedLabel === row.label ? "selected-row" : ""}>
                  <th scope="row"><button type="button" className="class-select" aria-pressed={selectedLabel === row.label} onClick={() => { setSelectedLabel(row.label); setSelectedPoints([]); setFocus(null); }}>{run.unit === "whole" ? t(row.label, "整體影像") : row.label}</button></th>
                  <td>{row.a_count.toLocaleString()}</td><td>{row.b_count.toLocaleString()}</td><td><strong className="comparison-drift-value">{row.drift.toFixed(4)}</strong><span className="drift-track" aria-hidden="true"><i style={{ width: `${Math.min(100, (row.drift / largestDrift) * 100)}%` }} /></span></td>
                </tr>)}
              </tbody></table></div>
            </section>

            <section className="comparison-plot-card">
              <div className="plot-toolbar">
                <div className="plot-title"><div><strong>{t("A vs B embedding projection", "A／B 特徵散點圖")}</strong><small>{dimension === 2 ? t("Drag to select a group of points and see its images below", "拖曳框選後可在下方查看影像") : t("Rotate the plot or select a point to see its image", "可旋轉圖形，或點選資料點查看影像")}</small></div></div>
                <div className="filters">
                  {run.unit === "object" && <label><span>{t("Class", "類別")}</span><select aria-label={t("Comparison class", "比較類別")} value={selectedLabel} onChange={(event) => { setSelectedLabel(event.target.value); setSelectedPoints([]); setFocus(null); }}>{rows.map((row) => <option key={row.label} value={row.label}>{row.label}</option>)}</select></label>}
                  <label><span>{t("Method", "投影方式")}</span><select aria-label={t("Comparison projection", "比較投影")} value={method} onChange={(event) => { setMethod(event.target.value as ProjectionMethod); setSelectedPoints([]); setFocus(null); }}>{methods.map((option) => <option key={option.value} value={option.value}>{t(option.label, option.zh)}</option>)}</select></label>
                </div>
              </div>
              <div className="plot-subtoolbar">
                <div className="dimension-switch" role="group" aria-label={t("Comparison projection dimension", "比較投影維度")}><button type="button" aria-pressed={dimension === 2} onClick={() => { setDimension(2); setSelectedPoints([]); setFocus(null); }}>2D</button><button type="button" aria-pressed={dimension === 3} onClick={() => { setDimension(3); setSelectedPoints([]); setFocus(null); }}>3D</button></div>
                {(dimension === 2 || blockKey) && <div className="dimension-switch" role="group" aria-label={t("Comparison plot tool", "比較圖工具")}>
                  <button type="button" aria-pressed={selectionMode === "pan"} onClick={() => setSelectionMode("pan")}>{t("Pan", "平移")}</button>
                  <button type="button" aria-pressed={selectionMode === "zoom"} onClick={() => setSelectionMode("zoom")}>{t("Zoom to area", "框選縮放")}</button>
                  <button type="button" aria-pressed={selectionMode === "box"} onClick={() => setSelectionMode("box")}>{t("Box select", "框選")}</button>
                  <button type="button" aria-pressed={selectionMode === "lasso"} onClick={() => setSelectionMode("lasso")}>{t("Lasso", "套索")}</button>
                </div>}
                {run.unit === "object" && <div className="object-filters">
                  {availableConfidence && <label>{t("Confidence", "信心區間")} {objectConfidenceLabel(minConfidence)}–{objectConfidenceLabel(maxConfidence)}<div>
                    <input aria-label={t("Minimum confidence", "最低信心")} type="range" min="0" max={maxConfidence} step="any" value={minConfidence} onKeyDown={(event) => stepObjectConfidence(event, setMinConfidence)} onChange={(event) => { setMinConfidence(Math.min(Number(event.target.value), maxConfidence)); setSelectedPoints([]); setFocus(null); }} />
                    <input aria-label={t("Maximum confidence", "最高信心")} type="range" min={minConfidence} max="1" step="any" value={maxConfidence} onKeyDown={(event) => stepObjectConfidence(event, setMaxConfidence)} onChange={(event) => { setMaxConfidence(Math.max(Number(event.target.value), minConfidence)); setSelectedPoints([]); setFocus(null); }} />
                  </div></label>}
                  <label>{t("Hide objects with source short edge below", "隱藏原圖短邊低於")} {minShortPx}px
                    <input aria-label={t("Minimum object short edge", "物件最小短邊")} type="range" min="0" max="4096" step="1" value={minShortPx} onChange={(event) => { setMinShortPx(Number(event.target.value)); setSelectedPoints([]); setFocus(null); }} />
                  </label>
                </div>}
                {selectedPoints.length > 0 && <button type="button" className="clear-selection" onClick={() => { setSelectedPoints([]); setFocus(null); }}>{t(`Clear selection (${selectedPoints.length})`, `清除選取（${selectedPoints.length}）`)}</button>}
                {selectedPoints.length > 0 && <button type="button" className="compare-add-curation" data-testid="add-comparison-selection-to-curation" disabled={addingToCuration || !runId} onClick={() => void addSelectedToCuration()}>{addingToCuration ? t("Adding…", "正在加入…") : t(`Add to Curation (${selectedSources})`, `加入策展清單（${selectedSources} 張原圖）`)}</button>}
              </div>
              {curationFeedback && <div className={`alert comparison-action-feedback ${curationFeedback.complete ? "alert-info" : "alert-error"}`} role={curationFeedback.complete ? "status" : "alert"}>
                <span>{curationFeedback.message}</span>
                {curationFeedback.complete && <button type="button" className="comparison-text-action" onClick={onOpenCuration}>{t("Open Curation", "開啟策展清單")}</button>}
              </div>}
              {loadingProjection ? <div className="plot-frame plot-loading" role="status">{t(`Computing ${method.toUpperCase()} projection…`, `正在計算${methods.find((option) => option.value === method)?.zh ?? method.toUpperCase()}投影…`)}</div>
                : filteredOut ? <div className="plot-frame plot-loading" role="status">{t("The current filters hide every object in this class. Try relaxing the confidence or size limits.", "目前篩選條件已隱藏此類別的全部物件。請放寬信心或尺寸門檻。")}</div>
                : projectionError ? <p className="alert alert-error" role="alert" title={projectionError}>{t(projectionError, "無法投影目前選取的比較資料。")}</p>
                : projection?.points.length ? <>
                  <ul className="comparison-chart-legend" aria-label={t("Comparison plot legend", "比較圖例")}>
                    {(["A", "B"] as const).map((key) => <li key={key}>
                      <button type="button" aria-pressed={!hiddenGroups.includes(key)} onClick={() => setVisibility({
                        key: projectionKey, hidden: hiddenGroups.includes(key) ? hiddenGroups.filter((group) => group !== key) : [...hiddenGroups, key],
                      })}><i aria-hidden="true" data-symbol={groups[key].symbol} style={{ background: groups[key].color }} />{groups[key].name}</button>
                    </li>)}
                    <li><button type="button" onClick={() => setVisibility({ key: projectionKey, hidden: [] })}>{t("Show all groups", "全選群組")}</button></li>
                    <li><button type="button" onClick={() => setVisibility({ key: projectionKey, hidden: ["A", "B"] })}>{t("Hide all groups", "全不選")}</button></li>
                  </ul>
                  {dimension === 3
                    ? <Suspense fallback={<div className="plot-frame plot-loading" role="status">{t("Loading 3D plot…", "正在載入 3D 圖…")}</div>}>
                      <LazyCompareScatter3D points={visiblePoints} groups={groups} blockCenters={blockCenters} selected={pointRefs} onSelect={(point) => selectPoint(point, false)} viewKey={`${runId}-${selectedLabel}-${projection.method}-${dimension}-${minConfidence}-${maxConfidence}-${minShortPx}`} />
                    </Suspense>
                    : <CompareScatter2D key={projectionKey} points={visiblePoints} groups={groups} selected={pointRefs} mode={selectionMode} onSelect={selectPoint} onSelectMany={selectMany} />}
                  {blockKey && <section className="comparison-block-panel" aria-labelledby="compare-3d-block-title">
                    <h3 id="compare-3d-block-title">{t("Inspect a numbered block", "查看編號區塊")}</h3>
                    <p className="comparison-chart-caption">{t("Blocks group nearby points in the 3D projection. Open a block to inspect and select those records in 2D.", "區塊依 3D 座標分組。開啟區塊後，可在 2D 圖檢視並選取資料。")}</p>
                    <div className="comparison-block-controls">
                      {maxBlockCount > 4 && <label>{t("Number of blocks:", "區塊數量")} {requestedBlockCount}
                        <input type="range" min={4} max={maxBlockCount} value={requestedBlockCount} aria-label={t("Number of blocks", "區塊數量")} onChange={(event) => {
                          setBlockCount(Number(event.target.value));
                          setSelectedBlock(null);
                        }} />
                      </label>}
                      <label>{t("Block to inspect", "要查看的區塊")}
                        <select value={selectedBlockId ?? ""} disabled={!blockCenters.length} onChange={(event) => {
                          setSelectedBlock(event.target.value ? { key: blockKey, id: Number(event.target.value) } : null);
                        }}>
                          {!blockCenters.length && <option value="">{t("Choose a block", "選擇區塊")}</option>}
                          {blockCenters.map((center) => <option key={center.block_id} value={center.block_id}>#{center.block_id} · {t(`${center.count} records`, `${center.count} 筆資料`)}</option>)}
                        </select>
                      </label>
                    </div>
                    {!currentBlockResult && <p className="comparison-chart-caption" role="status">{t("Finding blocks…", "正在計算區塊…")}</p>}
                    {currentBlockResult?.error && <p className="alert alert-error" role="alert" title={currentBlockResult.error}>{t(currentBlockResult.error, "無法計算比較區塊。")}</p>}
                    {selectedBlockId !== null && !hasDrilldown && <p className="comparison-chart-caption" role="status">{t(`Opening block #${selectedBlockId}…`, `正在開啟區塊 #${selectedBlockId}…`)}</p>}
                    {hasDrilldown && currentBlockResult.layout.drilldown_points.length > 0 && <>
                      <h4>{t(`Block #${selectedBlockId}`, `區塊 #${selectedBlockId}`)}</h4>
                      <CompareScatter2D key={`${blockKey}-${selectedBlockId}`} points={currentBlockResult.layout.drilldown_points.filter((point) => !hiddenGroups.includes(point.group))} blockId={selectedBlockId}
                        axisTitles={currentBlockResult.layout.drilldown_points.length > 2 ? ["PC1", "PC2"] : undefined}
                        groups={groups} selected={pointRefs} mode={selectionMode} onSelect={selectPoint} onSelectMany={selectMany} />
                    </>}
                  </section>}
                  <p className="comparison-chart-caption">
                    {projection.method !== projection.requested_method ? t(`Showing ${projectionLabel} in place of ${requestedProjectionLabel}. `, `已改用 ${projectionLabel} 投影（原為 ${requestedProjectionLabel}）。`) : ""}
                    {projection.method === "lda" || projection.method === "sumap" ? t("This supervised projection uses the A/B group labels and can emphasize separation. ", "監督式投影使用 A、B 組標籤，可能使兩組在圖上分得更開。") : ""}
                    {t("Centroid drift is measured in the original embedding space.", "中心漂移以原始高維特徵計算。")}
                  </p>
                  {projection.warnings.map((warning) => <p key={warning} className="comparison-chart-caption" title={warning}>{t(warning, comparisonWarningZh(warning))}</p>)}
                </> : <div className="plot-frame plot-loading">{t("No points match the selected class and filters.", "沒有符合類別與篩選條件的資料點。")}</div>}
            </section>

            {projection && <section className="compare-galleries">
              <div className="gallery-heading"><h2>{selectedPoints.length ? t(`Selected records (${selectedPoints.length})`, `選取結果（${selectedPoints.length}）`) : t("Sample records", "影像樣本")}</h2><span>{selectedGroups.length === 1 ? groups[selectedGroups[0]].name : t("Both groups", "兩組資料")}</span></div>
              {run.unit === "object" && <div className="dimension-switch comparison-gallery-view" role="group" aria-label={t("Image previews", "預覽影像")}>
                <button type="button" aria-pressed={galleryView === "crop"} onClick={() => setGalleryView("crop")}>{t("Object crops", "物件裁切圖")}</button>
                <button type="button" aria-pressed={galleryView === "source"} onClick={() => setGalleryView("source")}>{t("Source images", "原圖與標註框")}</button>
              </div>}
              {!selectedPoints.length && <p className="comparison-chart-caption">{t(`Showing up to 12 samples per group (${groups.A.name}: ${projection.a_count} · ${groups.B.name}: ${projection.b_count}).`, `每組最多顯示 12 筆樣本（${groups.A.name}：${projection.a_count} · ${groups.B.name}：${projection.b_count}）。`)}</p>}
              <div className="compare-gallery-columns">
                {(["a", "b"] as const).map((side) => {
                  const groupHasSelection = selectedGroups.includes(side === "a" ? "A" : "B");
                  const cards = galleryRecords(groupHasSelection ? selectedPlotPoints : projection.points, run, side, objectCropGallery, groupHasSelection ? 60 : 12);
                  const name = side === "a" ? run.name_a : run.name_b;
                  const sample = selectedPoints.length > 0 && !groupHasSelection;
                  return <div className={`compare-gallery ${side}`} key={side}>
                    <h3>{name} <small>{sample ? t(`${cards.length} samples`, `${cards.length} 筆樣本`) : t(`${cards.length} images`, `${cards.length} 張影像`)}</small></h3>
                    <div className="compare-gallery-grid">{cards.map(({ point, record }) => <ImageCard key={pointKey(point)} runId={runId} side={side} record={record} point={point} crop={objectCropGallery} onSelect={() => selectPoint(point, false)} />)}</div>
                    {!cards.length && <p className="field-note">{t("No records from this group match the filters.", "此群組沒有符合篩選條件的資料。")}</p>}
                  </div>;
                })}
              </div>
            </section>}
            {focused && <aside className="compare-focus" data-testid="comparison-focused-record"><strong>{focused.record.filename}</strong><span>{t(`Group ${focused.side.toUpperCase()}`, `${focused.side.toUpperCase()} 組`)} · {focused.record.label}</span>{focused.record.bbox && <span>{t("Box", "標註框")} {focused.record.bbox.map((value) => value.toFixed(3)).join(", ")}</span>}</aside>}
          </>
        ) : (
          !busy && !job?.tuning_result && <section className="comparison-start" aria-labelledby="compare-start-title">
            <h3 id="compare-start-title">{t("Start with two datasets", "從兩份資料開始")}</h3>
            <p>{t("Choose folders for A and B and pick a unit of comparison.", "選擇 A、B 兩組資料夾與比較單位。")}</p>
            <dl className="comparison-start-options">
              <div><dt>{t("Whole image", "整張影像")}</dt><dd>{t("Compare entire folders. Labels are optional.", "比較兩組完整影像，標註為選填。")}</dd></div>
              <div><dt>{t("Object by class", "物件級・按類別")}</dt><dd>{t("Compare matching classes from annotated images.", "使用標註框比較兩組共有類別。")}</dd></div>
            </dl>
            <button type="button" className="comparison-primary-action" onClick={() => {
              setSetupOpen(true);
              if (!hasFolderA) void chooseFolder("a");
              else if (!hasFolderB) void chooseFolder("b");
              else document.getElementById("compare-unit")?.focus();
            }}>{!hasFolderA ? t("Set up Folder A", "設定資料夾 A") : !hasFolderB ? t("Set up Folder B", "設定資料夾 B") : t("Choose comparison unit", "選擇比較單位")}</button>
            <div className="comparison-related-tool"><span>{t("Need to find where two aligned groups differ?", "想查看兩組對齊影像的差異位置？")}</span><button type="button" className="comparison-text-action" onClick={onOpenGroupDiff}>{t("Open Image differences", "前往差異探索")}</button></div>
          </section>
        )}
      </main>
    </div>
  );
}

import { useEffect, useRef, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";
import type { Data, Layout, PlotMouseEvent, PlotSelectionEvent } from "plotly.js";
import type { CoverageCandidatePoint, EmbeddingPoint, LabelDisagreementView } from "./api";
import ChartPointControls from "./ChartPointControls";
import { plotlyToolbar } from "./plotlyToolbar";
import { coverageCandidateColor, coverageCandidateLabel, unknownCoverageClassColor, type CoveragePlotPresentation } from "./coverageChartPresentation";
import { disagreementColorscale, streamlitTurboColorscale } from "./visualizeChartPresentation";
import { useUiLanguage } from "./UiLanguage";

const Plot = createPlotlyComponent(Plotly);
const labelColors = ["#4976d0", "#e08144", "#38a27c", "#9a6cc3", "#c95567", "#718096"];
type ScatterDragMode = false | "pan" | "zoom" | "select" | "lasso";

function colorMap(points: EmbeddingPoint[], palette: string[]) {
  const labels = [...new Set(points.map((point) => point.label))].sort();
  return new Map(labels.map((label, index) => [label, palette[index % palette.length]]));
}

export default function ScatterPlot2D({
  points,
  selectedIndices,
  onToggleSelection,
  onPointerSelect,
  onAddSelection,
  candidatePoints = [],
  selectedCandidateIndices = [],
  onToggleCandidateSelection,
  viewKey,
  testIdPrefix = "embedding",
  colorValues,
  axisTitles = ["Component 1", "Component 2"],
  classColors,
  coveragePresentation,
  visualizeMain = false,
  visualizeDisagreement,
}: {
  points: EmbeddingPoint[];
  selectedIndices: number[];
  onToggleSelection: (index: number) => void;
  onPointerSelect?: (index: number, additive: boolean) => void;
  onAddSelection: (indices: number[], candidateIndices: number[]) => void;
  candidatePoints?: CoverageCandidatePoint[];
  selectedCandidateIndices?: number[];
  onToggleCandidateSelection?: (index: number) => void;
  viewKey: string;
  testIdPrefix?: string;
  colorValues?: number[];
  axisTitles?: readonly [string, string];
  classColors?: ReadonlyMap<string, string>;
  coveragePresentation?: CoveragePlotPresentation;
  visualizeMain?: boolean;
  visualizeDisagreement?: LabelDisagreementView;
}) {
  const { language, t } = useUiLanguage();
  const [dragMode, setDragMode] = useState<ScatterDragMode>(
    coveragePresentation ? "select" : visualizeMain ? "pan" : false,
  );
  const graphRef = useRef<HTMLElement | null>(null);
  const hasSelection = selectedIndices.length > 0;
  const hadSelection = useRef(false);
  const selectingArea = dragMode === "select" || dragMode === "lasso";
  const colors = coveragePresentation?.colors ?? classColors ?? colorMap(points, labelColors);
  const scores = visualizeDisagreement ? points.map((point) => visualizeDisagreement.scores[point.index]) : colorValues;
  const numericColor = scores !== undefined && scores.length === points.length;
  const chartHeight = coveragePresentation?.height ?? 440;
  const traceType = (coveragePresentation || visualizeMain) && points.length > 2000 ? "scattergl" : "scatter";
  const selected = new Set(selectedIndices);
  const selectedCandidates = new Set(selectedCandidateIndices);
  const pointPositions = new Map(points.map((point, position) => [point.index, position]));
  const selectedPositions = selectedIndices
    .map((index) => pointPositions.get(index))
    .filter((position): position is number => position !== undefined);
  const selectedCandidatePositions = selectedCandidateIndices
    .map((index) => candidatePoints.findIndex((point) => point.index === index))
    .filter((position) => position >= 0);

  useEffect(() => {
    const graph = graphRef.current;
    if (visualizeMain && graph && hadSelection.current && !hasSelection) {
      const resetLayout: Partial<Layout> & { selections: [] } = { selections: [] };
      void Plotly.update(graph, { selectedpoints: [null] }, resetLayout, [0]);
    }
    hadSelection.current = hasSelection;
  }, [hasSelection, visualizeMain]);

  const data: Data[] = [{
    type: traceType,
    mode: "markers",
    ...(coveragePresentation ? { name: "資料集" } : {}),
    x: points.map((point) => point.x),
    y: points.map((point) => point.y),
    text: points.map((point, position) => coveragePresentation?.pointText(point, position)
      ?? (visualizeMain ? `${point.filename}<br>${t("Class", "類別")} ${point.label}<br>${t("Split", "資料分割")} ${point.split}<br>#${point.index}`
        : `${point.filename}<br>Class: ${point.label}<br>Split: ${point.split}`)),
    customdata: points.map((point) => point.index),
    marker: {
      size: points.map((point, position) => {
        const baseSize = coveragePresentation?.pointSizes[position] ?? 8;
        return selected.has(point.index) ? Math.max(11, baseSize) : baseSize;
      }),
      color: numericColor
        ? scores
        : points.map((point) => colors.get(point.label) ?? (coveragePresentation ? unknownCoverageClassColor : labelColors[0])),
      ...(visualizeDisagreement ? { colorscale: disagreementColorscale, cmin: 0, cmax: 1, showscale: false } : numericColor ? {
        colorscale: coveragePresentation ? streamlitTurboColorscale : "Turbo" as const,
        showscale: true,
        colorbar: { title: { text: coveragePresentation?.scoreLabel ?? "Score" }, thickness: 12 },
      } : {}),
      ...(coveragePresentation ? { opacity: 0.85 } : {
        symbol: points.map((point) => point.split.toLowerCase() === "test"
          ? "square" : point.split.toLowerCase() === "valid" ? "diamond" : "circle"),
        line: { color: "#ffffff", width: 1 },
      }),
    },
    ...(selectedPositions.length ? { selectedpoints: selectedPositions } : {}),
    selected: { marker: { opacity: 1 } },
    unselected: { marker: { opacity: 0.55 } },
    hovertemplate: visualizeDisagreement ? "%{text}<br>分歧：%{marker.color:.2f}<extra></extra>"
      : coveragePresentation ? "%{text}<extra></extra>" : "%{text}<br>X: %{x:.3f}<br>Y: %{y:.3f}<extra></extra>",
  }];
  if (candidatePoints.length) {
    data.push({
      type: traceType,
      mode: "markers",
      ...(coveragePresentation ? { name: coverageCandidateLabel(candidatePoints[0].role) } : {}),
      x: candidatePoints.map((point) => point.x),
      y: candidatePoints.map((point) => point.y),
      text: candidatePoints.map((point) => coveragePresentation?.candidateText(point)
        ?? `${point.filename}<br>Class: ${point.label}<br>Split: ${point.split}`
        + `<br>${point.role === "pool" ? "Candidate pool" : "External reference"}`
        + (point.score == null ? "" : `<br>${point.role === "pool" ? "Gap score" : "Distance to main"}: ${point.score.toFixed(3)}`)
        + (point.provisional_label ? `<br>Provisional class: ${point.provisional_label}` : "")),
      customdata: candidatePoints.map((point) => point.index),
      marker: {
        size: candidatePoints.map((point) => {
          const size = coveragePresentation?.candidateSize(point) ?? 11;
          return selectedCandidates.has(point.index) ? size + 4 : size;
        }),
        color: coveragePresentation ? coverageCandidateColor : candidatePoints.map((point) => point.role === "pool" ? "#f08a24" : "#263238"),
        symbol: "diamond",
        opacity: coveragePresentation ? 0.9 : 0.96,
        line: { color: "#ffffff", width: coveragePresentation ? 1 : 1.5 },
      },
      ...(selectedCandidatePositions.length ? { selectedpoints: selectedCandidatePositions } : {}),
      hovertemplate: coveragePresentation ? "%{text}<extra></extra>" : "%{text}<br>X: %{x:.3f}<br>Y: %{y:.3f}<extra></extra>",
    });
  }
  if (visualizeDisagreement) {
    const x: Array<number | null> = [];
    const y: Array<number | null> = [];
    for (const [leftIndex, rightIndex] of visualizeDisagreement.pairs) {
      const left = points[pointPositions.get(leftIndex) ?? -1];
      const right = points[pointPositions.get(rightIndex) ?? -1];
      if (!left || !right) continue;
      x.push(left.x, right.x, null);
      y.push(left.y, right.y, null);
    }
    data.push({ type: traceType, mode: "lines", x, y, line: { color: "#c94747", width: 1 }, hoverinfo: "skip" });
  }
  const layout: Partial<Layout> = {
    autosize: true,
    height: chartHeight,
    margin: { l: 50, r: 12, t: coveragePresentation && numericColor ? 34 : 12, b: 42 },
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff",
    showlegend: false,
    dragmode: dragMode,
    uirevision: viewKey,
    xaxis: { title: { text: axisTitles[0] }, gridcolor: "#e5eaf1", zerolinecolor: "#d7dde7" },
    yaxis: { title: { text: axisTitles[1] }, gridcolor: "#e5eaf1", zerolinecolor: "#d7dde7" },
    annotations: coveragePresentation?.blockLabels.map(({ blockId, x, y }) => ({
      x, y, text: String(blockId), showarrow: false,
      bgcolor: "rgba(255,255,255,0.76)", borderpad: 2, font: { size: 16, color: "#111827" },
    })),
  };

  function selectPoint(event: Readonly<PlotMouseEvent>) {
    const point = event.points?.[0];
    const custom = point?.customdata;
    if (typeof custom !== "number") return;
    if (point.curveNumber === 1) onToggleCandidateSelection?.(custom);
    else if (onPointerSelect) {
      if (!selectingArea) onPointerSelect(custom, event.event?.shiftKey ?? false);
    } else onToggleSelection(custom);
  }

  function selectPoints(event: Readonly<PlotSelectionEvent>) {
    const mainIndices = event.points
      .filter((point) => point.curveNumber !== 1)
      .map((point) => point.customdata)
      .filter((custom): custom is number => typeof custom === "number")
      .filter(Number.isInteger);
    const candidateIndices = event.points
      .filter((point) => point.curveNumber === 1)
      .map((point) => point.customdata)
      .filter((custom): custom is number => typeof custom === "number")
      .filter(Number.isInteger);
    if (mainIndices.length || candidateIndices.length) onAddSelection(mainIndices, candidateIndices);
  }

  return (
    <div className={`plot-frame plot-frame-2d${visualizeMain ? " visualize-plot-frame" : ""}`} data-testid={testIdPrefix === "embedding" ? "embedding-plot" : `${testIdPrefix}-plot`}>
      <div className="selection-mode" role="group" aria-label={t("2D selection mode", "2D 選取方式")}>
        {visualizeMain && <button type="button" aria-pressed={dragMode === "pan"}
          onClick={() => setDragMode("pan")}>{t("Pan", "平移")}</button>}
        <button
          type="button"
          data-testid={`${testIdPrefix}-selection-mode-box`}
          aria-pressed={dragMode === "select"}
          onClick={() => setDragMode("select")}
        >{t("Box select", "框選")}</button>
        <button
          type="button"
          data-testid={`${testIdPrefix}-selection-mode-lasso`}
          aria-pressed={dragMode === "lasso"}
          onClick={() => setDragMode("lasso")}
        >{t("Lasso", "套索")}</button>
      </div>
      <Plot
        data={data}
        layout={layout}
        config={{
          ...plotlyToolbar[language], scrollZoom: true, displayModeBar: true,
          ...(coveragePresentation || visualizeMain || testIdPrefix === "block" ? { modeBarButtonsToRemove: ["select2d", "lasso2d"] } : {}),
        }}
        useResizeHandler
        style={{ width: "100%", height: chartHeight }}
        onInitialized={(_, graph) => { graphRef.current = graph; }}
        onClick={selectPoint}
        onSelected={selectPoints}
        onRelayout={visualizeMain ? ({ dragmode }) => {
          if (dragmode === "pan" || dragmode === "zoom" || dragmode === "select" || dragmode === "lasso") {
            setDragMode(dragmode);
          }
        } : undefined}
      />
      {coveragePresentation || visualizeMain ? (
        <ChartPointControls points={points} selectedIndices={selectedIndices} onToggleSelection={onToggleSelection} testIdPrefix={testIdPrefix}
          candidatePoints={candidatePoints} selectedCandidateIndices={selectedCandidateIndices} onToggleCandidateSelection={onToggleCandidateSelection} />
      ) : <div className="screen-reader-points" role="group" aria-label={t("Accessible 2D points", "可用鍵盤選取的 2D 資料點")}>
        {points.map((point) => (
          <button
            key={point.index}
            type="button"
            data-testid={`${testIdPrefix}-point`}
            aria-label={t(
              `Select ${point.filename}, ${point.label}, ${point.split}`,
              `選取 ${point.filename}，類別 ${point.label || "未標註"}，資料分割 ${point.split || "未指定"}`,
            )}
            aria-pressed={selectedIndices.includes(point.index)}
            onClick={() => onToggleSelection(point.index)}
          />
        ))}
        {candidatePoints.map((point) => (
          <button
            key={`candidate-${point.index}`}
            type="button"
            data-testid={`${testIdPrefix}-candidate-point`}
            aria-label={t(
              `Select candidate ${point.filename}, ${point.label}, ${point.split}`,
              `選取${point.role === "pool" ? "候選" : "外部參照"} ${point.filename}，類別 ${point.label || "未標註"}，資料分割 ${point.split || "未指定"}`,
            )}
            aria-pressed={selectedCandidateIndices.includes(point.index)}
            onClick={() => onToggleCandidateSelection?.(point.index)}
          />
        ))}
      </div>}
    </div>
  );
}

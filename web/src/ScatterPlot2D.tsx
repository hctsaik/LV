import { useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";
import type { Data, Layout, PlotMouseEvent, PlotSelectionEvent } from "plotly.js";
import type { CoverageCandidatePoint, EmbeddingPoint } from "./api";
import ChartPointControls from "./ChartPointControls";
import { coverageCandidateColor, coverageCandidateLabel, unknownCoverageClassColor, type CoveragePlotPresentation } from "./coverageChartPresentation";
import { streamlitTurboColorscale } from "./visualizeChartPresentation";

const Plot = createPlotlyComponent(Plotly);
const labelColors = ["#4976d0", "#e08144", "#38a27c", "#9a6cc3", "#c95567", "#718096"];

function colorMap(points: EmbeddingPoint[], palette: string[]) {
  const labels = [...new Set(points.map((point) => point.label))].sort();
  return new Map(labels.map((label, index) => [label, palette[index % palette.length]]));
}

export default function ScatterPlot2D({
  points,
  selectedIndices,
  onToggleSelection,
  onAddSelection,
  candidatePoints = [],
  selectedCandidateIndices = [],
  onToggleCandidateSelection,
  onAddCandidateSelection,
  viewKey,
  testIdPrefix = "embedding",
  colorValues,
  axisTitles = ["Component 1", "Component 2"],
  classColors,
  coveragePresentation,
}: {
  points: EmbeddingPoint[];
  selectedIndices: number[];
  onToggleSelection: (index: number) => void;
  onAddSelection: (indices: number[]) => void;
  candidatePoints?: CoverageCandidatePoint[];
  selectedCandidateIndices?: number[];
  onToggleCandidateSelection?: (index: number) => void;
  onAddCandidateSelection?: (indices: number[]) => void;
  viewKey: string;
  testIdPrefix?: string;
  colorValues?: number[];
  axisTitles?: readonly [string, string];
  classColors?: ReadonlyMap<string, string>;
  coveragePresentation?: CoveragePlotPresentation;
}) {
  const [selectionMode, setSelectionMode] = useState<false | "select" | "lasso">(coveragePresentation ? "select" : false);
  const colors = coveragePresentation?.colors ?? classColors ?? colorMap(points, labelColors);
  const numericColor = colorValues !== undefined && colorValues.length === points.length;
  const chartHeight = coveragePresentation?.height ?? 440;
  // Use the same SVG-to-WebGL threshold as the Streamlit coverage chart.
  const traceType = coveragePresentation && points.length > 2000 ? "scattergl" : "scatter";
  const selected = new Set(selectedIndices);
  const selectedCandidates = new Set(selectedCandidateIndices);
  const pointPositions = new Map(points.map((point, position) => [point.index, position]));
  const selectedPositions = selectedIndices
    .map((index) => pointPositions.get(index))
    .filter((position): position is number => position !== undefined);
  const selectedCandidatePositions = selectedCandidateIndices
    .map((index) => candidatePoints.findIndex((point) => point.index === index))
    .filter((position) => position >= 0);
  const data: Data[] = [{
    type: traceType,
    mode: "markers",
    ...(coveragePresentation ? { name: "資料集" } : {}),
    x: points.map((point) => point.x),
    y: points.map((point) => point.y),
    text: points.map((point, position) => coveragePresentation?.pointText(point, position)
      ?? `${point.filename}<br>Class: ${point.label}<br>Split: ${point.split}`),
    customdata: points.map((point) => point.index),
    marker: {
      size: points.map((point, position) => {
        const baseSize = coveragePresentation?.pointSizes[position] ?? 8;
        return selected.has(point.index) ? Math.max(11, baseSize) : baseSize;
      }),
      color: numericColor
        ? colorValues
        : points.map((point) => colors.get(point.label) ?? (coveragePresentation ? unknownCoverageClassColor : labelColors[0])),
      ...(numericColor ? {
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
    hovertemplate: coveragePresentation ? "%{text}<extra></extra>" : "%{text}<br>X: %{x:.3f}<br>Y: %{y:.3f}<extra></extra>",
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
  const layout: Partial<Layout> = {
    autosize: true,
    height: chartHeight,
    margin: { l: 50, r: 12, t: coveragePresentation && numericColor ? 34 : 12, b: 42 },
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff",
    showlegend: false,
    dragmode: selectionMode,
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
    else onToggleSelection(custom);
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
    if (mainIndices.length) onAddSelection(mainIndices);
    if (candidateIndices.length) onAddCandidateSelection?.(candidateIndices);
  }

  return (
    <div className="plot-frame plot-frame-2d" data-testid={testIdPrefix === "embedding" ? "embedding-plot" : `${testIdPrefix}-plot`}>
      <div className="selection-mode" role="group" aria-label="2D selection mode">
        <button
          type="button"
          data-testid={`${testIdPrefix}-selection-mode-box`}
          aria-pressed={selectionMode === "select"}
          onClick={() => setSelectionMode("select")}
        >Box select</button>
        <button
          type="button"
          data-testid={`${testIdPrefix}-selection-mode-lasso`}
          aria-pressed={selectionMode === "lasso"}
          onClick={() => setSelectionMode("lasso")}
        >Lasso</button>
      </div>
      <Plot
        data={data}
        layout={layout}
        config={{
          responsive: true, displaylogo: false, scrollZoom: true, displayModeBar: true,
          ...(coveragePresentation || testIdPrefix === "block" ? { modeBarButtonsToRemove: ["select2d", "lasso2d"] } : {}),
        }}
        useResizeHandler
        style={{ width: "100%", height: chartHeight }}
        onClick={selectPoint}
        onSelected={selectPoints}
      />
      {coveragePresentation ? (
        <ChartPointControls points={points} selectedIndices={selectedIndices} onToggleSelection={onToggleSelection} testIdPrefix={testIdPrefix}
          candidatePoints={candidatePoints} selectedCandidateIndices={selectedCandidateIndices} onToggleCandidateSelection={onToggleCandidateSelection} />
      ) : <div className="screen-reader-points" role="group" aria-label="Accessible 2D points">
        {points.map((point) => (
          <button
            key={point.index}
            type="button"
            data-testid={`${testIdPrefix}-point`}
            aria-label={`Select ${point.filename}, ${point.label}, ${point.split}`}
            aria-pressed={selectedIndices.includes(point.index)}
            onClick={() => onToggleSelection(point.index)}
          />
        ))}
        {candidatePoints.map((point) => (
          <button
            key={`candidate-${point.index}`}
            type="button"
            data-testid={`${testIdPrefix}-candidate-point`}
            aria-label={`Select candidate ${point.filename}, ${point.label}, ${point.split}`}
            aria-pressed={selectedCandidateIndices.includes(point.index)}
            onClick={() => onToggleCandidateSelection?.(point.index)}
          />
        ))}
      </div>}
    </div>
  );
}

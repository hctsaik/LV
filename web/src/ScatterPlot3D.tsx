import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";
import type { Data, Layout, PlotMouseEvent } from "plotly.js";
import type { CoverageCandidatePoint, EmbeddingPoint, KMeansCenter, LabelDisagreementView } from "./api";
import ChartPointControls from "./ChartPointControls";
import PlotCameraControls, { usePlotCamera } from "./PlotCameraControls";
import { plotlyToolbar } from "./plotlyToolbar";
import { useUiLanguage } from "./UiLanguage";
import { disagreementColorscale, splitSymbol, streamlitTurboColorscale, visibleDisagreementPairs } from "./visualizeChartPresentation";
import { coverageCandidateColor, coverageCandidateLabel, unknownCoverageClassColor, type CoveragePlotPresentation } from "./coverageChartPresentation";

const Plot = createPlotlyComponent(Plotly);
const labelColors = ["#4976d0", "#e08144", "#38a27c", "#9a6cc3", "#c95567", "#718096"];
const standardEye = { x: 1.25, y: 1.25, z: 1.25 };
const visualizeEye = { x: 1.85, y: 1.85, z: 1.85 };

function colorMap(points: EmbeddingPoint[], palette: string[]) {
  const labels = [...new Set(points.map((point) => point.label))].sort();
  return new Map(labels.map((label, index) => [label, palette[index % palette.length]]));
}

function objectDescription(point: EmbeddingPoint) {
  return point.obj_index == null ? "" : `, object ${point.obj_index + 1}`;
}

export default function ScatterPlot3D({
  points,
  selectedIndices,
  inspectedIndex,
  onToggleSelection,
  onPointerSelect,
  candidatePoints = [],
  selectedCandidateIndices = [],
  onToggleCandidateSelection,
  viewKey,
  clusterCenters = [],
  colorValues,
  testIdPrefix = "embedding",
  axisTitles = ["Component 1", "Component 2", "Component 3"],
  visualizeClassColors,
  visualizeDisagreement,
  coveragePresentation,
}: {
  points: EmbeddingPoint[];
  selectedIndices: number[];
  inspectedIndex?: number | null;
  onToggleSelection: (index: number) => void;
  onPointerSelect?: (index: number, additive: boolean) => void;
  candidatePoints?: CoverageCandidatePoint[];
  selectedCandidateIndices?: number[];
  onToggleCandidateSelection?: (index: number) => void;
  viewKey: string;
  clusterCenters?: KMeansCenter[];
  colorValues?: number[];
  testIdPrefix?: string;
  axisTitles?: readonly [string, string, string];
  visualizeClassColors?: ReadonlyMap<string, string>;
  visualizeDisagreement?: LabelDisagreementView;
  coveragePresentation?: CoveragePlotPresentation;
}) {
  const { language } = useUiLanguage();
  const defaultEye = visualizeClassColors ? visualizeEye : standardEye;
  const { plot, setPlot, camera, onRelayout } = usePlotCamera(viewKey, defaultEye);
  const colors = coveragePresentation?.colors ?? visualizeClassColors ?? colorMap(points, labelColors);
  const numericColor = colorValues !== undefined && colorValues.length === points.length;
  const chartHeight = coveragePresentation?.height ?? (visualizeClassColors ? 550 : 440);
  const selected = new Set(selectedIndices);
  const selectedCandidates = new Set(selectedCandidateIndices);
  const selectedCandidatePositions = selectedCandidateIndices
    .map((index) => candidatePoints.findIndex((point) => point.index === index))
    .filter((position) => position >= 0);
  const data: Data[] = [{
    type: "scatter3d",
    mode: "markers",
    ...(coveragePresentation ? { name: "資料集" } : {}),
    x: points.map((point) => point.x),
    y: points.map((point) => point.y),
    z: points.map((point) => point.z),
    text: points.map((point, position) => coveragePresentation?.pointText(point, position)
      ?? point.filename + objectDescription(point)),
    customdata: points.map((point) => [point.index, point.filename, objectDescription(point), point.label, point.split]),
    marker: {
      size: points.map((point, position) => {
        const baseSize = coveragePresentation?.pointSizes[position] ?? (visualizeClassColors ? 4 : 5);
        return !visualizeClassColors && selected.has(point.index) ? Math.max(7, baseSize) : baseSize;
      }),
      color: visualizeDisagreement ? points.map((point) => visualizeDisagreement.scores[point.index]) : numericColor
        ? colorValues
        : points.map((point) => colors.get(point.label) ?? (coveragePresentation ? unknownCoverageClassColor : labelColors[0])),
      ...(numericColor ? {
        colorscale: coveragePresentation ? streamlitTurboColorscale : "Turbo" as const,
        showscale: true,
        colorbar: { title: { text: coveragePresentation?.scoreLabel ?? "Score" }, thickness: 12 },
      } : {}),
      ...(visualizeDisagreement ? { colorscale: disagreementColorscale, cmin: 0, cmax: 1 } : {}),
      ...(visualizeClassColors && !visualizeDisagreement ? { symbol: points.map((point) => splitSymbol(point.split)) } : {}),
      opacity: coveragePresentation ? 0.85 : visualizeClassColors ? 0.8 : 0.9,
      ...(coveragePresentation ? {} : { line: { color: "#ffffff", width: 0.5 } }),
    },
    hovertemplate: coveragePresentation ? "%{text}<extra></extra>" : visualizeDisagreement
      ? "%{customdata[1]}%{customdata[2]}<br>分歧：%{marker.color:.2f}<br>#%{customdata[0]}<extra></extra>" : visualizeClassColors
      ? "%{customdata[1]}%{customdata[2]}<br>Label: %{customdata[3]}<br>Split: %{customdata[4]}<br>#%{customdata[0]}<extra></extra>"
      : "%{customdata[1]}%{customdata[2]}<br>Class: %{customdata[3]}<br>Split: %{customdata[4]}<br>X: %{x:.3f}<br>Y: %{y:.3f}<br>Z: %{z:.3f}<extra></extra>",
  }];
  if (candidatePoints.length) {
    data.push({
      type: "scatter3d",
      mode: "markers",
      ...(coveragePresentation ? { name: coverageCandidateLabel(candidatePoints[0].role) } : {}),
      x: candidatePoints.map((point) => point.x),
      y: candidatePoints.map((point) => point.y),
      z: candidatePoints.map((point) => point.z),
      text: candidatePoints.map((point) => coveragePresentation?.candidateText(point)
        ?? `${point.filename}${objectDescription(point)}`
        + `<br>Class: ${point.label}<br>Split: ${point.split}`
        + `<br>${point.role === "pool" ? "Candidate pool" : "External reference"}`
        + (point.score == null ? "" : `<br>${point.role === "pool" ? "Gap score" : "Distance to main"}: ${point.score.toFixed(3)}`)
        + (point.provisional_label ? `<br>Provisional class: ${point.provisional_label}` : "")),
      customdata: candidatePoints.map((point) => [point.index, point.filename, objectDescription(point), point.label, point.split]),
      marker: {
        size: candidatePoints.map((point) => {
          const size = coveragePresentation?.candidateSize(point) ?? 7;
          return selectedCandidates.has(point.index) ? size + 2 : size;
        }),
        color: coveragePresentation ? coverageCandidateColor : candidatePoints.map((point) => point.role === "pool" ? "#f08a24" : "#263238"),
        symbol: "diamond",
        opacity: coveragePresentation ? 0.9 : 0.96,
        line: { color: "#ffffff", width: coveragePresentation ? 1 : 1.5 },
      },
      ...(selectedCandidatePositions.length ? { selectedpoints: selectedCandidatePositions } : {}),
      hovertemplate: coveragePresentation ? "%{text}<extra></extra>" : "%{text}<br>X: %{x:.3f}<br>Y: %{y:.3f}<br>Z: %{z:.3f}<extra></extra>",
    });
  }
  if (visualizeDisagreement) {
    const edges = visibleDisagreementPairs(points, visualizeDisagreement.pairs);
    if (edges.length) data.push({
      type: "scatter3d",
      mode: "lines",
      name: "相鄰異類",
      x: edges.flatMap(([a, b]) => [a.x, b.x, null]),
      y: edges.flatMap(([a, b]) => [a.y, b.y, null]),
      z: edges.flatMap(([a, b]) => [a.z, b.z, null]),
      line: { width: 1, color: "rgba(214,39,40,0.35)" },
      hoverinfo: "skip",
      showlegend: false,
    });
  }
  const highlighted = visualizeClassColors && (selected.size || inspectedIndex != null)
    ? points.filter((point) => selected.has(point.index) || point.index === inspectedIndex)
    : [];
  if (highlighted.length) {
    data.push({
      type: "scatter3d",
      mode: "markers",
      x: highlighted.map((point) => point.x),
      y: highlighted.map((point) => point.y),
      z: highlighted.map((point) => point.z),
      customdata: highlighted.map((point) => [point.index]),
      marker: { symbol: "circle-open", size: 12, color: "#222222" },
      hoverinfo: "skip",
      showlegend: false,
    });
  }
  if (!visualizeClassColors && clusterCenters.length) {
    data.push({
      type: "scatter3d",
      mode: "text",
      x: clusterCenters.map((center) => center.x),
      y: clusterCenters.map((center) => center.y),
      z: clusterCenters.map((center) => center.z),
      text: clusterCenters.map((center) => `#${center.block_id}`),
      textposition: "top center",
      textfont: { size: 18, color: "#111827" },
      hoverinfo: "skip",
      showlegend: false,
    });
  }
  const layout: Partial<Layout> = {
    autosize: true,
    height: chartHeight,
    margin: coveragePresentation ? { l: 12, r: 12, t: 12, b: 26 }
      : visualizeClassColors ? { l: 4, r: 4, t: 8, b: 22 } : { l: 4, r: 4, t: 5, b: 4 },
    paper_bgcolor: "#ffffff",
    showlegend: false,
    uirevision: viewKey,
    scene: {
      dragmode: "orbit",
      camera,
      xaxis: { title: { text: axisTitles[0] }, backgroundcolor: "#ffffff", gridcolor: "#e5eaf1", ...(visualizeClassColors ? { nticks: 4 } : {}) },
      yaxis: { title: { text: axisTitles[1] }, backgroundcolor: "#ffffff", gridcolor: "#e5eaf1", ...(visualizeClassColors ? { nticks: 5 } : {}) },
      zaxis: { title: { text: axisTitles[2] }, backgroundcolor: "#ffffff", gridcolor: "#e5eaf1", ...(visualizeClassColors ? { nticks: 5 } : {}) },
      bgcolor: "#ffffff",
      ...(visualizeClassColors ? {
        annotations: clusterCenters.map((center) => ({
          x: center.x,
          y: center.y,
          z: center.z,
          text: String(center.block_id),
          showarrow: false,
          yshift: 12,
          font: { size: 18, color: "#111827" },
          bgcolor: "rgba(255,255,255,0.7)",
          borderpad: 2,
        })),
      } : {}),
      ...(coveragePresentation ? {
        annotations: coveragePresentation.blockLabels.map(({ blockId, x, y, z }) => ({
          x, y, z, text: String(blockId), showarrow: false,
          bgcolor: "rgba(255,255,255,0.76)", borderpad: 2, font: { size: 16, color: "#111827" },
        })),
      } : {}),
    },
  };

  function selectPoint(event: Readonly<PlotMouseEvent>) {
    const point = event.points?.[0];
    const custom = point?.customdata;
    if (!Array.isArray(custom)) return;
    const index = Number(custom[0]);
    if (candidatePoints.length && point.curveNumber === 1) onToggleCandidateSelection?.(index);
    else if (onPointerSelect) onPointerSelect(index, event.event?.shiftKey ?? false);
    else onToggleSelection(index);
  }

  return (
    <div className="plot-frame plot-frame-3d" data-testid={`${testIdPrefix}-plot-3d`}>
      <PlotCameraControls plot={plot} defaultEye={defaultEye} axisTitles={axisTitles} />
      <Plot
        data={data}
        layout={layout}
        config={{ ...plotlyToolbar[language], scrollZoom: true }}
        useResizeHandler
        style={{ width: "100%", height: chartHeight }}
        onInitialized={(_, graph) => setPlot(graph)}
        onRelayout={onRelayout}
        onClick={visualizeClassColors || coveragePresentation ? undefined : selectPoint}
      />
      <ChartPointControls points={points} selectedIndices={selectedIndices} onToggleSelection={onToggleSelection} testIdPrefix={testIdPrefix}
        candidatePoints={candidatePoints} selectedCandidateIndices={selectedCandidateIndices} onToggleCandidateSelection={onToggleCandidateSelection} />
    </div>
  );
}

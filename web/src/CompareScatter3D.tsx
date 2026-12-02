import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";
import type { Data, Layout, PlotMouseEvent } from "plotly.js";
import type { ComparisonBlockCenter, ComparisonPoint } from "./api";
import type { ComparisonGroups } from "./CompareDistributions";
import PlotCameraControls, { usePlotCamera } from "./PlotCameraControls";
import { ChartPointList } from "./ChartPointControls";
import { plotlyToolbar } from "./plotlyToolbar";
import { useUiLanguage } from "./UiLanguage";

const Plot = createPlotlyComponent(Plotly);
const defaultEye = { x: 1.8, y: 1.9, z: 1.4 };

export default function CompareScatter3D({
  points,
  groups,
  blockCenters,
  selected,
  onSelect,
  viewKey,
}: {
  points: ComparisonPoint[];
  groups: ComparisonGroups;
  blockCenters: ComparisonBlockCenter[];
  selected: string[];
  onSelect: (point: ComparisonPoint) => void;
  viewKey: string;
}) {
  const { language, t } = useUiLanguage();
  const axisTitles = [t("Component 1", "成分 1"), t("Component 2", "成分 2"), t("Component 3", "成分 3")] as const;
  const { plot, setPlot, camera, onRelayout } = usePlotCamera(viewKey, defaultEye);
  const selectedKeys = new Set(selected);
  const data: Data[] = (["A", "B"] as const).map((group) => {
    const values = points.filter((point) => point.group === group);
    const style = groups[group];
    return {
      type: "scatter3d",
      mode: "markers",
      name: style.name,
      x: values.map((point) => point.x),
      y: values.map((point) => point.y),
      z: values.map((point) => point.z),
      text: values.map((point) => `${style.name} · ${point.filename}`),
      customdata: values.map((point) => [point.group, point.index]),
      marker: {
        color: style.color,
        symbol: style.symbol,
        size: values.map((point) => selectedKeys.has(`${point.group}:${point.index}`) ? 7 : 4),
        opacity: 0.8,
        line: { color: "#ffffff", width: 0.5 },
      },
      hovertemplate: "%{text}<extra></extra>",
    } as Data;
  });
  const layout: Partial<Layout> = {
    autosize: true,
    height: 440,
    margin: { l: 30, r: 30, t: 12, b: 32 },
    paper_bgcolor: "#ffffff",
    showlegend: false,
    font: { color: "#44546a", size: 12 },
    uirevision: viewKey,
    scene: {
      dragmode: "orbit",
      aspectmode: "cube",
      camera,
      xaxis: { title: { text: axisTitles[0] }, backgroundcolor: "#ffffff", gridcolor: "#e5eaf1" },
      yaxis: { title: { text: axisTitles[1] }, backgroundcolor: "#ffffff", gridcolor: "#e5eaf1" },
      zaxis: { title: { text: axisTitles[2] }, backgroundcolor: "#ffffff", gridcolor: "#e5eaf1" },
      bgcolor: "#ffffff",
      annotations: blockCenters.map((center) => ({
        x: center.x, y: center.y, z: center.z,
        text: String(center.block_id), showarrow: false,
        bgcolor: "rgba(255,255,255,0.90)", borderpad: 2,
        font: { size: 15, color: "#182840" },
      })),
    },
  };

  function selectPoint(event: Readonly<PlotMouseEvent>) {
    const custom = event.points?.[0]?.customdata;
    if (Array.isArray(custom)) {
      const found = points.find((point) => point.group === custom[0] && point.index === Number(custom[1]));
      if (found) onSelect(found);
    }
  }

  return (
    <div className="plot-frame plot-frame-3d" data-testid="comparison-plot-3d">
      <PlotCameraControls plot={plot} defaultEye={defaultEye} axisTitles={axisTitles} />
      <Plot
        data={data}
        layout={layout}
        config={{ ...plotlyToolbar[language], scrollZoom: true }}
        useResizeHandler
        style={{ width: "100%", height: "440px" }}
        onInitialized={(_, graph) => setPlot(graph)}
        onRelayout={onRelayout}
        onClick={selectPoint}
      />
      <ChartPointList entries={points.map((point) => ({
        key: `${point.group}:${point.index}`, filename: point.filename,
        metadata: [groups[point.group].name, point.label].filter(Boolean).join(" · "),
        selected: selectedKeys.has(`${point.group}:${point.index}`), testId: "comparison-point",
        toggle: () => onSelect(point),
      }))} />
    </div>
  );
}

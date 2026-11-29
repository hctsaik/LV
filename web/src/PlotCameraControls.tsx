import { useRef, useState } from "react";
import Plotly from "plotly.js-dist-min";
import type { Layout, PlotRelayoutEvent } from "plotly.js";
import "./chartControls.css";

const center = { x: 0, y: 0, z: 0 };
const zUp = { x: 0, y: 0, z: 1 };
type CameraPoint = typeof center;
type Camera = NonNullable<NonNullable<Layout["scene"]>["camera"]>;

export function usePlotCamera(viewKey: string, defaultEye: CameraPoint) {
  const [plot, setPlot] = useState<HTMLElement | null>(null);
  const lastCamera = useRef<{ viewKey: string; camera: Camera } | null>(null);
  const camera = lastCamera.current?.viewKey === viewKey ? lastCamera.current.camera : { eye: defaultEye };

  function onRelayout(update: Readonly<PlotRelayoutEvent>) {
    const changedCamera = (update as { "scene.camera"?: Camera })["scene.camera"];
    if (changedCamera) lastCamera.current = { viewKey, camera: changedCamera };
  }

  return { plot, setPlot, camera, onRelayout };
}

export default function PlotCameraControls({ plot, defaultEye, axisTitles }: {
  plot: HTMLElement | null;
  defaultEye: CameraPoint;
  axisTitles: readonly [string, string, string];
}) {
  const [message, setMessage] = useState("");
  const views = [
    { label: "Perspective", name: "Reset to perspective view", eye: defaultEye, up: zUp },
    { label: "XY", name: `View ${axisTitles[0]} and ${axisTitles[1]}`, eye: { x: 0, y: 0, z: 2.6 }, up: { x: 0, y: 1, z: 0 } },
    { label: "XZ", name: `View ${axisTitles[0]} and ${axisTitles[2]}`, eye: { x: 0, y: -2.6, z: 0 }, up: zUp },
    { label: "YZ", name: `View ${axisTitles[1]} and ${axisTitles[2]}`, eye: { x: 2.6, y: 0, z: 0 }, up: zUp },
  ];

  async function showView(name: string, camera: Camera) {
    if (!plot) return;
    try {
      await Plotly.relayout(plot, { "scene.camera": camera } as Partial<Layout>);
      setMessage(`${name} shown`);
    } catch {
      setMessage("3D view could not be changed. Try again.");
    }
  }

  return (
    <div className="plot-camera-controls" role="group" aria-label="3D camera views">
      <span aria-hidden="true">View</span>
      {views.map(({ label, name, eye, up }) => <button key={label} type="button" aria-label={name}
        disabled={!plot} onClick={() => void showView(label, { eye, up, center })}>{label}</button>)}
      <span className="chart-sr-only" role="status">{message}</span>
    </div>
  );
}

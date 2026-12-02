import { useRef, useState } from "react";
import Plotly from "plotly.js-dist-min";
import type { Layout, PlotRelayoutEvent } from "plotly.js";
import { useUiLanguage } from "./UiLanguage";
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
  const { t } = useUiLanguage();
  const [message, setMessage] = useState("");
  const views = [
    { label: t("Perspective", "立體"), name: t("Reset to perspective view", "重設立體視角"), eye: defaultEye, up: zUp },
    { label: "XY", name: t(`View ${axisTitles[0]} and ${axisTitles[1]}`, `查看 ${axisTitles[0]} 與 ${axisTitles[1]}`), eye: { x: 0, y: 0, z: 2.6 }, up: { x: 0, y: 1, z: 0 } },
    { label: "XZ", name: t(`View ${axisTitles[0]} and ${axisTitles[2]}`, `查看 ${axisTitles[0]} 與 ${axisTitles[2]}`), eye: { x: 0, y: -2.6, z: 0 }, up: zUp },
    { label: "YZ", name: t(`View ${axisTitles[1]} and ${axisTitles[2]}`, `查看 ${axisTitles[1]} 與 ${axisTitles[2]}`), eye: { x: 2.6, y: 0, z: 0 }, up: zUp },
  ];

  async function showView(name: string, camera: Camera) {
    if (!plot) return;
    try {
      await Plotly.relayout(plot, { "scene.camera": camera } as Partial<Layout>);
      setMessage(t(`${name} shown`, `已切換至 ${name} 視角`));
    } catch {
      setMessage(t("3D view could not be changed. Try again.", "無法切換 3D 視角，請重試。"));
    }
  }

  return (
    <div className="plot-camera-controls" role="group" aria-label={t("3D camera views", "3D 視角")}>
      <span aria-hidden="true">{t("View", "視角")}</span>
      {views.map(({ label, name, eye, up }) => <button key={label} type="button" aria-label={name}
        disabled={!plot} onClick={() => void showView(label, { eye, up, center })}>{label}</button>)}
      <span className="chart-sr-only" role="status">{message}</span>
    </div>
  );
}

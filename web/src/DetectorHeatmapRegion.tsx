import { useState, type PointerEvent } from "react";
import { useUiLanguage } from "./UiLanguage";

export type HeatmapRoi = [number, number, number, number];

type Props = {
  imageUrl: string;
  sourceSize: [number, number];
  onCompare: (roi: HeatmapRoi | null) => Promise<void>;
  disabled?: boolean;
};

type Point = [number, number];
type Coordinates = [string, string, string, string];
type Drag = { pointerId: number; start: Point; end: Point };

const emptyCoordinates: Coordinates = ["", "", "", ""];
const coordinateLabels = ["x1", "y1", "x2", "y2"] as const;

function pointAt(event: PointerEvent<HTMLDivElement>): Point {
  const bounds = event.currentTarget.getBoundingClientRect();
  const clamp = (value: number) => Math.max(0, Math.min(1, value));
  return [clamp((event.clientX - bounds.left) / bounds.width), clamp((event.clientY - bounds.top) / bounds.height)];
}

function rectangle(start: Point, end: Point): HeatmapRoi {
  return [Math.min(start[0], end[0]), Math.min(start[1], end[1]), Math.max(start[0], end[0]), Math.max(start[1], end[1])];
}

function validRoi(draft: Coordinates): HeatmapRoi | null {
  if (draft.some((coordinate) => !coordinate.trim())) return null;
  const values = draft.map(Number) as HeatmapRoi;
  return values.every((value) => Number.isFinite(value) && value >= 0 && value <= 1)
    && values[2] > values[0] && values[3] > values[1] ? values : null;
}

export default function DetectorHeatmapRegion({ imageUrl, sourceSize, onCompare, disabled }: Props) {
  const { t } = useUiLanguage();
  const [coordinates, setCoordinates] = useState<Coordinates>(emptyCoordinates);
  const [drag, setDrag] = useState<Drag | null>(null);
  const [imageStatus, setImageStatus] = useState<"loading" | "ready" | "unavailable">("loading");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const roi = validRoi(coordinates);
  const preview = drag ? rectangle(drag.start, drag.end) : roi;
  const hasCoordinates = coordinates.some((coordinate) => coordinate.trim());
  const invalid = hasCoordinates && !roi;
  const ready = imageStatus === "ready" && !disabled && !busy;

  function start(event: PointerEvent<HTMLDivElement>) {
    if (!ready || !event.isPrimary || event.button !== 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    const point = pointAt(event);
    setError("");
    setDrag({ pointerId: event.pointerId, start: point, end: point });
  }

  function move(event: PointerEvent<HTMLDivElement>) {
    if (drag?.pointerId === event.pointerId) setDrag({ ...drag, end: pointAt(event) });
  }

  function finish(event: PointerEvent<HTMLDivElement>) {
    if (drag?.pointerId !== event.pointerId) return;
    const roi = rectangle(drag.start, pointAt(event));
    const quantized = roi.map((value) => value.toFixed(4)) as Coordinates;
    setDrag(null);
    if (!validRoi(quantized)) return;
    setCoordinates(quantized);
  }

  async function compare() {
    if (!ready || invalid || drag) return;
    setBusy(true);
    setError("");
    try {
      await onCompare(roi);
    } catch (reason) {
      setError(reason instanceof Error && reason.message
        ? reason.message : t("Could not open comparison for this heatmap.", "無法從這張熱圖開啟對照搜尋。"));
    } finally {
      setBusy(false);
    }
  }

  return <section className="diagnostic-head-panel" data-testid="detector-heatmap-comparison" aria-label={t("Find comparisons from the heatmap", "從熱圖找對照")}>
    <details className="diagnostic-warnings">
      <summary>{t("Draw a heatmap region to find comparisons", "圈選熱圖中的可疑區域找對照")}</summary>
      <p>{t("Draw a region on the full heatmap or enter normalized coordinates. This creates a separate region for comparison.", "可在完整熱圖上框選，或輸入正規化座標。此區域會另存為對照搜尋起點。")}</p>
      <div className="fp-image-stage fp-image-stage-drawing" data-testid="detector-heatmap-roi-stage"
        style={{ display: "block", width: "100%", maxWidth: `${400 * sourceSize[0] / sourceSize[1]}px`, maxHeight: "none",
          aspectRatio: `${sourceSize[0]} / ${sourceSize[1]}`, marginInline: "auto", background: "#f1f3f6" }}
        onPointerDown={start} onPointerMove={move} onPointerUp={finish}
        onPointerCancel={() => setDrag(null)} onLostPointerCapture={() => setDrag(null)}>
        <img src={imageUrl} alt={t("Full source heatmap for drawing a comparison region", "可框選對照區域的完整原圖熱圖")}
          draggable={false} style={{ display: "block", width: "100%", height: "100%", objectFit: "fill" }}
          onLoad={(event) => {
            const image = event.currentTarget;
            setImageStatus(image.naturalWidth === sourceSize[0] && image.naturalHeight === sourceSize[1] ? "ready" : "unavailable");
          }} onError={() => setImageStatus("unavailable")} />
        {preview && <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true" data-testid="detector-heatmap-roi-outline">
          <rect className="fp-draft-roi" x={preview[0]} y={preview[1]} width={preview[2] - preview[0]} height={preview[3] - preview[1]}
            style={{ strokeWidth: 2, strokeDasharray: "5 3" }} />
        </svg>}
      </div>
      <div className="diagnostic-explanation-controls">
        {coordinateLabels.map((name, index) => <label key={name}>{name}
          <input type="number" min="0" max="1" step="any" inputMode="decimal" aria-label={`ROI ${name}`} disabled={!ready}
            value={coordinates[index]} onChange={(event) => {
              const next = [...coordinates] as Coordinates;
              next[index] = event.target.value;
              setCoordinates(next);
              setError("");
            }} />
        </label>)}
      </div>
      {hasCoordinates && <button type="button" className="secondary-action" disabled={!ready} onClick={() => {
        setCoordinates(emptyCoordinates);
        setError("");
      }}>{t("Clear region", "清除框選")}</button>}
    </details>
    {imageStatus === "unavailable" && <p role="alert">{t("The heatmap could not be matched to the full source image.", "無法將熱圖對齊完整來源影像。")}</p>}
    {invalid && <p role="alert">{t("Enter four coordinates from 0 to 1 with a nonempty rectangle.", "請輸入 0 到 1 之間的四個座標，並建立有面積的矩形。")}</p>}
    {error && <p className="alert alert-error" role="alert">{error}</p>}
    <p role="status" data-testid="detector-heatmap-roi-selection">{roi
      ? `${t("Selected heatmap region", "已圈選熱圖區域")} ${roi.join(", ")}`
      : t("No region is drawn. Comparison will use the original detection box.", "目前沿用原偵測框，可展開後另行框選。")}</p>
    <p>{t("Opening comparison saves the exact heatmap to case evidence.", "開啟對照搜尋時，會把此熱圖保存為案件證據。")}</p>
    <button type="button" className="secondary-action" disabled={!ready || invalid || Boolean(drag)} onClick={() => void compare()}>
      {busy ? t("Opening comparison…", "正在開啟對照搜尋…") : t("Find similar cases from this region", "從此區域找同類案例")}
    </button>
  </section>;
}

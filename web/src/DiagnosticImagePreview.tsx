import type { DiagnosticExplanationResult } from "./api";
import "./diagnosticImagePreview.css";

type DiagnosticImage = Pick<DiagnosticExplanationResult, "grid" | "input_size" | "model_input_png_base64" | "overlay_png_base64" | "overlay_full_strength_png_base64">;

export const defaultDiagnosticOpacity = 0.45;

function png(base64: string) {
  return `data:image/png;base64,${base64}`;
}

export default function DiagnosticImagePreview({ result, overlay, opacity, showGrid, alt, caption }: {
  result: DiagnosticImage;
  overlay?: boolean;
  opacity: number;
  showGrid: boolean;
  alt: string;
  caption: string;
}) {
  const [rows, columns] = result.grid;
  const [width, height] = result.input_size;
  const blend = overlay && opacity !== defaultDiagnosticOpacity;
  const gridLines = [
    ...Array.from({ length: columns - 1 }, (_, i) => `M ${i + 1} 0 V ${rows}`),
    ...Array.from({ length: rows - 1 }, (_, i) => `M 0 ${i + 1} H ${columns}`),
  ].join(" ");

  return <figure className="diagnostic-source-preview">
    <div className="diagnostic-preview-image" style={{ maxWidth: 350 * width / height }}>
      <img
        data-testid={overlay ? "diagnostic-overlay-image" : "diagnostic-model-input-image"}
        src={png(overlay && !blend ? result.overlay_png_base64 : result.model_input_png_base64)}
        alt={alt}
      />
      {blend && <img className="diagnostic-overlay-strength" data-testid="diagnostic-overlay-strength"
        src={png(result.overlay_full_strength_png_base64)} alt="" aria-hidden="true" style={{ opacity }} />}
      {showGrid && <svg className="diagnostic-preview-grid" data-testid="diagnostic-preview-grid"
        viewBox={`0 0 ${columns} ${rows}`} preserveAspectRatio="none" aria-hidden="true">
        <path d={gridLines} vectorEffect="non-scaling-stroke" />
      </svg>}
    </div>
    <figcaption>{caption}</figcaption>
  </figure>;
}

async function decodePng(data: string) {
  const image = new Image();
  image.src = png(data);
  await image.decode();
  return image;
}

export async function exportDiagnosticOverlay(result: DiagnosticImage, opacity: number, showGrid: boolean) {
  const defaultOpacity = opacity === defaultDiagnosticOpacity;
  const base = await decodePng(defaultOpacity ? result.overlay_png_base64 : result.model_input_png_base64);
  const canvas = document.createElement("canvas");
  canvas.width = base.naturalWidth;
  canvas.height = base.naturalHeight;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Canvas rendering is unavailable.");
  context.drawImage(base, 0, 0);
  if (!defaultOpacity && opacity > 0) {
    const evidence = await decodePng(result.overlay_full_strength_png_base64);
    context.globalAlpha = opacity;
    context.drawImage(evidence, 0, 0);
    context.globalAlpha = 1;
  }
  if (showGrid) {
    const [rows, columns] = result.grid;
    context.fillStyle = "#fff";
    for (let column = 1; column < columns; column += 1) {
      context.fillRect(Math.round(column * canvas.width / columns), 0, 1, canvas.height);
    }
    for (let row = 1; row < rows; row += 1) {
      context.fillRect(0, Math.round(row * canvas.height / rows), canvas.width, 1);
    }
  }
  const link = document.createElement("a");
  link.download = "diagnostic-overlay.png";
  link.href = canvas.toDataURL("image/png");
  link.click();
}

import type { EmbeddingPoint, LabelDisagreementView } from "./api";
import type { ProjectionRange } from "./projectionViewport";

// Keep the class and split keys consistent with the Streamlit Visualize plot.
export const visualizeClassPalette = [
  "#e74c3c", "#f39c12", "#2ecc71", "#9b59b6", "#3498db", "#1abc9c", "#95a5a6",
  "#e84393", "#fdcb6e", "#34495e", "#0984e3", "#6c5ce7", "#badc58", "#576574",
];

export const visualizeAxisTitles = {
  en: ["Component 1", "Component 2"],
  "zh-Hant": ["投影分量 1", "投影分量 2"],
} as const;
export const visualizeSceneTitles = ["C1", "C2", "C3"] as const;

// Explicit Python Plotly Turbo stops because the JavaScript name can use a fallback scale.
const turboStops = [
  "#30123b", "#4145ab", "#4675ed", "#39a2fc", "#1bcfd4", "#24eca6", "#61fc6c", "#a4fc3b",
  "#d1e834", "#f3c63a", "#fe9b2d", "#f36315", "#d93806", "#b11901", "#7a0402",
];
export const streamlitTurboColorscale = turboStops.map<[number, string]>((color, index) => [
  index / (turboStops.length - 1), color,
]);
export const disagreementColorscale: Array<[number, string]> = [[0, "#cfd8dc"], [0.5, "#ff9800"], [1, "#d32f2f"]];
const disagreementColorChannels = [[207, 216, 220], [255, 152, 0], [211, 47, 47]];

export function disagreementColor(score: number) {
  const value = Math.min(1, Math.max(0, score));
  const band = value < 0.5 ? 0 : 1;
  const mix = 2 * value - band;
  const channels = disagreementColorChannels[band].map((channel, index) => Math.round(
    channel + (disagreementColorChannels[band + 1][index] - channel) * mix,
  ));
  return `rgb(${channels.join(", ")})`;
}

export function visibleDisagreementPairs(points: EmbeddingPoint[], pairs: LabelDisagreementView["pairs"]) {
  const byIndex = new Map(points.map((point) => [point.index, point]));
  return pairs.flatMap(([left, right]) => {
    const a = byIndex.get(left);
    const b = byIndex.get(right);
    return a && b ? [[a, b] as const] : [];
  });
}

export function splitSymbol(split: string) {
  switch (split.toLowerCase()) {
    case "test": return "square";
    case "valid": return "diamond";
    default: return "circle";
  }
}

export function projectionAxis(values: number[], targetTicks = 5, range?: ProjectionRange) {
  if (!range && !values.length) return { min: -1, max: 1, ticks: [-1, 0, 1], format: String };
  let min = range?.min ?? values[0];
  let max = range?.max ?? values[0];
  if (!range) {
    for (const value of values) {
      min = Math.min(min, value);
      max = Math.max(max, value);
    }
    const spread = max - min;
    const padding = spread > 0 ? spread * 0.06 : (Math.abs(min) * 0.05 || 1);
    min -= padding;
    max += padding;
  }
  const roughStep = (max - min) / targetTicks;
  if (!Number.isFinite(roughStep) || roughStep <= Number.MIN_VALUE) {
    return { min: -1, max: 1, ticks: [-1, 0, 1], format: String };
  }
  const magnitude = 10 ** Math.floor(Math.log10(roughStep));
  const step = ([1, 2, 2.5, 5, 10].find((factor) => factor * magnitude >= roughStep) ?? 10) * magnitude;
  const ticks: number[] = [];
  const firstIndex = Math.ceil(min / step);
  const lastIndex = Math.floor(max / step);
  for (let offset = 0; offset <= Math.min(lastIndex - firstIndex, targetTicks + 1); offset += 1) {
    const tick = (firstIndex + offset) * step;
    if (tick !== ticks.at(-1)) ticks.push(tick);
  }
  const decimals = Math.min(8, Math.max(0, -Math.floor(Math.log10(step))) + (step / magnitude === 2.5 ? 1 : 0));
  const formatter = new Intl.NumberFormat("en", { maximumFractionDigits: decimals });
  const format = (value: number) => value !== 0 && (Math.abs(value) >= 1e6 || Math.abs(value) < 1e-7)
    ? value.toExponential(1)
    : formatter.format(value || 0);
  return { min, max, ticks, format };
}

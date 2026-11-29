import type { CoverageCandidatePoint, CoverageCandidateRole, CoverageObjectView, EmbeddingPoint } from "./api";
import { visualizeClassPalette } from "./visualizeChartPresentation";

export const unknownCoverageClassColor = "#9aa0a6";
export const coverageCandidateColor = "#111111";

export function coverageCandidateLabel(role: CoverageCandidateRole) {
  return role === "pool" ? "候選（新資料夾）" : "外部參照";
}

export function coverageClassColors(points: readonly EmbeddingPoint[]) {
  const classes = [...new Set(points.map((point) => point.label))].sort();
  return new Map(classes.map((label, index) => [label, visualizeClassPalette[index % visualizeClassPalette.length]]));
}

export type CoverageBlockAnnotation = { blockId: number; x: number; y: number; z: number };

export type CoveragePlotPresentation = {
  title: string;
  scoreLabel: string;
  colors: ReadonlyMap<string, string>;
  pointSizes: number[];
  height: number;
  blockLabels: CoverageBlockAnnotation[];
  pointText: (point: EmbeddingPoint, position: number) => string;
  candidateText: (point: CoverageCandidatePoint) => string;
  candidateSize: (point: CoverageCandidatePoint) => number;
};

function plotText(value: string) {
  return value.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function normalizeScores(scores: readonly number[]) {
  let min = Infinity;
  let max = -Infinity;
  for (const score of scores) {
    min = Math.min(min, score);
    max = Math.max(max, score);
  }
  return (score: number) => max - min > 1e-12 ? (score - min) / (max - min) : 0;
}

function coverageBlockLabels(
  points: readonly EmbeddingPoint[], objectView: CoverageObjectView | null,
): CoverageBlockAnnotation[] {
  if (!objectView?.blocks.length) return [];
  const blockByRecord = new Map(objectView.points.map((point) => [point.index, point.block_id]));
  const centers = new Map<number, { x: number; y: number; z: number; count: number }>();
  for (const point of points) {
    const blockId = blockByRecord.get(point.index);
    if (blockId == null) continue;
    const center = centers.get(blockId) ?? { x: 0, y: 0, z: 0, count: 0 };
    center.x += point.x;
    center.y += point.y;
    center.z += point.z;
    center.count += 1;
    centers.set(blockId, center);
  }
  return [...centers].map(([blockId, { x, y, z, count }]) => ({
    blockId, x: x / count, y: y / count, z: z / count,
  }));
}

export function coveragePlotPresentation({
  points, scores, candidates, colors, colorMode, dimension, objectMode, objectView,
}: {
  points: readonly EmbeddingPoint[];
  scores: readonly number[];
  candidates: readonly CoverageCandidatePoint[];
  colors: ReadonlyMap<string, string>;
  colorMode: "class" | "sparsity";
  dimension: 2 | 3;
  objectMode: boolean;
  objectView: CoverageObjectView | null;
}): CoveragePlotPresentation {
  const scoreLabel = objectMode ? "稀疏" : "稀疏度";
  const normalize = normalizeScores(scores);
  const normalizeCandidate = normalizeScores(candidates.map((point) => point.score ?? 0));
  const classBase = dimension === 2 ? 6 : 4;
  const classRange = dimension === 2 ? 8 : 4;
  const numericSize = dimension === 3 ? 4 : objectMode ? 6 : 7;
  const candidateBase = dimension === 2 ? 5 : 3;
  const candidateSpan = dimension === 2 ? 5 : 3;

  return {
    title: colorMode === "class"
      ? "嵌入特徵空間 · 顏色＝類別、點大小＝稀疏度（大＝盲區）"
      : "嵌入特徵空間 · 顏色＝高維稀疏度（亮＝稀疏盲區）",
    scoreLabel,
    colors,
    pointSizes: points.map((_, position) => colorMode === "class"
      ? classBase + classRange * normalize(scores[position] ?? 0) : numericSize),
    height: dimension === 2 && objectMode ? 480 : 560,
    blockLabels: coverageBlockLabels(points, objectView),
    pointText(point, position) {
      const object = point.obj_index == null ? "" : ` · 物件 ${point.obj_index + 1}`;
      const score = scores[position];
      const sparsity = Number.isFinite(score) ? `<br>${scoreLabel} ${score.toFixed(objectMode ? 2 : 3)}` : "";
      return `${plotText(point.filename)}${object}<br>${plotText(point.label)}（${plotText(point.split)}）${sparsity}`;
    },
    candidateText(point) {
      const object = point.obj_index == null ? "" : ` · 物件 ${point.obj_index + 1}`;
      const score = point.score == null ? "" : `<br>${point.role === "pool" ? "補洞分數" : "到主資料距離"} ${point.score.toFixed(3)}`;
      const nearClass = point.provisional_label ? `<br>最近主資料類別：${plotText(point.provisional_label)}` : "";
      return `${plotText(point.filename)}${object}<br>${coverageCandidateLabel(point.role)}${score}${nearClass}`;
    },
    candidateSize: (point) => objectMode ? (dimension === 2 ? 8 : 4)
      : candidateBase + candidateSpan * normalizeCandidate(point.score ?? 0),
  };
}

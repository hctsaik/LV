export type ProjectionRange = { min: number; max: number };
export type ProjectionViewport = { x: ProjectionRange; y: ProjectionRange };
export type PlotBounds = { left: number; right: number; top: number; bottom: number };
export type PlotPosition = { x: number; y: number };

export function clampPlotPosition(point: PlotPosition, { left, right, top, bottom }: PlotBounds): PlotPosition {
  return { x: Math.max(left, Math.min(right, point.x)), y: Math.max(top, Math.min(bottom, point.y)) };
}

export function panProjectionViewport(viewport: ProjectionViewport, { left, right, top, bottom }: PlotBounds,
  from: PlotPosition, to: PlotPosition): ProjectionViewport {
  const shift = ({ min, max }: ProjectionRange, fraction: number) => {
    const offset = (max - min) * fraction;
    return { min: min + offset, max: max + offset };
  };
  return {
    x: shift(viewport.x, (from.x - to.x) / (right - left)),
    y: shift(viewport.y, (to.y - from.y) / (bottom - top)),
  };
}

export function zoomProjectionViewport(viewport: ProjectionViewport, factor: number): ProjectionViewport {
  const scale = ({ min, max }: ProjectionRange) => {
    const inset = (max - min) * (1 - factor) / 2;
    return { min: min + inset, max: max - inset };
  };
  return { x: scale(viewport.x), y: scale(viewport.y) };
}

export function boxProjectionViewport(viewport: ProjectionViewport, bounds: PlotBounds,
  from: PlotPosition, to: PlotPosition): ProjectionViewport | null {
  const { left, right, top, bottom } = bounds;
  const start = clampPlotPosition(from, bounds), end = clampPlotPosition(to, bounds);
  if (Math.abs(end.x - start.x) < 4 || Math.abs(end.y - start.y) < 4) return null;
  const xValue = (x: number) => viewport.x.min + (x - left) / (right - left) * (viewport.x.max - viewport.x.min);
  const yValue = (y: number) => viewport.y.min + (bottom - y) / (bottom - top) * (viewport.y.max - viewport.y.min);
  return {
    x: { min: xValue(Math.min(start.x, end.x)), max: xValue(Math.max(start.x, end.x)) },
    y: { min: yValue(Math.max(start.y, end.y)), max: yValue(Math.min(start.y, end.y)) },
  };
}

export function isUsableProjectionViewport(viewport: ProjectionViewport, fitted: ProjectionViewport): boolean {
  return (["x", "y"] as const).every((axis) => {
    const span = viewport[axis].max - viewport[axis].min;
    return Number.isFinite(span) && span >= (fitted[axis].max - fitted[axis].min) * 1e-6;
  });
}

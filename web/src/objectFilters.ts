import type { KeyboardEvent } from "react";

export interface ObjectFilters {
  minShortPx: number;
  confidenceMin: number;
  confidenceMax: number;
  setMinShortPx: (value: number) => void;
  setConfidenceMin: (value: number) => void;
  setConfidenceMax: (value: number) => void;
}

export function objectConfidenceLabel(value: number): string {
  const rounded = value.toFixed(2);
  return Math.abs(Number(rounded) - value) < 1e-9 ? rounded : String(value);
}

export function stepObjectConfidence(event: KeyboardEvent<HTMLInputElement>, apply: (value: number) => void) {
  const step = event.key === "ArrowLeft" || event.key === "ArrowDown" ? -0.05
    : event.key === "ArrowRight" || event.key === "ArrowUp" ? 0.05 : 0;
  if (!step || event.altKey || event.ctrlKey || event.metaKey) return;
  event.preventDefault();
  const { valueAsNumber, min, max } = event.currentTarget;
  const next = Math.max(Number(min), Math.min(Number(max), Number((valueAsNumber + step).toFixed(12))));
  if (next !== valueAsNumber) apply(next);
}

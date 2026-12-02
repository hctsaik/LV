import { useId, useRef, useState, type KeyboardEvent } from "react";
import type { CoverageCandidatePoint, EmbeddingPoint } from "./api";
import { useUiLanguage } from "./UiLanguage";
import "./chartControls.css";

type ChartPointControlsProps = {
  points: EmbeddingPoint[];
  selectedIndices: number[];
  onToggleSelection: (index: number) => void;
  testIdPrefix: string;
  candidatePoints: CoverageCandidatePoint[];
  selectedCandidateIndices: number[];
  onToggleCandidateSelection?: (index: number) => void;
};

type ChartPointEntry = {
  key: string;
  filename: string;
  metadata: string;
  selected: boolean;
  testId: string;
  toggle: () => void;
};

export default function ChartPointControls({
  points, selectedIndices, onToggleSelection, testIdPrefix, candidatePoints, selectedCandidateIndices, onToggleCandidateSelection,
}: ChartPointControlsProps) {
  const { t } = useUiLanguage();
  const selected = new Set(selectedIndices);
  const selectedCandidates = new Set(selectedCandidateIndices);

  function pointMetadata(point: EmbeddingPoint, source: string) {
    const object = point.obj_index == null ? "" : t(` · Object ${point.obj_index + 1}`, ` · 物件 ${point.obj_index + 1}`);
    return t(
      `${source} · ${point.label || "Unlabeled"} · ${point.split || "Unspecified split"}${object}`,
      `${source} · 類別 ${point.label || "未標註"} · 資料分割 ${point.split || "未指定"}${object}`,
    );
  }

  const entries = [
    ...points.map((point) => ({
      key: `main-${point.index}`, filename: point.filename, metadata: pointMetadata(point, t("Dataset", "資料集")),
      selected: selected.has(point.index), testId: `${testIdPrefix}-point`, toggle: () => onToggleSelection(point.index),
    })),
    ...candidatePoints.map((point) => ({
      key: `candidate-${point.index}`, filename: point.filename,
      metadata: pointMetadata(point, point.role === "pool" ? t("Candidate", "候選") : t("External reference", "外部參照")),
      selected: selectedCandidates.has(point.index), testId: `${testIdPrefix}-candidate-point`,
      toggle: () => onToggleCandidateSelection?.(point.index),
    })),
  ];
  return <ChartPointList entries={entries} />;
}

export function ChartPointList({ entries }: { entries: ChartPointEntry[] }) {
  const { t } = useUiLanguage();
  const helpId = useId();
  const [activeKey, setActiveKey] = useState("");
  const buttons = useRef(new Map<string, HTMLButtonElement>());
  const activePosition = Math.max(0, entries.findIndex((entry) => entry.key === activeKey));

  function moveFocus(event: KeyboardEvent<HTMLButtonElement>, position: number) {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    let next: number;
    switch (event.key) {
      case "ArrowRight":
      case "ArrowDown": next = (position + 1) % entries.length; break;
      case "ArrowLeft":
      case "ArrowUp": next = (position + entries.length - 1) % entries.length; break;
      case "Home": next = 0; break;
      case "End": next = entries.length - 1; break;
      default: return;
    }
    event.preventDefault();
    buttons.current.get(entries[next].key)?.focus({ preventScroll: true });
  }

  if (!entries.length) return null;
  return (
    <div className="chart-point-controls" role="group" aria-label={t("Keyboard point selection", "以鍵盤選取資料點")} aria-describedby={helpId}>
      <p id={helpId}>{t("Use arrow keys to browse points. Press Enter or Space to select.", "以方向鍵瀏覽資料點，按 Enter 或空白鍵選取。")}</p>
      {entries.map(({ key, filename, selected, metadata, testId, toggle }, position) => {
        const active = activePosition === position;
        return (
          <button type="button" className="chart-point-target" key={key}
            ref={(button) => { if (button) buttons.current.set(key, button); else buttons.current.delete(key); }}
            data-testid={testId} tabIndex={active ? 0 : -1} aria-pressed={selected}
            aria-label={t(`Select ${filename}, ${metadata}, point ${position + 1} of ${entries.length}`, `選取 ${filename}，${metadata}，第 ${position + 1}／${entries.length} 點`)}
            onFocus={() => setActiveKey(key)} onKeyDown={(event) => moveFocus(event, position)}
            onClick={toggle}>
            {active && <>
              <span className="chart-point-name"><strong title={filename}>{filename}</strong><small>{metadata}</small></span>
              <span className="chart-point-state" aria-hidden="true">{selected ? t("Selected · ", "已選取 · ") : ""}{position + 1}/{entries.length}</span>
            </>}
          </button>
        );
      })}
    </div>
  );
}

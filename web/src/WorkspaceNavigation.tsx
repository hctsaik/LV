import { useEffect, useRef, useState } from "react";

export type Workspace = "visualize" | "compare" | "coverage" | "fewshot" | "anomaly" | "groupdiff" | "evaluation" | "curation" | "false_positive" | "class_similarity" | "label_quality" | "diagnostics";
export type WorkerStatus = "connecting" | "connected" | "offline" | "incompatible";

type Tool = { id: Workspace; label: string; description: string; testId?: string };

const primaryTools: Tool[] = [
  { id: "visualize", label: "Visualize", description: "Map an image collection and inspect each source." },
  { id: "compare", label: "Compare", description: "Measure overall drift between two datasets." },
  { id: "coverage", label: "Coverage", description: "Find sparse regions and missing examples." },
];

const toolGroups: { label: string; tools: Tool[] }[] = [
  { label: "Find and inspect", tools: [
    { id: "fewshot", label: "Search by example", description: "Find similar images or labeled objects.", testId: "open-fewshot-samples" },
    { id: "anomaly", label: "Anomaly detection", description: "Score defects against a bank of normal samples.", testId: "open-anomaly-bank" },
    { id: "groupdiff", label: "Image differences", description: "Locate changes within aligned images.", testId: "open-groupdiff" },
  ] },
  { label: "Evaluate and investigate", tools: [
    { id: "evaluation", label: "Evaluate predictions", description: "Review precision, recall and missed detections.", testId: "open-evaluation" },
    { id: "false_positive", label: "False positive cases", description: "Investigate cases and collect supporting evidence.", testId: "open-fp-cases" },
  ] },
];

const reviewTools: Tool[] = [
  { id: "class_similarity", label: "Class similarity", description: "Inspect same-class and rival neighbors in the current run.", testId: "open-class-similarity" },
  { id: "label_quality", label: "Label quality", description: "Review class confusion and suspected label errors.", testId: "open-label-quality" },
  { id: "diagnostics", label: "Diagnostics", description: "Inspect evidence for the selected image.", testId: "open-diagnostics" },
];

const statusText: Record<WorkerStatus, string> = {
  connecting: "Connecting to local worker",
  connected: "Local worker connected",
  offline: "Local worker offline",
  incompatible: "Worker version mismatch",
};

export function isRunReview(tool: Workspace) {
  return reviewTools.some(({ id }) => id === tool);
}

export function RunReviewNavigation({ active, canReview, hasDiagnostics, onNavigate }: {
  active: Workspace;
  canReview: boolean;
  hasDiagnostics: boolean;
  onNavigate: (tool: Workspace) => void;
}) {
  const tools = reviewTools.filter(({ id }) => id === "diagnostics" ? hasDiagnostics : canReview);
  if (!tools.length) return null;

  return (
    <nav className="run-review-nav" aria-label="Current analysis tools">
      <strong>Review this run</strong>
      {tools.map(({ id, label, description, testId }) => (
        <button key={id} type="button" title={description} data-testid={testId}
          aria-current={active === id ? "page" : undefined} onClick={() => onNavigate(id)}>{label}</button>
      ))}
    </nav>
  );
}

export default function WorkspaceNavigation({ active, curationCount, workerStatus, onNavigate, onRetry }: {
  active: Workspace;
  curationCount: number | null;
  workerStatus: WorkerStatus;
  onNavigate: (tool: Workspace) => void;
  onRetry: () => void;
}) {
  const [open, setOpen] = useState(false);
  const more = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const activePrimary = isRunReview(active) ? "visualize" : active;
  const currentExtra = toolGroups.flatMap(({ tools }) => tools).find(({ id }) => id === active);

  useEffect(() => {
    if (!open) return;
    function onPointerDown(event: PointerEvent) {
      if (!more.current?.contains(event.target as Node)) setOpen(false);
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      setOpen(false);
      trigger.current?.focus();
    }
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  return (
    <header className="workspace-topbar">
      <div className="brand-lockup">
        <span className="brand-mark" aria-hidden="true"><span className="brand-projection" /></span>
        <span className="brand-name">VisualLatent</span>
      </div>
      <nav className="workspace-navigation" aria-label="LV tools">
        {primaryTools.map(({ id, label, description }) => (
          <button key={id} type="button" title={description} aria-current={activePrimary === id ? "page" : undefined}
            onClick={() => onNavigate(id)}>{label}</button>
        ))}
        <div className="workspace-more" ref={more}>
          <button type="button" ref={trigger} aria-expanded={open} aria-controls="lv-more-tools" aria-label={currentExtra ? `More tools: ${currentExtra.label}` : "More tools"}
            className={currentExtra ? "workspace-more-active" : undefined} onClick={() => setOpen(!open)}>
            <span>{currentExtra?.label ?? "More tools"}</span><span className="workspace-chevron" aria-hidden="true" />
          </button>
          <div className="workspace-tool-panel" id="lv-more-tools" hidden={!open}>
            {toolGroups.map(({ label, tools }) => (
              <section className="workspace-tool-group" key={label} aria-label={label}>
                <h2>{label}</h2>
                {tools.map(({ id, label: name, description, testId }) => (
                  <button key={id} type="button" data-testid={testId} aria-current={active === id ? "page" : undefined}
                    onClick={() => {
                      setOpen(false);
                      trigger.current?.focus();
                      onNavigate(id);
                    }}>
                    <strong>{name}</strong><span>{description}</span>
                  </button>
                ))}
              </section>
            ))}
          </div>
        </div>
        <button type="button" className="workspace-queue" data-testid="open-curation"
          aria-current={active === "curation" ? "page" : undefined} title="Review and export your collected samples."
          onClick={() => onNavigate("curation")}>Curation{curationCount === null ? "" : ` (${curationCount})`}</button>
      </nav>
      <div className={`workspace-worker workspace-worker-${workerStatus}`}>
        <span className="workspace-worker-dot" aria-hidden="true" />
        <span aria-live="polite">{statusText[workerStatus]}</span>
        {(workerStatus === "offline" || workerStatus === "incompatible") && (
          <button type="button" onClick={onRetry}>Retry</button>
        )}
      </div>
    </header>
  );
}

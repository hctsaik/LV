import { useRef, useState } from "react";
import type { Workspace } from "./WorkspaceNavigation";

const groups = [
  { label: "Normal", color: "#2ecc71", center: [65, 37] },
  { label: "Scratch", color: "#e74c3c", center: [29, 64] },
  { label: "Stain", color: "#f39c12", center: [69, 73] },
];
const offsets = [[-6, 3], [-4, -3], [0, 1], [4, 7], [6, -1], [1, -5], [7, 4], [-7, -4], [-2, 7], [3, -8], [-10, 0], [10, -6]];
const points = groups.flatMap((group, groupIndex) => offsets.map(([dx, dy], index) => ({
  ...group,
  index: groupIndex * offsets.length + index + 1,
  x: group.center[0] + dx,
  y: group.center[1] + dy,
  split: index % 4 === 0 ? "test" : "train",
})));
type Point = (typeof points)[number];

function SamplePlot({ selected, activeGroup, onSelect }: {
  selected?: Point;
  activeGroup?: string;
  onSelect?: (point: Point) => void;
}) {
  const visible = activeGroup ? points.filter(({ label }) => label === activeGroup) : points;
  const plot = useRef<SVGSVGElement>(null);
  const [focusIndex, setFocusIndex] = useState<number>();
  const tabbable = visible.some(({ index }) => index === focusIndex) ? focusIndex : visible[0]?.index;
  const plotX = (x: number) => 53 + x * 4.3;
  const plotY = (y: number) => 256 - y * 2.45;
  return (
    <svg className="visualize-sample-plot" ref={plot} viewBox="0 0 520 300" role={onSelect ? "group" : "img"}
      aria-label="Sample embedding distribution, Component 1 and Component 2">
      <rect className="sample-grid-bg" x="53" y="11" width="430" height="245" rx="3" />
      {[0, 25, 50, 75, 100].map((tick) => (
        <g className="sample-grid" key={tick} aria-hidden="true">
          <path d={`M ${plotX(tick)} 11 V 256 M 53 ${plotY(tick)} H 483`} />
          <text x={plotX(tick)} y="273" textAnchor="middle">{tick}</text>
          <text x="40" y={plotY(tick) + 4} textAnchor="end">{tick}</text>
        </g>
      ))}
      <text className="sample-axis-title" x="268" y="294" textAnchor="middle">Component 1</text>
      <text className="sample-axis-title" x="14" y="133" textAnchor="middle" transform="rotate(-90 14 133)">Component 2</text>
      {visible.map((point, position) => (
        <g className={onSelect ? "sample-point" : undefined} key={point.index}
          transform={`translate(${plotX(point.x)} ${plotY(point.y)})`}
          role={onSelect ? "button" : undefined} tabIndex={onSelect ? (tabbable === point.index ? 0 : -1) : undefined}
          data-sample-point={onSelect ? point.index : undefined}
          aria-label={onSelect ? `${point.label} sample ${point.index}, ${point.split}` : undefined}
          aria-pressed={onSelect ? point === selected : undefined}
          onFocus={onSelect ? () => setFocusIndex(point.index) : undefined}
          onClick={onSelect ? () => onSelect(point) : undefined}
          onKeyDown={onSelect ? (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              onSelect(point);
              return;
            }
            const next = event.key === "Home" ? 0 : event.key === "End" ? visible.length - 1
              : event.key === "ArrowLeft" || event.key === "ArrowUp" ? Math.max(0, position - 1)
              : event.key === "ArrowRight" || event.key === "ArrowDown" ? Math.min(visible.length - 1, position + 1)
              : undefined;
            if (next !== undefined) {
              event.preventDefault();
              plot.current?.querySelector<SVGElement>(`[data-sample-point="${visible[next].index}"]`)?.focus();
            }
          } : undefined}>
          {onSelect && <><circle className="sample-point-target" r="11" /><circle className="sample-point-focus" r="8" /></>}
          {point.split === "test"
            ? <rect x="-4" y="-4" width="8" height="8" rx="1" fill={point.color} />
            : <circle r="4.5" fill={point.color} />}
          {onSelect && <title>{`${point.label} · ${point.split} · #${point.index}`}</title>}
        </g>
      ))}
    </svg>
  );
}

const nextTools: { tool: Workspace; name: string; note: string }[] = [
  { tool: "compare", name: "Measure dataset drift", note: "See how far two collections differ overall." },
  { tool: "coverage", name: "Check coverage", note: "Find sparse regions and underrepresented examples." },
  { tool: "groupdiff", name: "Locate image differences", note: "See where aligned good and bad images differ." },
];

export default function VisualizeStart({ busy, cancelled, failed, folderAdded, canOpenFolder, onOpenFolder, onNavigate }: {
  busy: boolean;
  cancelled: boolean;
  failed: boolean;
  folderAdded: boolean;
  canOpenFolder: boolean;
  onOpenFolder: () => void;
  onNavigate: (tool: Workspace) => void;
}) {
  const [example, setExample] = useState(false);
  const [activeGroup, setActiveGroup] = useState("");
  const [selected, setSelected] = useState<Point>();
  const sampleButton = useRef<HTMLButtonElement>(null);
  const sampleHeading = useRef<HTMLHeadingElement>(null);

  if (busy || cancelled || failed) return (
    <section className="visualize-pending">
      <h2>{busy ? "Preparing your embedding map" : cancelled ? "Analysis was cancelled" : "Analysis could not finish"}</h2>
      <p>{busy ? "The scatter plot will appear here when the worker finishes."
        : cancelled ? "Your setup is still available. Run it again when you’re ready."
          : "Check the message next to Run analysis, adjust your setup and try again."}</p>
    </section>
  );

  if (example) return (
    <section className="visualize-example" aria-labelledby="sample-title" data-testid="visualize-example">
      <header className="visualize-example-header">
        <div><h2 id="sample-title" tabIndex={-1} ref={sampleHeading}>Sample embeddings</h2>
          <p>36 synthetic points. Select a class or a point to explore. Your analysis setup is saved in the sidebar.</p></div>
        <button type="button" className="workspace-secondary" onClick={() => {
          setExample(false);
          requestAnimationFrame(() => sampleButton.current?.focus());
        }}>Close sample</button>
      </header>
      <div className="visualize-example-grid">
        <div>
          <div className="example-filters" role="group" aria-label="Filter sample by class">
            <button type="button" aria-pressed={!activeGroup} onClick={() => setActiveGroup("")}>All classes</button>
            {groups.map(({ label, color }) => <button key={label} type="button" aria-pressed={activeGroup === label}
              onClick={() => { setActiveGroup(label); if (selected?.label !== label) setSelected(undefined); }}>
              <span className="example-class-dot" style={{ background: color }} aria-hidden="true" />{label}
            </button>)}
          </div>
          <SamplePlot selected={selected} activeGroup={activeGroup} onSelect={setSelected} />
          <p className="sample-split-key"><span aria-hidden="true">●</span> Train <span aria-hidden="true">■</span> Test</p>
        </div>
        <section className="visualize-example-details" aria-label="Sample point details" aria-live="polite">
          <strong>{selected ? `Sample ${selected.index}` : "Select a point"}</strong>
          {selected ? <dl>
            <div><dt>Class</dt><dd>{selected.label}</dd></div>
            <div><dt>Split</dt><dd>{selected.split}</dd></div>
            <div><dt>Component 1</dt><dd>{selected.x}</dd></div>
            <div><dt>Component 2</dt><dd>{selected.y}</dd></div>
          </dl> : <p>See the class, split, and coordinates for the point you select.</p>}
        </section>
      </div>
    </section>
  );

  return (
    <div className="visualize-start">
      <section className="visualize-start-feature" aria-labelledby="visualize-start-title">
        <div className="visualize-start-copy">
          <h2 id="visualize-start-title">Explore how your images group together</h2>
          <p>Map images from a local folder, then select a point to see its source image and label.</p>
          <div className="visualize-start-actions">
            {canOpenFolder && <button type="button" className="workspace-primary" onClick={onOpenFolder}>
              {folderAdded ? "Review setup" : "Add image folder"}
            </button>}
            <button type="button" className="workspace-light" ref={sampleButton} onClick={() => {
              setExample(true);
              requestAnimationFrame(() => sampleHeading.current?.focus());
            }}>Explore sample</button>
          </div>
        </div>
        <div className="visualize-start-preview" aria-hidden="true">
          <div className="visualize-start-preview-header"><span>Sample embeddings</span><span>36 points</span></div>
          <SamplePlot />
          <div className="visualize-start-preview-legend">{groups.map(({ label, color }) => (
            <span key={label}><i className="example-class-dot" style={{ background: color }} />{label}</span>
          ))}</div>
        </div>
      </section>
      <section className="visualize-next" aria-labelledby="visualize-next-title">
        <h2 id="visualize-next-title">Other analysis tasks</h2>
        <div className="visualize-next-grid">{nextTools.map(({ tool, name, note }) => (
          <button key={tool} type="button" onClick={() => onNavigate(tool)}>
            <strong>{name}</strong><span>{note}</span><span className="visualize-next-arrow" aria-hidden="true">↗</span>
          </button>
        ))}</div>
      </section>
    </div>
  );
}

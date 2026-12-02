import { useRef, useState } from "react";
import type { Workspace } from "./WorkspaceNavigation";
import { useUiLanguage } from "./UiLanguage";

const groups = [
  { label: "Normal", zhLabel: "正常", color: "#2ecc71", center: [65, 37] },
  { label: "Scratch", zhLabel: "刮痕", color: "#e74c3c", center: [29, 64] },
  { label: "Stain", zhLabel: "污漬", color: "#f39c12", center: [69, 73] },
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
  const { t } = useUiLanguage();
  const visible = activeGroup ? points.filter(({ label }) => label === activeGroup) : points;
  const plot = useRef<SVGSVGElement>(null);
  const [focusIndex, setFocusIndex] = useState<number>();
  const tabbable = visible.some(({ index }) => index === focusIndex) ? focusIndex : visible[0]?.index;
  const plotX = (x: number) => 53 + x * 4.3;
  const plotY = (y: number) => 256 - y * 2.45;
  return (
    <svg className="visualize-sample-plot" ref={plot} viewBox="0 0 520 300" role={onSelect ? "group" : "img"}
      aria-label={t("Sample embedding distribution, Component 1 and Component 2", "範例特徵分布，第 1 與第 2 成分")}>
      <rect className="sample-grid-bg" x="53" y="11" width="430" height="245" rx="3" />
      {[0, 25, 50, 75, 100].map((tick) => (
        <g className="sample-grid" key={tick} aria-hidden="true">
          <path d={`M ${plotX(tick)} 11 V 256 M 53 ${plotY(tick)} H 483`} />
          <text x={plotX(tick)} y="273" textAnchor="middle">{tick}</text>
          <text x="40" y={plotY(tick) + 4} textAnchor="end">{tick}</text>
        </g>
      ))}
      <text className="sample-axis-title" x="268" y="294" textAnchor="middle">{t("Component 1", "成分 1")}</text>
      <text className="sample-axis-title" x="14" y="133" textAnchor="middle" transform="rotate(-90 14 133)">{t("Component 2", "成分 2")}</text>
      {visible.map((point, position) => (
        <g className={onSelect ? "sample-point" : undefined} key={point.index}
          transform={`translate(${plotX(point.x)} ${plotY(point.y)})`}
          role={onSelect ? "button" : undefined} tabIndex={onSelect ? (tabbable === point.index ? 0 : -1) : undefined}
          data-sample-point={onSelect ? point.index : undefined}
          aria-label={onSelect ? t(`${point.label} sample ${point.index}, ${point.split}`, `${point.zhLabel}範例 ${point.index}，${point.split === "train" ? "訓練集" : "測試集"}`) : undefined}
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
          {onSelect && <title>{`${t(point.label, point.zhLabel)} · ${point.split} · #${point.index}`}</title>}
        </g>
      ))}
    </svg>
  );
}

const nextTools: { tool: Workspace; name: [string, string]; note: [string, string] }[] = [
  { tool: "compare", name: ["Measure dataset drift", "資料分布比較"], note: ["See how far two collections differ overall.", "比較兩組資料的整體分布及逐類別漂移。"] },
  { tool: "coverage", name: ["Check coverage", "完整度熱力圖"], note: ["Find sparse regions and underrepresented examples.", "查看稀疏盲區、屬性缺格及補洞候選。"] },
  { tool: "groupdiff", name: ["Locate image differences", "差異探索"], note: ["See where aligned good and bad images differ.", "定位對齊的 Good／Bad 影像差在哪裡。"] },
];

export default function VisualizeStart({ busy, cancelled, failed, folderAdded, canOpenFolder, onOpenFolder, onNavigate, onRunDemo }: {
  busy: boolean;
  cancelled: boolean;
  failed: boolean;
  folderAdded: boolean;
  canOpenFolder: boolean;
  onOpenFolder: () => void;
  onNavigate: (tool: Workspace) => void;
  onRunDemo?: () => void;
}) {
  const { t } = useUiLanguage();
  const [example, setExample] = useState(false);
  const [activeGroup, setActiveGroup] = useState("");
  const [selected, setSelected] = useState<Point>();
  const sampleButton = useRef<HTMLButtonElement>(null);
  const sampleHeading = useRef<HTMLHeadingElement>(null);

  if (busy || cancelled || failed) return (
    <section className="visualize-pending">
      <h2>{busy ? t("Preparing your embedding map", "正在準備特徵投影圖") : cancelled ? t("Analysis was cancelled", "分析已取消") : t("Analysis could not finish", "分析未完成")}</h2>
      <p>{busy ? t("The scatter plot will appear here when the worker finishes.", "本機運算完成後，散點圖會顯示在這裡。")
        : cancelled ? t("Your setup is still available. Run it again when you’re ready.", "已保留設定，可再次分析。")
          : t("Check the message next to Run analysis, adjust your setup and try again.", "請查看「開始分析」旁的訊息，調整設定後再試。")}</p>
      {!busy && onRunDemo && <button type="button" className="workspace-secondary" onClick={onRunDemo}>{t("Run sample analysis", "執行範例分析")}</button>}
    </section>
  );

  if (example) return (
    <section className="visualize-example" aria-labelledby="sample-title" data-testid="visualize-example">
      <header className="visualize-example-header">
        <div><h2 id="sample-title" tabIndex={-1} ref={sampleHeading}>{t("Sample embeddings", "範例特徵分布")}</h2>
          <p>{t("36 synthetic points. Select a class or a point to explore. Your analysis setup is saved in the sidebar.", "這是 36 個合成資料點。可選擇類別或點選資料；側欄仍保留分析設定。")}</p></div>
        <button type="button" className="workspace-secondary" onClick={() => {
          setExample(false);
          requestAnimationFrame(() => sampleButton.current?.focus());
        }}>{t("Close sample", "關閉範例")}</button>
      </header>
      <div className="visualize-example-grid">
        <div>
          <div className="example-filters" role="group" aria-label={t("Filter sample by class", "依類別篩選範例")}>
            <button type="button" aria-pressed={!activeGroup} onClick={() => setActiveGroup("")}>{t("All classes", "所有類別")}</button>
            {groups.map(({ label, zhLabel, color }) => <button key={label} type="button" aria-pressed={activeGroup === label}
              onClick={() => { setActiveGroup(label); if (selected?.label !== label) setSelected(undefined); }}>
              <span className="example-class-dot" style={{ background: color }} aria-hidden="true" />{t(label, zhLabel)}
            </button>)}
          </div>
          <SamplePlot selected={selected} activeGroup={activeGroup} onSelect={setSelected} />
          <p className="sample-split-key"><span aria-hidden="true">●</span> {t("Train", "訓練集")} <span aria-hidden="true">■</span> {t("Test", "測試集")}</p>
        </div>
        <section className="visualize-example-details" aria-label={t("Sample point details", "範例點詳情")} aria-live="polite">
          <strong>{selected ? t(`Sample ${selected.index}`, `範例 ${selected.index}`) : t("Select a point", "選擇一個資料點")}</strong>
          {selected ? <dl>
            <div><dt>{t("Class", "類別")}</dt><dd>{t(selected.label, selected.zhLabel)}</dd></div>
            <div><dt>{t("Split", "資料集分割")}</dt><dd>{selected.split}</dd></div>
            <div><dt>{t("Component 1", "成分 1")}</dt><dd>{selected.x}</dd></div>
            <div><dt>{t("Component 2", "成分 2")}</dt><dd>{selected.y}</dd></div>
          </dl> : <p>{t("See the class, split, and coordinates for the point you select.", "點選後可查看類別、資料集分割與座標。")}</p>}
        </section>
      </div>
    </section>
  );

  return (
    <div className="visualize-start">
      <section className="visualize-start-feature" aria-labelledby="visualize-start-title">
        <div className="visualize-start-copy">
          <h2 id="visualize-start-title">{t("Explore how your images group together", "探索影像在特徵空間的分布")}</h2>
          <p>{t("Map images from a local folder, then select a point to see its source image and label.", "加入本機資料夾，將特徵投影成散點。點選資料點即可查看來源影像與標籤。")}</p>
          <div className="visualize-start-actions">
            {canOpenFolder && <button type="button" className="workspace-primary" onClick={onOpenFolder}>
              {folderAdded ? t("Review setup", "檢查分析設定") : t("Add image folder", "加入影像資料夾")}
            </button>}
            <button type="button" className="workspace-light" ref={sampleButton} onClick={() => {
              setExample(true);
              requestAnimationFrame(() => sampleHeading.current?.focus());
            }}>{t("Explore sample", "瀏覽互動範例")}</button>
            {onRunDemo && <button type="button" className="workspace-light" onClick={onRunDemo}>{t("Run sample analysis", "執行範例分析")}</button>}
          </div>
        </div>
        <div className="visualize-start-preview" aria-hidden="true">
          <div className="visualize-start-preview-header"><span>{t("Sample embeddings", "範例特徵分布")}</span><span>{t("36 points", "36 個資料點")}</span></div>
          <SamplePlot />
          <div className="visualize-start-preview-legend">{groups.map(({ label, zhLabel, color }) => (
            <span key={label}><i className="example-class-dot" style={{ background: color }} />{t(label, zhLabel)}</span>
          ))}</div>
        </div>
      </section>
      <section className="visualize-next" aria-labelledby="visualize-next-title">
        <h2 id="visualize-next-title">{t("Other analysis tasks", "其他分析工具")}</h2>
        <div className="visualize-next-grid">{nextTools.map(({ tool, name, note }) => (
          <button key={tool} type="button" onClick={() => onNavigate(tool)}>
            <strong>{t(...name)}</strong><span>{t(...note)}</span><span className="visualize-next-arrow" aria-hidden="true">↗</span>
          </button>
        ))}</div>
      </section>
    </div>
  );
}

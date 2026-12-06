import { useEffect, useRef, useState } from "react";
import { useUiLanguage } from "./UiLanguage";

export type Workspace = "visualize" | "compare" | "coverage" | "fewshot" | "anomaly" | "groupdiff" | "evaluation" | "curation" | "false_positive" | "class_similarity" | "label_quality" | "diagnostics";
export type WorkerStatus = "connecting" | "connected" | "offline" | "incompatible";

type Tool = { id: Workspace; label: string; zhLabel: string; description: string; zhDescription: string; testId?: string };

const primaryTools: Tool[] = [
  { id: "visualize", label: "Visualize", zhLabel: "資料探索", description: "Map an image collection and inspect each source.", zhDescription: "投影特徵並檢視來源影像。" },
  { id: "compare", label: "Compare", zhLabel: "資料分布比較", description: "Measure overall drift between two datasets.", zhDescription: "比較 A／B 兩組資料的整體與逐類別分布。" },
  { id: "coverage", label: "Coverage", zhLabel: "完整度熱力圖", description: "Find sparse regions and missing examples.", zhDescription: "查看屬性缺格、稀疏盲區與補洞候選。" },
];

const toolGroups: { label: string; zhLabel: string; tools: Tool[] }[] = [
  { label: "Find and inspect", zhLabel: "搜尋與分析", tools: [
    { id: "fewshot", label: "Search by example", zhLabel: "以樣搜樣", description: "Find similar images or labeled objects.", zhDescription: "用樣本集搜尋相似影像或物件。", testId: "open-fewshot-samples" },
    { id: "anomaly", label: "Anomaly detection", zhLabel: "瑕疵偵測", description: "Score defects against a bank of normal samples.", zhDescription: "建立正常樣本庫並依異常分數覆核。", testId: "open-anomaly-bank" },
    { id: "groupdiff", label: "Image differences", zhLabel: "差異探索", description: "Locate changes within aligned images.", zhDescription: "對照對齊的 Good／Bad 影像，定位差異區域。", testId: "open-groupdiff" },
  ] },
  { label: "Evaluate and investigate", zhLabel: "預測評估與案件調查", tools: [
    { id: "evaluation", label: "Evaluate predictions", zhLabel: "預測評估", description: "Review precision, recall and missed detections.", zhDescription: "檢查精確率、召回率與漏抓案例。", testId: "open-evaluation" },
    { id: "false_positive", label: "False positive cases", zhLabel: "誤逮案件", description: "Investigate cases and collect supporting evidence.", zhDescription: "調查誤判案件與整理證據。", testId: "open-fp-cases" },
  ] },
];

const reviewTools: Tool[] = [
  { id: "class_similarity", label: "Class similarity", zhLabel: "類別相似度", description: "Inspect same-class and rival neighbors in the current run.", zhDescription: "比較同類與最接近異類的鄰居。", testId: "open-class-similarity" },
  { id: "label_quality", label: "Label quality", zhLabel: "疑似標錯／類別混淆", description: "Review class confusion and suspected label errors.", zhDescription: "覆核類別混淆與疑似標錯的資料。", testId: "open-label-quality" },
  { id: "diagnostics", label: "Diagnostics", zhLabel: "模型診斷", description: "Inspect evidence for the selected image.", zhDescription: "檢視所選影像的模型歸因證據。", testId: "open-diagnostics" },
];

const statusText: Record<WorkerStatus, [string, string]> = {
  connecting: ["Connecting to local worker", "正在連線"],
  connected: ["Local worker connected", "本機已連線"],
  offline: ["Local worker offline", "本機服務離線"],
  incompatible: ["Worker version mismatch", "服務版本不符"],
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
  const { t } = useUiLanguage();
  const tools = reviewTools.filter(({ id }) => id === "diagnostics" ? hasDiagnostics : canReview);
  if (!tools.length) return null;

  return (
    <nav className="run-review-nav" aria-label={t("Current analysis tools", "本次分析工具")}>
      <strong>{t("Review this run", "覆核本次分析")}</strong>
      {tools.map(({ id, label, zhLabel, description, zhDescription, testId }) => (
        <button key={id} type="button" title={t(description, zhDescription)} data-testid={testId}
          aria-current={active === id ? "page" : undefined} onClick={() => onNavigate(id)}>{t(label, zhLabel)}</button>
      ))}
    </nav>
  );
}

export default function WorkspaceNavigation({ active, curationCount, workerStatus, releaseCommit, onNavigate, onRetry, onOpenFeedback }: {
  active: Workspace;
  curationCount: number | null;
  workerStatus: WorkerStatus;
  releaseCommit?: string;
  onNavigate: (tool: Workspace) => void;
  onRetry: () => void;
  onOpenFeedback: () => void;
}) {
  const { t, language, setLanguage } = useUiLanguage();
  const [open, setOpen] = useState(false);
  const more = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const activePrimary = isRunReview(active) ? "visualize" : active;
  const currentExtra = toolGroups.flatMap(({ tools }) => tools).find(({ id }) => id === active);
  const currentExtraLabel = currentExtra && t(currentExtra.label, currentExtra.zhLabel);
  const moreLabel = t("More tools", "功能地圖");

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
      <nav className="workspace-navigation" aria-label={t("LV tools", "LV 工具")}>
        {primaryTools.map(({ id, label, zhLabel, description, zhDescription }) => (
          <button key={id} type="button" title={t(description, zhDescription)} aria-current={activePrimary === id ? "page" : undefined}
            onClick={() => onNavigate(id)}>{t(label, zhLabel)}</button>
        ))}
        <div className="workspace-more" ref={more}>
          <button type="button" ref={trigger} aria-expanded={open} aria-controls="lv-more-tools" aria-label={currentExtraLabel ? `${moreLabel}: ${currentExtraLabel}` : moreLabel}
            className={currentExtra ? "workspace-more-active" : undefined} onClick={() => setOpen(!open)}>
            <span>{currentExtraLabel ?? moreLabel}</span><span className="workspace-chevron" aria-hidden="true" />
          </button>
          <div className="workspace-tool-panel" id="lv-more-tools" hidden={!open}>
            {toolGroups.map(({ label, zhLabel, tools }) => (
              <section className="workspace-tool-group" key={label} aria-label={t(label, zhLabel)}>
                <h2>{t(label, zhLabel)}</h2>
                {tools.map(({ id, label: name, zhLabel: zhName, description, zhDescription, testId }) => (
                  <button key={id} type="button" data-testid={testId} aria-current={active === id ? "page" : undefined}
                    onClick={() => {
                      setOpen(false);
                      trigger.current?.focus();
                      onNavigate(id);
                    }}>
                    <strong>{t(name, zhName)}</strong><span>{t(description, zhDescription)}</span>
                  </button>
                ))}
              </section>
            ))}
          </div>
        </div>
        <button type="button" className="workspace-queue" data-testid="open-curation"
          aria-current={active === "curation" ? "page" : undefined} title={t("Review and export your collected samples.", "覆核及匯出已加入清單的樣本。")}
          onClick={() => onNavigate("curation")}>{t("Curation", "策展與匯出")}{curationCount === null ? "" : ` (${curationCount})`}</button>
        <button type="button" data-testid="open-labeling-feedback" onClick={onOpenFeedback}>{t("Labeling feedback", "標註回饋")}</button>
      </nav>
      <div className={`workspace-worker workspace-worker-${workerStatus}`}>
        <span className="workspace-worker-dot" aria-hidden="true" />
        <span className="workspace-worker-identity">
          <span aria-live="polite">{t(...statusText[workerStatus])}</span>
          {releaseCommit && (
            <code data-testid="lv-release-commit" title={t(`LV release commit ${releaseCommit}`, `LV 發布版本 ${releaseCommit}`)}>
              {releaseCommit.slice(0, 7)}
            </code>
          )}
        </span>
        {(workerStatus === "offline" || workerStatus === "incompatible") && (
          <button type="button" onClick={onRetry}>{t("Retry", "重試")}</button>
        )}
        <select className="workspace-language" aria-label={t("Interface language", "介面語言")} value={language}
          onChange={(event) => setLanguage(event.target.value === "en" ? "en" : "zh-Hant")}>
          <option value="zh-Hant" lang="zh-Hant">繁中</option>
          <option value="en" lang="en">English</option>
        </select>
      </div>
    </header>
  );
}

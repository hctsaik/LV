import { useEffect, useRef, useState } from "react";
import { useUiLanguage } from "./UiLanguage";
import { lvBuildId, lvBuildRevision } from "./buildInfo";

export type Workspace = "visualize" | "compare" | "coverage" | "anomaly" | "fewshot" | "groupdiff" | "evaluation" | "curation" | "feedback" | "false_positive" | "class_similarity" | "label_quality" | "diagnostics";
export type WorkerStatus = "connecting" | "connected" | "offline" | "incompatible";

type Tool = { id: Workspace; label: string; zhLabel: string; description: string; zhDescription: string; testId?: string };

const primaryTools: Tool[] = [
  { id: "visualize", label: "Visualize", zhLabel: "資料探索", description: "Map an image collection and inspect each source.", zhDescription: "投影特徵並檢視來源影像。" },
  { id: "label_quality", label: "CleanLab", zhLabel: "CleanLab", description: "Inspect data quality and review labels.", zhDescription: "檢查資料品質、覆核與匯出。", testId: "open-cleanlab" },
  { id: "compare", label: "Compare", zhLabel: "資料分布比較", description: "Measure overall drift between two datasets.", zhDescription: "比較 A／B 兩組資料的整體與逐類別分布。" },
  { id: "coverage", label: "Coverage", zhLabel: "完整度熱力圖", description: "Find sparse regions and missing examples.", zhDescription: "查看屬性缺格、稀疏盲區與補洞候選。" },
  { id: "diagnostics", label: "Model diagnostics", zhLabel: "模型診斷", description: "Inspect model explanations for a selected image.", zhDescription: "檢視選取影像的模型解釋。" },
  { id: "false_positive", label: "False-positive cases", zhLabel: "誤逮案件", description: "Investigate cases and review evidence.", zhDescription: "調查案件並覆核證據。" },
  { id: "anomaly", label: "Anomaly detection", zhLabel: "瑕疵偵測", description: "Score defects against a bank of normal samples.", zhDescription: "建立正常樣本庫並依異常分數覆核。", testId: "open-anomaly-bank" },
  { id: "fewshot", label: "Search by example", zhLabel: "以樣搜樣", description: "Find similar images or labeled objects.", zhDescription: "用樣本集搜尋相似影像或物件。", testId: "open-fewshot-samples" },
  { id: "groupdiff", label: "Image differences", zhLabel: "差異探索", description: "Locate changes within aligned images.", zhDescription: "對照對齊的 Good／Bad 影像，定位差異區域。", testId: "open-groupdiff" },
  { id: "curation", label: "Export", zhLabel: "匯出", description: "Review and export your collected samples.", zhDescription: "覆核並匯出跨工具收集的樣本。", testId: "open-curation" },
  { id: "feedback", label: "Labeling feedback", zhLabel: "標註回饋", description: "Read back and apply completed labeling work.", zhDescription: "回讀標註結果並套用至資料集。", testId: "open-labeling-feedback" },
];

const statusText: Record<WorkerStatus, [string, string]> = {
  connecting: ["Connecting to local worker", "正在連線"],
  connected: ["Local worker connected", "本機已連線"],
  offline: ["Local worker offline", "本機服務離線"],
  incompatible: ["Worker version mismatch", "服務版本不符"],
};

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
  const [featureMapOpen, setFeatureMapOpen] = useState(false);
  const featureMap = useRef<HTMLDivElement>(null);
  const featureMapTrigger = useRef<HTMLButtonElement>(null);
  const activePrimary = primaryTools.some(({ id }) => id === active) ? active : "visualize";

  useEffect(() => {
    if (!featureMapOpen) return;
    function onPointerDown(event: PointerEvent) {
      const target = event.target as Node;
      if (!featureMap.current?.contains(target)) setFeatureMapOpen(false);
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      setFeatureMapOpen(false);
      featureMapTrigger.current?.focus();
    }
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [featureMapOpen]);

  return (
    <header className="workspace-topbar">
      <div className="brand-lockup">
        <span className="brand-mark" aria-hidden="true"><span className="brand-projection" /></span>
        <span className="brand-name">VisualLatent</span>
      </div>
      <nav className="workspace-navigation" aria-label={t("LV tools", "LV 工具")}>
        {primaryTools.map(({ id, label, zhLabel, description, zhDescription, testId }) => (
          <button key={id} type="button" title={t(description, zhDescription)} data-testid={testId} aria-current={activePrimary === id ? "page" : undefined}
            onClick={() => id === "feedback" ? onOpenFeedback() : onNavigate(id)}>{id === "curation" && curationCount !== null ? `${t(label, zhLabel)} (${curationCount})` : t(label, zhLabel)}</button>
        ))}
        <div className="workspace-feature-map" ref={featureMap}>
          <button type="button" ref={featureMapTrigger} aria-expanded={featureMapOpen} aria-controls="workspace-feature-map-panel"
            onClick={() => setFeatureMapOpen((value) => !value)}>
            {t("✨ Feature map", "✨ 功能地圖")}
          </button>
          <div className="workspace-feature-map-panel" id="workspace-feature-map-panel" hidden={!featureMapOpen}>
            <h2>{t("🧭 Six tool groups: explore, then act", "🧭 六個工具的關係：先探索，再行動")}</h2>
            <p><strong>{t("Explore and coverage", "資料探索／覆蓋")}</strong><br />{t("Visualize: inspect points, images, label disagreement, and outliers. Compare: measure drift between two datasets. Coverage: find gaps within one dataset.", "Visualize：框選看圖、檢視標籤分歧與離群。Compare：比較兩組資料分布。完整度：找出單一資料集內部的缺口。")}</p>
            <p><strong>{t("Anomaly detection", "瑕疵偵測")}</strong>{t(" · Build a Normal Bank, score samples, and review likely defects.", "：建立 Normal Bank、計算異常風險並覆核候選。")}</p>
            <p><strong>{t("Image differences", "差異探索")}</strong>{t(" · Compare aligned Good and Bad groups patch by patch to locate differences.", "：逐 patch 對照已對齊的 Good／Bad 影像，定位差異區域。")}</p>
            <p><strong>{t("Export list", "匯出清單")}</strong>{t(" · Collect candidates across tools, then export a subset or send them to Labeling.", "：跨工具累積候選，再匯出子集或送往 Labeling。")}</p>
            <p><strong>{t("Labeling feedback", "標註回饋")}</strong>{t(" · Read completed labeling work back into the analysis workflow.", "：讀回已完成的標註並套用至分析流程。")}</p>
            <p className="workspace-feature-map-flow">{t("Explore → select or collect candidates → send to Labeling → apply returned annotations.", "探索 → 選取或加入候選 → 送往 Labeling → 套用回傳標註。")}</p>
            <h3>{t("Common actions", "常用操作")}</h3>
            <p>{t("Select points to inspect thumbnails. Search by text with Chinese-CLIP or by image from a selected example. Scan duplicates and cross-split leakage. Sort by outlier or label disagreement; use Sampling for diverse picks; use the Health Card for per-image root cause.", "在散佈圖選取資料點以檢視縮圖。選 Chinese-CLIP 後可用文字搜尋，也可從選取影像以圖搜圖。掃描重複影像與跨 split 洩漏；依離群度或標籤分歧排序；用選樣挑出多樣樣本，用體檢卡檢視單張影像根因。")}</p>
            <p>{t("The curation journal records the selection and reason. A fixed UMAP reference keeps layouts comparable across runs. Compare supports YOLO folders; Coverage can find sparse regions and project new-folder candidates.", "策展日誌會記錄選取項目與理由。固定 UMAP 參考系可比較不同 Run 的佈局。Compare 支援 YOLO 資料夾；完整度可找稀疏盲區並投影新資料夾候選。")}</p>
            <p>{t("Dataset manifests record image hashes and embedding references for traceability.", "資料合約 manifest 會記錄影像雜湊與特徵參照，方便追溯。")}</p>
          </div>
        </div>
      </nav>
      <div className={`workspace-worker workspace-worker-${workerStatus}`}>
        <span className="workspace-build" title={t(`Source commit ${lvBuildRevision}`, `原始碼 commit：${lvBuildRevision}`)}>
          {t(`Build ${lvBuildId}`, `版本 ${lvBuildId}`)} · {lvBuildRevision}
        </span>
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

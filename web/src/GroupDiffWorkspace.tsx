import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";
import type { Config, Data, Layout } from "plotly.js";
import { api, type GroupDiffPca, type GroupDiffRegion, type GroupDiffRun, type JobStatus, type ModelOption } from "./api";
import { LocalFolderInput } from "./AnomalyFolderFields";
import { plotlyToolbar } from "./plotlyToolbar";
import { useUiLanguage } from "./UiLanguage";
import AvailableImage from "./AvailableImage";
import "./comparisonCharts.css";

type Side = "good" | "bad";

const Plot = createPlotlyComponent(Plotly);
const pcaPlotConfig: Partial<Config> = {
  ...plotlyToolbar.en,
  responsive: false,
  displayModeBar: true,
  modeBarButtonsToRemove: ["select2d", "lasso2d"],
};
const chinesePcaPlotConfig: Partial<Config> = {
  ...pcaPlotConfig,
  ...plotlyToolbar["zh-Hant"],
  responsive: false,
};

function FolderList({
  side, title, folders, draft, setDraft, add, remove, choose, disabled,
}: {
  side: Side; title: string; folders: string[]; draft: string;
  setDraft: (value: string) => void; add: () => void; remove: (path: string) => void; choose: () => void;
  disabled: boolean;
}) {
  const { t } = useUiLanguage();
  return (
    <section className="compare-folder-section">
      <div className="section-heading"><h2>{title}</h2></div>
      <button className="host-picker" type="button" onClick={choose} disabled={disabled}>
        選擇{title}資料夾
      </button>
      <label className="field-label" htmlFor={`groupdiff-${side}-folder`}>資料夾路徑</label>
      <div className="folder-input-row">
        <input id={`groupdiff-${side}-folder`} value={draft} onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => event.key === "Enter" && add()} placeholder="貼上本機影像資料夾路徑" autoComplete="off" disabled={disabled} />
        <button type="button" className="add-folder" onClick={add} aria-label={t("Add " + title + " folder", "加入" + title + "資料夾")} disabled={disabled}>+</button>
      </div>
      {folders.length > 0 && <ul className="folder-list" aria-label={t(title + " folders", title + "資料夾")}>
        {folders.map((folder) => <li key={folder} title={api.folderTitle(folder)}><span className="folder-chip-dot" />
          <span className="folder-chip-name">{api.folderName(folder)}</span>
          <button type="button" aria-label={t("Remove " + api.folderTitle(folder), "移除「" + api.folderName(folder) + "」")} onClick={() => remove(folder)} disabled={disabled}>×</button>
        </li>)}
      </ul>}
    </section>
  );
}

function GroupPca({ pca }: { pca: GroupDiffPca }) {
  const { language, t } = useUiLanguage();
  const good = t("Good", "良品");
  const bad = t("Bad", "不良品");
  const figure = useRef<HTMLElement>(null);
  const expandButton = useRef<HTMLButtonElement>(null);
  const plotContainer = useRef<HTMLDivElement>(null);
  const plot = useRef<HTMLElement | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [plotSize, setPlotSize] = useState({ width: 0, height: 380 });
  const xLabel = `PC1 (${(pca.evr[0] * 100).toFixed(0)}%)`;
  const yLabel = `PC2 (${(pca.evr[1] * 100).toFixed(0)}%)`;
  useEffect(() => {
    const container = plotContainer.current;
    const chart = figure.current;
    if (!container || !chart) return;
    const updateExpanded = () => {
      const open = chart.matches(":popover-open");
      if (!open) chart.removeAttribute("popover");
      setExpanded(open);
      expandButton.current?.focus({ preventScroll: true });
    };
    chart.addEventListener("toggle", updateExpanded);
    const observer = new ResizeObserver(([entry]) => {
      const width = Math.round(entry.contentRect.width);
      const height = Math.round(entry.contentRect.height);
      if (width > 0 && height > 0) {
        const graph = plot.current;
        if (graph) {
          // Update the existing graph so expanding or resizing keeps the current zoom and legend.
          void Plotly.relayout(graph, { width, height });
        } else {
          setPlotSize((current) => current.width === width && current.height === height ? current : { width, height });
        }
      }
    });
    observer.observe(container);
    return () => {
      observer.disconnect();
      chart.removeEventListener("toggle", updateExpanded);
    };
  }, []);
  const data = useMemo<Data[]>(() => [{
    type: "scatter", mode: "markers", name: good,
    x: pca.xy_good.map(([x]) => x), y: pca.xy_good.map(([, y]) => y),
    marker: { color: "#2b8a3e", size: 7, symbol: "circle" },
  }, {
    type: "scatter", mode: "markers", name: bad,
    x: pca.xy_bad.map(([x]) => x), y: pca.xy_bad.map(([, y]) => y),
    marker: { color: "#c92a2a", size: 7, symbol: "square" },
  }], [pca, good, bad]);
  const layout = useMemo<Partial<Layout>>(() => ({
    ...plotSize, dragmode: "zoom", uirevision: "groupdiff-pca",
    margin: { l: 55, r: 16, t: 34, b: 87 },
    xaxis: { title: { text: xLabel }, gridcolor: "#e4eaf2" },
    yaxis: { title: { text: yLabel }, gridcolor: "#e4eaf2" },
    legend: { orientation: "h", x: 0.5, xanchor: "center", y: -0.2, yanchor: "top" },
  }), [plotSize, xLabel, yLabel]);

  function toggleExpanded() {
    const chart = figure.current;
    if (!chart) return;
    if (chart.matches(":popover-open")) {
      chart.hidePopover();
    } else {
      chart.setAttribute("popover", "auto");
      chart.showPopover();
    }
  }

  if (!pca.xy_good.length && !pca.xy_bad.length) return <p className="field-note">PCA 沒有可繪製的樣本。</p>;
  return (
    <figure ref={figure} className="groupdiff-pca" data-testid="groupdiff-pca"
      aria-label={t("Good and bad samples in unsupervised PCA", "良品與不良品的非監督式 PCA")}>
      <div className="groupdiff-pca-toolbar">
        <button ref={expandButton} type="button" className="secondary-action" onClick={toggleExpanded} aria-expanded={expanded}>
          {expanded ? t("Exit full screen", "離開全螢幕") : t("Full screen", "全螢幕")}
        </button>
      </div>
      <div ref={plotContainer} className="groupdiff-pca-plot">
        {plotSize.width > 0 && <Plot data={data} layout={layout} config={language === "zh-Hant" ? chinesePcaPlotConfig : pcaPlotConfig}
          onInitialized={(_, graph) => { plot.current = graph; }} />}
      </div>
      <figcaption className="comparison-chart-caption">PCA 軸以兩組的影像特徵計算。括號內是各軸可解釋的變異比例。兩群若重疊，應更保守解讀局部差異。</figcaption>
    </figure>
  );
}

function RegionGallery({ runId, region, side }: { runId: string; region: GroupDiffRegion; side: Side }) {
  const { t } = useUiLanguage();
  const count = side === "good" ? region.good_count : region.bad_count;
  const label = side === "good" ? t("Typical good samples", "代表性良品") : t("Most different bad samples", "差異最明顯的不良品");
  return <div className={`groupdiff-gallery ${side}`}>
    <h3>{label}</h3>
    {count ? <div className="groupdiff-gallery-grid">{Array.from({ length: Math.min(count, 3) }, (_, index) =>
      <AvailableImage key={index} data-testid={`groupdiff-${side}-region-image`} loading="lazy"
        src={api.groupDiffRegionImageUrl(runId, region.rank, side, index)} alt={label + " " + (index + 1)} />,
    )}</div> : <p className="field-note">代表圖已無法讀取。</p>}
  </div>;
}

export default function GroupDiffWorkspace({
  models, loadingModels, connected,
}: { models: ModelOption[]; loadingModels: boolean; connected: boolean }) {
  const { language, t } = useUiLanguage();
  const goodLabel = t("Good", "良品");
  const badLabel = t("Bad", "不良品");
  const [goodFolders, setGoodFolders] = useState<string[]>([]);
  const [badFolders, setBadFolders] = useState<string[]>([]);
  const [goodDraft, setGoodDraft] = useState("");
  const [badDraft, setBadDraft] = useState("");
  const [modelId, setModelId] = useState("");
  const [nPerm, setNPerm] = useState<100 | 200 | 500>(200);
  const [alpha, setAlpha] = useState<0.01 | 0.05 | 0.1>(0.05);
  const [topK, setTopK] = useState(5);
  const [seed, setSeed] = useState(0);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [run, setRun] = useState<GroupDiffRun | null>(null);
  const [runSignature, setRunSignature] = useState("");
  const [regionRank, setRegionRank] = useState(1);
  const [baseSide, setBaseSide] = useState<Side>("bad");
  const [specificBase, setSpecificBase] = useState("");
  const [overlayAlpha, setOverlayAlpha] = useState(0.55);
  const [displayWidth, setDisplayWidth] = useState(640);
  const [outputDir, setOutputDir] = useState("");
  const [pca, setPca] = useState<GroupDiffPca | null>(null);
  const [loadingPca, setLoadingPca] = useState(false);
  const [exportBusy, setExportBusy] = useState(false);
  const [exportFeedback, setExportFeedback] = useState<{ message: string; complete: boolean } | null>(null);
  const [error, setError] = useState("");
  const [failedSignature, setFailedSignature] = useState<string | null>(null);
  const helpPopover = useRef<HTMLDivElement>(null);
  const advancedPopover = useRef<HTMLDivElement>(null);
  const dinoModels = useMemo(() => models.filter((model) => model.available && model.model_id.startsWith("dinov2_vit")), [models]);

  useEffect(() => {
    if (dinoModels.some((model) => model.model_id === modelId)) return;
    const preferred = dinoModels.find((model) => model.model_id === "dinov2_vits14") || dinoModels[0];
    setModelId(preferred?.model_id ?? "");
  }, [dinoModels, modelId]);

  const effectiveGoodFolders = goodDraft.trim() && !goodFolders.includes(goodDraft.trim()) ? [...goodFolders, goodDraft.trim()] : goodFolders;
  const effectiveBadFolders = badDraft.trim() && !badFolders.includes(badDraft.trim()) ? [...badFolders, badDraft.trim()] : badFolders;
  const runRequirement = !effectiveGoodFolders.length || !effectiveBadFolders.length ? "良品與不良品各需至少一個資料夾。"
    : loadingModels ? "正在載入本機特徵模型…"
    : !connected ? "連線至本機服務後才能開始分析。"
    : !modelId ? "請先選擇可用的 DINOv2 模型。"
    : "";
  const currentSignature = JSON.stringify({ goodFolders: effectiveGoodFolders, badFolders: effectiveBadFolders, goodDraft: "", badDraft: "", modelId, nPerm, alpha, topK, seed });
  const currentSignatureRef = useRef(currentSignature);
  currentSignatureRef.current = currentSignature;
  const analysisFailed = failedSignature === currentSignature;
  const stale = Boolean(run && !analysisFailed && runSignature !== currentSignature);
  const selectedRegion = run?.regions.find((region) => region.rank === regionRank) ?? run?.regions[0] ?? null;
  const base = useMemo<{ side: Side; index: number } | null>(() => {
    if (!run) return null;
    if (specificBase) {
      const [side, index] = specificBase.split(":");
      if (side === "good" || side === "bad") return { side, index: Number(index) };
    }
    return { side: baseSide, index: baseSide === "good" ? run.base_good_index : run.base_bad_index };
  }, [baseSide, run, specificBase]);

  useEffect(() => {
    if (!run) { setPca(null); setLoadingPca(false); return; }
    let active = true;
    setLoadingPca(true);
    api.groupDiffPca(run.run_id).then((value) => { if (active) setPca(value); })
      .catch(() => { if (active) setPca(null); })
      .finally(() => { if (active) setLoadingPca(false); });
    return () => { active = false; };
  }, [run]);

  function addFolder(side: Side) {
    const draft = side === "good" ? goodDraft : badDraft;
    const path = draft.trim();
    if (!path) return;
    if (side === "good") { setGoodFolders((current) => current.includes(path) ? current : [...current, path]); setGoodDraft(""); }
    else { setBadFolders((current) => current.includes(path) ? current : [...current, path]); setBadDraft(""); }
  }

  async function chooseFolder(side: Side) {
    setError("");
    if (!window.cimHost?.chooseFile) { document.getElementById(`groupdiff-${side}-folder`)?.focus(); return; }
    try {
      const paths = await api.chooseNativeFolders();
      if (!paths.length) return;
      if (side === "good") setGoodFolders((current) => [...new Set([...current, ...paths])]);
      else setBadFolders((current) => [...new Set([...current, ...paths])]);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "無法選擇本機資料夾。"); }
  }

  async function chooseOutputFolder() {
    setExportFeedback(null);
    if (!window.cimHost?.chooseFile) { document.getElementById("groupdiff-output-folder")?.focus(); return; }
    try {
      const paths = await api.chooseNativeFolders();
      if (!paths.length) return;
      if (paths.length !== 1) throw new Error("請選擇一個輸出資料夾。");
      setOutputDir(paths[0]);
    } catch (reason) { setExportFeedback({ message: reason instanceof Error ? reason.message : "無法選擇輸出資料夾。", complete: false }); }
  }

  async function runAnalysis() {
    const good = [...goodFolders];
    const bad = [...badFolders];
    if (goodDraft.trim() && !good.includes(goodDraft.trim())) good.push(goodDraft.trim());
    if (badDraft.trim() && !bad.includes(badDraft.trim())) bad.push(badDraft.trim());
    if (!good.length || !bad.length) { setError("良品與不良品各需至少一個資料夾。"); return; }
    if (!modelId) { setError("請安裝可用的 DINOv2 模型後再分析。"); return; }
    setError(""); setFailedSignature(null); setExportFeedback(null); setBusy(true); setJob(null);
    const signature = JSON.stringify({ goodFolders: good, badFolders: bad, goodDraft: "", badDraft: "", modelId, nPerm, alpha, topK, seed });
    try {
      const created = await api.createGroupDiffJob({ good_dirs: good, bad_dirs: bad,
        good_folder_grant_ids: api.folderGrantIds(good), bad_folder_grant_ids: api.folderGrantIds(bad),
        model_id: modelId, n_perm: nPerm, alpha, top_k: topK, seed });
      let latest: JobStatus | null = null;
      for (let attempt = 0; attempt < 18_000; attempt += 1) {
        latest = await api.groupDiffJob(created.job_id);
        setJob(latest);
        if (["completed", "failed", "cancelled"].includes(latest.state)) break;
        await new Promise((resolve) => window.setTimeout(resolve, 350));
      }
      if (!latest || !["completed", "failed", "cancelled"].includes(latest.state)) throw new Error("分析時間過長；請確認本機模型和影像資料後再重試。");
      if (latest.state === "failed") throw new Error(latest.error?.message || "群組差異分析失敗。");
      if (latest.state !== "completed" || !latest.run_id) throw new Error("分析工作未回傳有效結果。");
      const result = await api.groupDiffRun(latest.run_id);
      setPca(null);
      setRun(result); setRunSignature(signature); setRegionRank(result.regions[0]?.rank ?? 1);
      setSpecificBase("");
    } catch (reason) { setFailedSignature(currentSignatureRef.current); setError(reason instanceof Error ? reason.message : "群組差異分析失敗。"); }
    finally { setBusy(false); }
  }

  async function exportReport() {
    if (!run || busy || analysisFailed || !outputDir.trim()) return;
    setExportFeedback(null); setExportBusy(true);
    try {
      const folder = outputDir.trim();
      const result = await api.exportGroupDiff(run.run_id, folder, api.folderGrantIds([folder])[0]);
      setExportFeedback({ message: `已匯出 ${result.count} 個檔案至「${api.folderTitle(folder)}」：${result.files.join("、")}`, complete: true });
    } catch (reason) { setExportFeedback({ message: reason instanceof Error ? reason.message : "匯出差異分析報告失敗。", complete: false }); }
    finally { setExportBusy(false); }
  }

  return (
    <div className="compare-workspace groupdiff-workspace">
      <main className="groupdiff-page">
        <header className="groupdiff-page-header">
          <div>
            <h1>🧪 Good／Bad 差異探索（群組 patch 差異）</h1>
            <p className="intro">比對相同位置的特徵，找出兩群影像的穩定差異。請使用大致對齊的影像。</p>
          </div>
          <button type="button" className="secondary-action groupdiff-help-button" aria-label="差異探索說明"
            onClick={() => {
              const popover = helpPopover.current;
              if (!popover) return;
              if (popover.matches(":popover-open")) popover.hidePopover();
              else popover.showPopover();
            }}>❓</button>
          <div ref={helpPopover} id="groupdiff-help-popover" className="groupdiff-help-popover" popover="auto">
            <strong>這是「群對群」的比較</strong>
            <p>把 Good 與 Bad 各當一群，逐 patch 位置比較特徵分布，找出反覆出現的差異位置。</p>
            <ul>
              <li>瑕疵偵測回答「單張影像哪裡怪」；這裡回答「Bad 群和 Good 群差在哪」。</li>
              <li>差異探索要求兩組影像大致對齊；整體分布比較不需要對齊。</li>
              <li>若統計上無法區分兩群，系統會明確提醒；熱圖也可以另行查看。</li>
              <li>匯出只會寫入另選的輸出資料夾，不會修改來源資料夾。</li>
            </ul>
          </div>
        </header>

        <div className="groupdiff-source-grid">
        <FolderList side="good" title={goodLabel} folders={goodFolders} draft={goodDraft} setDraft={setGoodDraft}
          add={() => addFolder("good")} remove={(path) => setGoodFolders((current) => current.filter((item) => item !== path))} choose={() => void chooseFolder("good")} disabled={busy} />
        <FolderList side="bad" title={badLabel} folders={badFolders} draft={badDraft} setDraft={setBadDraft}
          add={() => addFolder("bad")} remove={(path) => setBadFolders((current) => current.filter((item) => item !== path))} choose={() => void chooseFolder("bad")} disabled={busy} />
        </div>

        <div className="groupdiff-config-row">
          <section className="groupdiff-model-control">
          <label className="field-label" htmlFor="groupdiff-model">特徵模型</label>
          <select id="groupdiff-model" aria-label="特徵模型" value={modelId} onChange={(event) => setModelId(event.target.value)} disabled={busy || loadingModels || !dinoModels.length}>
            {!dinoModels.length && <option value="">{loadingModels ? "正在載入…" : "沒有已安裝的模型"}</option>}
            {dinoModels.map((model) => <option key={model.model_id} value={model.model_id}>{model.name}</option>)}
          </select>
          {!loadingModels && !dinoModels.length && <div className="model-empty">請先安裝 DINOv2 模型以進行局部差異分析。</div>}
          </section>
          <button type="button" className="secondary-action groupdiff-advanced-button" aria-label="進階統計參數"
            disabled={busy} onClick={() => {
              const popover = advancedPopover.current;
              if (!popover) return;
              if (popover.matches(":popover-open")) popover.hidePopover();
              else popover.showPopover();
            }}>⚙ 進階</button>
          <div ref={advancedPopover} className="groupdiff-advanced-popover" popover="auto">
            <label className="field-label" htmlFor="groupdiff-top-k">最多顯示的差異區域數</label>
            <input id="groupdiff-top-k" type="number" min="1" max="10" value={topK} onChange={(event) => setTopK(Math.max(1, Math.min(10, Number(event.target.value) || 1)))} disabled={busy} />
            <label className="field-label" htmlFor="groupdiff-permutations">隨機重分組次數（校準統計門檻）</label>
            <select id="groupdiff-permutations" aria-label="隨機重分組次數" value={nPerm} onChange={(event) => setNPerm(Number(event.target.value) as 100 | 200 | 500)} disabled={busy}>
              {[100, 200, 500].map((count) => <option key={count} value={count}>{count}</option>)}
            </select>
            <label className="field-label" htmlFor="groupdiff-alpha">顯著水準 α</label>
            <select id="groupdiff-alpha" aria-label="顯著水準" value={alpha} onChange={(event) => setAlpha(Number(event.target.value) as 0.01 | 0.05 | 0.1)} disabled={busy}>
              {[0.01, 0.05, 0.1].map((value) => <option key={value} value={value}>{value.toFixed(2)}</option>)}
            </select>
            <label className="field-label" htmlFor="groupdiff-seed">{t("Random seed", "亂數種子")}</label>
            <input id="groupdiff-seed" type="number" min="0" max="9999" value={seed} onChange={(event) => setSeed(Math.max(0, Math.min(9999, Number(event.target.value) || 0)))} disabled={busy} />
          </div>
        </div>

        {error && <div className="alert alert-error" role="alert">{error}</div>}
        <button className="run-button" type="button" data-testid="groupdiff-run" onClick={() => void runAnalysis()}
          disabled={busy || Boolean(runRequirement)} aria-describedby={runRequirement ? "groupdiff-run-requirement" : undefined}>
          {busy ? "正在分析差異…" : "分析差異"}
        </button>
        {runRequirement && !busy && <p id="groupdiff-run-requirement" className="field-note">{runRequirement}</p>}

      <section className="compare-results groupdiff-results" aria-labelledby="groupdiff-results-title">
        <div className="results-header"><div>
          <h2 id="groupdiff-results-title">{run ? "差異分析結果" : "準備群組差異分析"}</h2>
          <p>{run ? models.find((model) => model.model_id === run.meta.model)?.name || run.meta.model : "找出良品與不良品反覆出現差異的位置。"}</p></div>
        </div>
        {busy && <div className="progress-card" data-testid="groupdiff-job-status" role="status">
          <div className="progress-row"><span>{job?.message || "準備差異分析"}</span><strong>{Math.round(job?.percent || 0)}%</strong></div>
          <div className="progress-track"><div className="progress-fill" style={{ width: Math.max(3, job?.percent || 0) + "%" }} /></div>
        </div>}
        {!busy && job?.state === "completed" && <div className="completion-label" data-testid="groupdiff-job-status">✓ 分析完成</div>}
        {stale && <div className="alert alert-warning" role="status">設定已變更；下方仍是上次分析結果，請重新執行以套用新設定。</div>}

        {run && !analysisFailed && !busy ? <>
          <section className={`groupdiff-verdict comparison-evidence ${run.verdict ? "groupdiff-verdict-found" : "groupdiff-verdict-null"}`} data-testid="groupdiff-verdict" role="status">
            <h3>{run.verdict ? "兩群存在穩定的局部差異" : "未發現穩定差異"}</h3>
            <p>{run.verdict ? "可從熱圖和區域對照找出製程線索。" : "這次分析沒有足夠的統計證據區分兩群的局部特徵。熱圖僅供參考。"}</p>
            <dl className="groupdiff-run-metrics">
              <div><dt>{goodLabel}樣本</dt><dd>{run.n_good.toLocaleString(language === "zh-Hant" ? "zh-TW" : "en-US")} 張</dd></div>
              <div><dt>{badLabel}樣本</dt><dd>{run.n_bad.toLocaleString(language === "zh-Hant" ? "zh-TW" : "en-US")} 張</dd></div>
              <div><dt>整體顯著性</dt><dd>p={run.p_global.toFixed(4)}</dd></div>
              <div><dt>顯著水準</dt><dd>α={run.meta.alpha.toFixed(2)}</dd></div>
            </dl>
          </section>
          {run.warn_msgs.map((warning) => <div className="alert alert-warning" role="status" key={warning}>⚠ {warning}</div>)}
          <details key={run.run_id} className="groupdiff-heat-card" data-testid="groupdiff-heatmap-details" open={run.verdict}>
            <summary>{run.verdict ? "差異熱圖" : "仍要看熱圖（統計未達顯著，僅供參考）"}</summary>
            <div className="groupdiff-heat-controls">
              <label>熱圖自動底圖<select value={baseSide} onChange={(event) => setBaseSide(event.target.value as Side)}>
                <option value="bad">{badLabel}代表圖</option><option value="good">{goodLabel}代表圖</option>
              </select></label>
              <label>指定熱圖底圖<select value={specificBase} onChange={(event) => setSpecificBase(event.target.value)}>
                <option value="">使用自動代表圖</option>
                {run.bases_bad.map((name, index) => <option key={`b-${index}`} value={`bad:${index}`}>{badLabel}｜{name}</option>)}
                {run.bases_good.map((name, index) => <option key={`g-${index}`} value={`good:${index}`}>{goodLabel}｜{name}</option>)}
              </select></label>
              <label>熱力圖濃度 {overlayAlpha.toFixed(2)}<input aria-label="熱力圖濃度" type="range" min="0" max="1" step="0.05" value={overlayAlpha} onChange={(event) => setOverlayAlpha(Number(event.target.value))} /></label>
              <label>顯示寬度 {displayWidth}px<input aria-label="顯示寬度" type="range" min="320" max="1200" step="20" value={displayWidth} onChange={(event) => setDisplayWidth(Number(event.target.value))} /></label>
            </div>
            {base && <div className="groupdiff-heat-images" style={{ "--groupdiff-width": `${displayWidth}px` } as CSSProperties}>
              <figure><AvailableImage src={api.groupDiffBaseUrl(run.run_id, base.side, base.index, false, overlayAlpha)} alt={(base.side === "good" ? goodLabel : badLabel) + "原始底圖"} />
                <figcaption>原圖：{(base.side === "good" ? run.bases_good : run.bases_bad)[base.index]}</figcaption></figure>
              <figure><AvailableImage data-testid="groupdiff-heatmap" src={api.groupDiffBaseUrl(run.run_id, base.side, base.index, true, overlayAlpha)} alt="群組局部差異熱圖" />
                <figcaption>越紅，表示兩群在該位置的差異越大。底圖用來定位，顏色反映整組影像的差異。</figcaption></figure>
            </div>}
          </details>
          {selectedRegion ? <section className="drift-card groupdiff-region-card" data-testid="groupdiff-top-region">
            <div className="section-heading"><h2>差異最大的區域</h2></div>
            <label className="field-label" htmlFor="groupdiff-region">選擇區域</label>
            <select id="groupdiff-region" aria-label="選擇差異區域" value={selectedRegion.rank} onChange={(event) => setRegionRank(Number(event.target.value))}>
              {run.regions.map((region) => <option key={region.rank} value={region.rank}>第 {region.rank} 名 · z={region.peak_z.toFixed(2)} · {badLabel}差異比例 {region.pct}%</option>)}
            </select>
            <p className="comparison-chart-caption"><strong>{language === "zh-Hant" ? selectedRegion.text.replace(/\bGood\b/g, goodLabel).replace(/\bBad\b/g, badLabel) : selectedRegion.text}</strong>（峰值 z={selectedRegion.peak_z.toFixed(2)}、顯著門檻 {run.threshold_z.toFixed(2)}）。紅框標出差異區域。</p>
            <div className="groupdiff-region-grid"><RegionGallery runId={run.run_id} region={selectedRegion} side="good" /><RegionGallery runId={run.run_id} region={selectedRegion} side="bad" /></div>
          </section> : run.verdict && <div className="alert alert-info">統計顯著，但沒有連通區域超過門檻。可查看上方熱圖。</div>}
          <details className="groupdiff-pca-card"><summary>整體旁證（PCA，非監督）</summary>
            {pca ? <GroupPca key={run.run_id} pca={pca} /> : <p className="field-note" role="status">{loadingPca ? "正在計算 PCA 旁證…" : "目前無法繪製 PCA 旁證。"}</p>}
          </details>
          <section className="drift-card groupdiff-export-card">
            <div className="section-heading"><h2>匯出差異報告</h2></div>
            <div className="groupdiff-export-row"><LocalFolderInput id="groupdiff-output-folder" aria-label="報告輸出資料夾" value={outputDir} onChangeValue={setOutputDir} placeholder="選擇另一個輸出資料夾" />
              <button type="button" className="host-picker" onClick={() => void chooseOutputFolder()}>瀏覽</button>
              <button type="button" className="secondary-action" onClick={() => void exportReport()} disabled={exportBusy || !outputDir.trim()}>{exportBusy ? "匯出中…" : "匯出報告"}</button>
            </div>
            <p className="field-note">匯出熱圖、差異區域 CSV、良品與不良品對照圖及統計摘要。請另選來源以外的資料夾。</p>
            {exportFeedback && <p className={`alert ${exportFeedback.complete ? "alert-info" : "alert-error"}`} role={exportFeedback.complete ? "status" : "alert"}>{exportFeedback.message}</p>}
          </section>
        </> : !busy && !analysisFailed && <section className="comparison-start" aria-labelledby="groupdiff-start-title">
          <h3 id="groupdiff-start-title">準備兩組對齊影像</h3>
          <p>選擇同一拍攝站點、相近角度與比例的影像。每組至少選一個資料夾。</p>
          <dl className="comparison-start-options">
            <div><dt>{goodLabel}</dt><dd>可代表正常狀態的一組影像。</dd></div>
            <div><dt>{badLabel}</dt><dd>要與正常組比較的一組影像。</dd></div>
          </dl>
          <button type="button" className="comparison-primary-action" onClick={() => {
            if (!effectiveGoodFolders.length) void chooseFolder("good");
            else if (!effectiveBadFolders.length) void chooseFolder("bad");
            else document.getElementById("groupdiff-model")?.focus();
          }}>{!effectiveGoodFolders.length ? "選擇良品資料夾" : !effectiveBadFolders.length ? "選擇不良品資料夾" : "檢查模型設定"}</button>
        </section>}
      </section>
      </main>
    </div>
  );
}

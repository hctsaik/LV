import { useEffect, useMemo, useState, type CSSProperties } from "react";
import { api, type GroupDiffPca, type GroupDiffRegion, type GroupDiffRun, type JobStatus, type ModelOption } from "./api";
import "./comparisonCharts.css";

type Side = "good" | "bad";

function folderName(path: string) {
  return path.split(/[\\/]/).filter(Boolean).at(-1) || path;
}

function FolderList({
  side, title, folders, draft, setDraft, add, remove, choose, disabled,
}: {
  side: Side; title: string; folders: string[]; draft: string;
  setDraft: (value: string) => void; add: () => void; remove: (path: string) => void; choose: () => void;
  disabled: boolean;
}) {
  return (
    <section className="compare-folder-section">
      <div className="section-heading"><h2>{title}</h2></div>
      <button className="host-picker" type="button" onClick={choose} disabled={disabled}>
        從本機選擇 {title} 資料夾
      </button>
      <label className="field-label" htmlFor={`groupdiff-${side}-folder`}>資料夾路徑</label>
      <div className="folder-input-row">
        <input id={`groupdiff-${side}-folder`} value={draft} onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => event.key === "Enter" && add()} placeholder="貼上本機影像資料夾路徑" autoComplete="off" disabled={disabled} />
        <button type="button" className="add-folder" onClick={add} aria-label={`Add ${title} folder`} disabled={disabled}>+</button>
      </div>
      {folders.length > 0 && <ul className="folder-list" aria-label={`${title} folders`}>
        {folders.map((folder) => <li key={folder} title={folder}><span className="folder-chip-dot" />
          <span className="folder-chip-name">{folderName(folder)}</span>
          <button type="button" aria-label={`Remove ${folder}`} onClick={() => remove(folder)} disabled={disabled}>×</button>
        </li>)}
      </ul>}
    </section>
  );
}

function GroupPca({ pca }: { pca: GroupDiffPca }) {
  const all = [...pca.xy_good, ...pca.xy_bad];
  if (!all.length) return <p className="field-note">PCA 沒有可繪製的樣本。</p>;
  const xs = all.map((point) => point[0]);
  const ys = all.map((point) => point[1]);
  const xMin = Math.min(...xs), xMax = Math.max(...xs), yMin = Math.min(...ys), yMax = Math.max(...ys);
  const xPad = (xMax - xMin || 1) * 0.08, yPad = (yMax - yMin || 1) * 0.08;
  const xSpan = xMax - xMin + 2 * xPad, ySpan = yMax - yMin + 2 * yPad;
  const left = 66, right = 638, top = 24, bottom = 324;
  const xLabel = `PC1（${(pca.evr[0] * 100).toFixed(0)}%）`;
  const yLabel = `PC2（${(pca.evr[1] * 100).toFixed(0)}%）`;
  const format = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 3 });
  const ticks = Array.from({ length: 5 }, (_, index) => index / 4);
  const at = (point: number[]) => ({
    x: left + ((point[0] - xMin + xPad) / xSpan) * (right - left),
    y: bottom - ((point[1] - yMin + yPad) / ySpan) * (bottom - top),
  });
  return <figure className="groupdiff-pca" data-testid="groupdiff-pca">
    <ul className="comparison-chart-legend" aria-label="PCA 圖例">
      <li><i className="groupdiff-pca-key-good" data-symbol="circle" aria-hidden="true" />Good</li>
      <li><i className="groupdiff-pca-key-bad" data-symbol="square" aria-hidden="true" />Bad</li>
    </ul>
    <svg className="comparison-chart" viewBox="0 0 660 380" role="img" aria-label={`Good／Bad 非監督 PCA：${xLabel}、${yLabel}`}>
      <g aria-hidden="true">
        {ticks.map((step) => {
          const x = left + step * (right - left), y = bottom - step * (bottom - top);
          return <g key={step}>
            <line className="comparison-chart-grid" x1={x} y1={top} x2={x} y2={bottom} />
            <line className="comparison-chart-grid" x1={left} y1={y} x2={right} y2={y} />
            <text className="comparison-chart-tick" x={x} y={bottom + 19} textAnchor="middle">{format.format(xMin - xPad + step * xSpan)}</text>
            <text className="comparison-chart-tick" x={left - 8} y={y} dominantBaseline="middle" textAnchor="end">{format.format(yMin - yPad + step * ySpan)}</text>
          </g>;
        })}
        <path className="comparison-chart-axis" d={`M ${left} ${top} V ${bottom} H ${right}`} />
      </g>
      <text className="comparison-chart-label" x={(left + right) / 2} y="371" textAnchor="middle">{xLabel}</text>
      <text className="comparison-chart-label" transform={`translate(16 ${(top + bottom) / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
      {pca.xy_good.map((point, index) => { const pos = at(point); return <circle key={`g-${index}`} cx={pos.x} cy={pos.y} r="5" className="groupdiff-pca-good"><title>{`Good ${index + 1}`}</title></circle>; })}
      {pca.xy_bad.map((point, index) => { const pos = at(point); return <rect key={`b-${index}`} x={pos.x - 4.5} y={pos.y - 4.5} width="9" height="9" rx="1" className="groupdiff-pca-bad"><title>{`Bad ${index + 1}`}</title></rect>; })}
    </svg>
    <figcaption className="comparison-chart-caption">PCA 軸不使用 Good／Bad 標籤，括號內是各軸解釋的變異比例。兩群若重疊，應更保守解讀局部差異。</figcaption>
  </figure>;
}

function RegionGallery({ runId, region, side }: { runId: string; region: GroupDiffRegion; side: Side }) {
  const count = side === "good" ? region.good_count : region.bad_count;
  const label = side === "good" ? "Good（最典型長相）" : "Bad（差異最明顯）";
  return <div className={`groupdiff-gallery ${side}`}>
    <h3>{label}</h3>
    {count ? <div className="groupdiff-gallery-grid">{Array.from({ length: Math.min(count, 3) }, (_, index) =>
      <img key={index} data-testid={`groupdiff-${side}-region-image`} loading="lazy"
        src={api.groupDiffRegionImageUrl(runId, region.rank, side, index)} alt={`${side} ${index + 1} · ${region.text}`} />,
    )}</div> : <p className="field-note">代表圖已無法讀取。</p>}
  </div>;
}

export default function GroupDiffWorkspace({
  models, loadingModels, connected,
}: { models: ModelOption[]; loadingModels: boolean; connected: boolean }) {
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
  const [baseChoice, setBaseChoice] = useState("auto-bad");
  const [overlayAlpha, setOverlayAlpha] = useState(0.55);
  const [displayWidth, setDisplayWidth] = useState(640);
  const [outputDir, setOutputDir] = useState("");
  const [pca, setPca] = useState<GroupDiffPca | null>(null);
  const [loadingPca, setLoadingPca] = useState(false);
  const [exportBusy, setExportBusy] = useState(false);
  const [exportFeedback, setExportFeedback] = useState<{ message: string; complete: boolean } | null>(null);
  const [error, setError] = useState("");
  const dinoModels = useMemo(() => models.filter((model) => model.model_id.startsWith("dinov2_vit")), [models]);

  useEffect(() => {
    if (dinoModels.some((model) => model.model_id === modelId && model.available)) return;
    const preferred = dinoModels.find((model) => model.model_id === "dinov2_vits14" && model.available)
      || dinoModels.find((model) => model.available);
    if (preferred) setModelId(preferred.model_id);
  }, [dinoModels, modelId]);

  const effectiveGoodFolders = goodDraft.trim() && !goodFolders.includes(goodDraft.trim()) ? [...goodFolders, goodDraft.trim()] : goodFolders;
  const effectiveBadFolders = badDraft.trim() && !badFolders.includes(badDraft.trim()) ? [...badFolders, badDraft.trim()] : badFolders;
  const runRequirement = !effectiveGoodFolders.length || !effectiveBadFolders.length ? "Good 與 Bad 各需至少一個資料夾。"
    : loadingModels ? "正在載入本機特徵模型…"
    : !connected ? "連線至本機服務後才能開始分析。"
    : !modelId ? "請先選擇可用的 DINOv2 模型。"
    : "";
  const currentSignature = JSON.stringify({ goodFolders: effectiveGoodFolders, badFolders: effectiveBadFolders, goodDraft: "", badDraft: "", modelId, nPerm, alpha, topK, seed });
  const stale = Boolean(run && runSignature !== currentSignature);
  const selectedRegion = run?.regions.find((region) => region.rank === regionRank) ?? run?.regions[0] ?? null;
  const base = useMemo(() => {
    if (!run) return null;
    if (baseChoice === "auto-good") return { side: "good" as const, index: run.base_good_index };
    if (baseChoice === "auto-bad") return { side: "bad" as const, index: run.base_bad_index };
    const [side, index] = baseChoice.split(":");
    const parsed = Number(index);
    if (!Number.isInteger(parsed)) return null;
    if (side === "good") return { side: "good" as const, index: parsed };
    if (side === "bad") return { side: "bad" as const, index: parsed };
    return null;
  }, [baseChoice, run]);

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
      const result = await window.cimHost.chooseFile();
      if (result.canceled) return;
      const paths = result.paths?.length ? result.paths : result.path ? [result.path] : [];
      if (!paths.length) throw new Error("Native host 沒有回傳資料夾路徑。");
      if (side === "good") setGoodFolders((current) => [...new Set([...current, ...paths])]);
      else setBadFolders((current) => [...new Set([...current, ...paths])]);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "無法選擇本機資料夾。"); }
  }

  async function chooseOutputFolder() {
    setExportFeedback(null);
    if (!window.cimHost?.chooseFile) { document.getElementById("groupdiff-output-folder")?.focus(); return; }
    try {
      const result = await window.cimHost.chooseFile();
      if (result.canceled) return;
      const path = result.paths?.[0] || result.path || "";
      if (!path) throw new Error("Native host 沒有回傳輸出資料夾。");
      setOutputDir(path);
    } catch (reason) { setExportFeedback({ message: reason instanceof Error ? reason.message : "無法選擇輸出資料夾。", complete: false }); }
  }

  async function runAnalysis() {
    const good = [...goodFolders];
    const bad = [...badFolders];
    if (goodDraft.trim() && !good.includes(goodDraft.trim())) good.push(goodDraft.trim());
    if (badDraft.trim() && !bad.includes(badDraft.trim())) bad.push(badDraft.trim());
    if (!good.length || !bad.length) { setError("Good 與 Bad 各至少選擇一個資料夾。"); return; }
    if (!modelId) { setError("請安裝可用的 DINOv2 模型後再分析。"); return; }
    setError(""); setExportFeedback(null); setRun(null); setPca(null); setBusy(true); setJob(null);
    const signature = JSON.stringify({ goodFolders: good, badFolders: bad, goodDraft: "", badDraft: "", modelId, nPerm, alpha, topK, seed });
    try {
      const created = await api.createGroupDiffJob({ good_dirs: good, bad_dirs: bad, model_id: modelId, n_perm: nPerm, alpha, top_k: topK, seed });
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
      setRun(result); setRunSignature(signature); setRegionRank(result.regions[0]?.rank ?? 1);
      setBaseChoice("auto-bad");
    } catch (reason) { setError(reason instanceof Error ? reason.message : "群組差異分析失敗。"); }
    finally { setBusy(false); }
  }

  async function exportReport() {
    if (!run || !outputDir.trim()) return;
    setExportFeedback(null); setExportBusy(true);
    try {
      const result = await api.exportGroupDiff(run.run_id, outputDir.trim());
      setExportFeedback({ message: `已匯出 ${result.count} 個檔案：${result.files.join("、")} → ${outputDir.trim()}`, complete: true });
    } catch (reason) { setExportFeedback({ message: reason instanceof Error ? reason.message : "匯出差異分析報告失敗。", complete: false }); }
    finally { setExportBusy(false); }
  }

  return (
    <div className="compare-workspace groupdiff-workspace">
      <aside className="compare-controls">
        <h1>Good／Bad 差異探索</h1>
        <p className="intro">比對相同位置的特徵，找出兩群影像的穩定差異。請使用大致對齊的影像。</p>
        <FolderList side="good" title="Good（良品）" folders={goodFolders} draft={goodDraft} setDraft={setGoodDraft}
          add={() => addFolder("good")} remove={(path) => setGoodFolders((current) => current.filter((item) => item !== path))} choose={() => void chooseFolder("good")} disabled={busy} />
        <FolderList side="bad" title="Bad（不良品）" folders={badFolders} draft={badDraft} setDraft={setBadDraft}
          add={() => addFolder("bad")} remove={(path) => setBadFolders((current) => current.filter((item) => item !== path))} choose={() => void chooseFolder("bad")} disabled={busy} />

        <section className="compare-config groupdiff-config">
          <div className="section-heading"><h2>分析設定</h2></div>
          <label className="field-label" htmlFor="groupdiff-model">特徵模型</label>
          <select id="groupdiff-model" aria-label="特徵模型" value={modelId} onChange={(event) => setModelId(event.target.value)} disabled={busy || loadingModels}>
            {dinoModels.map((model) => <option key={model.model_id} value={model.model_id}>{model.name}</option>)}
          </select>
          {!loadingModels && !dinoModels.length && <div className="model-empty">請先安裝 DINOv2 模型以進行 patch 差異分析。</div>}
          <details className="groupdiff-advanced comparison-disclosure"><summary>進階統計參數</summary>
            <label className="field-label" htmlFor="groupdiff-top-k">Top-K 差異區域</label>
            <input id="groupdiff-top-k" aria-label="Top-K 差異區域" type="number" min="1" max="10" value={topK} onChange={(event) => setTopK(Math.max(1, Math.min(10, Number(event.target.value) || 1)))} disabled={busy} />
            <label className="field-label" htmlFor="groupdiff-permutations">隨機重分組次數（null 校準）</label>
            <select id="groupdiff-permutations" aria-label="隨機重分組次數" value={nPerm} onChange={(event) => setNPerm(Number(event.target.value) as 100 | 200 | 500)} disabled={busy}>
              {[100, 200, 500].map((count) => <option key={count} value={count}>{count}</option>)}
            </select>
            <label className="field-label" htmlFor="groupdiff-alpha">顯著水準 α</label>
            <select id="groupdiff-alpha" aria-label="顯著水準" value={alpha} onChange={(event) => setAlpha(Number(event.target.value) as 0.01 | 0.05 | 0.1)} disabled={busy}>
              {[0.01, 0.05, 0.1].map((value) => <option key={value} value={value}>{value.toFixed(2)}</option>)}
            </select>
            <label className="field-label" htmlFor="groupdiff-seed">Random seed</label>
            <input id="groupdiff-seed" aria-label="Random seed" type="number" min="0" max="9999" value={seed} onChange={(event) => setSeed(Math.max(0, Math.min(9999, Number(event.target.value) || 0)))} disabled={busy} />
          </details>
        </section>

        {error && <div className="alert alert-error" role="alert">{error}</div>}
        <button className="run-button" type="button" data-testid="groupdiff-run" onClick={() => void runAnalysis()}
          disabled={busy || Boolean(runRequirement)} aria-describedby={runRequirement ? "groupdiff-run-requirement" : undefined}>
          {busy ? "正在分析差異…" : "分析差異"}
        </button>
        {runRequirement && !busy && <p id="groupdiff-run-requirement" className="field-note">{runRequirement}</p>}
      </aside>

      <main className="compare-results groupdiff-results">
        <div className="results-header"><div>
          <h2>{run ? "差異分析結果" : "開始 Good／Bad 群組分析"}</h2>
          <p>{run ? models.find((model) => model.model_id === run.meta.model)?.name || run.meta.model : "找出良品與不良品反覆出現差異的位置。"}</p></div>
        </div>
        {busy && <div className="progress-card" data-testid="groupdiff-job-status" role="status">
          <div className="progress-row"><span>{job?.message || "準備差異分析"}</span><strong>{Math.round(job?.percent || 0)}%</strong></div>
          <div className="progress-track"><div className="progress-fill" style={{ width: Math.max(3, job?.percent || 0) + "%" }} /></div>
        </div>}
        {!busy && job?.state === "completed" && <div className="completion-label" data-testid="groupdiff-job-status">✓ 分析完成</div>}
        {stale && <div className="alert alert-warning" role="status">設定已變更；下方仍是上次分析結果，請重新執行以套用新設定。</div>}

        {run ? <>
          <section className={`groupdiff-verdict comparison-evidence ${run.verdict ? "groupdiff-verdict-found" : "groupdiff-verdict-null"}`} data-testid="groupdiff-verdict" role="status">
            <h3>{run.verdict ? "兩群存在穩定的局部差異" : "未發現穩定差異"}</h3>
            <p>{run.verdict ? "可從熱圖和區域對照找出製程線索。" : "這次分析沒有足夠的統計證據區分兩群的局部特徵。熱圖僅供參考。"}</p>
            <dl className="groupdiff-run-metrics">
              <div><dt>Good 樣本</dt><dd>{run.n_good.toLocaleString()} 張</dd></div>
              <div><dt>Bad 樣本</dt><dd>{run.n_bad.toLocaleString()} 張</dd></div>
              <div><dt>整體顯著性</dt><dd>p={run.p_global.toFixed(4)}</dd></div>
              <div><dt>顯著水準</dt><dd>α={run.meta.alpha.toFixed(2)}</dd></div>
            </dl>
          </section>
          {run.warn_msgs.map((warning) => <div className="alert alert-warning" role="status" key={warning}>⚠ {warning}</div>)}
          <details className="groupdiff-heat-card" data-testid="groupdiff-heatmap-details" open={run.verdict}>
            <summary>{run.verdict ? "差異熱圖" : "仍要看熱圖（統計未達顯著，僅供參考）"}</summary>
            <div className="groupdiff-heat-controls">
              <label>熱圖底圖<select aria-label="熱圖底圖" value={baseChoice} onChange={(event) => setBaseChoice(event.target.value)}>
                <option value="auto-bad">自動 Bad 代表圖</option><option value="auto-good">自動 Good 代表圖</option>
                {run.bases_bad.map((name, index) => <option key={`b-${index}`} value={`bad:${index}`}>Bad｜{name}</option>)}
                {run.bases_good.map((name, index) => <option key={`g-${index}`} value={`good:${index}`}>Good｜{name}</option>)}
              </select></label>
              <label>熱力圖濃度 {overlayAlpha.toFixed(2)}<input aria-label="熱力圖濃度" type="range" min="0" max="1" step="0.05" value={overlayAlpha} onChange={(event) => setOverlayAlpha(Number(event.target.value))} /></label>
              <label>顯示寬度 {displayWidth}px<input aria-label="顯示寬度" type="range" min="320" max="1200" step="20" value={displayWidth} onChange={(event) => setDisplayWidth(Number(event.target.value))} /></label>
            </div>
            {base && <div className="groupdiff-heat-images" style={{ "--groupdiff-width": `${displayWidth}px` } as CSSProperties}>
              <figure><img src={api.groupDiffBaseUrl(run.run_id, base.side, base.index, false, overlayAlpha)} alt={`${base.side} 原始底圖`} />
                <figcaption>原圖：{(base.side === "good" ? run.bases_good : run.bases_bad)[base.index]}</figcaption></figure>
              <figure><img data-testid="groupdiff-heatmap" src={api.groupDiffBaseUrl(run.run_id, base.side, base.index, true, overlayAlpha)} alt="群組 patch 差異熱圖" />
                <figcaption>越紅，表示兩群在該位置的系統性差異越大。底圖用來定位，顏色反映整組 Good 與 Bad 的差異。</figcaption></figure>
            </div>}
          </details>
          {selectedRegion ? <section className="drift-card groupdiff-region-card" data-testid="groupdiff-top-region">
            <div className="section-heading"><h2>差異最大的區域</h2></div>
            <label className="field-label" htmlFor="groupdiff-region">選擇區域</label>
            <select id="groupdiff-region" aria-label="選擇差異區域" value={selectedRegion.rank} onChange={(event) => setRegionRank(Number(event.target.value))}>
              {run.regions.map((region) => <option key={region.rank} value={region.rank}>第 {region.rank} 名 · z={region.peak_z.toFixed(2)} · Bad {region.pct}%</option>)}
            </select>
            <p className="comparison-chart-caption"><strong>{selectedRegion.text}</strong>（峰值 z={selectedRegion.peak_z.toFixed(2)}，顯著門檻 {run.threshold_z.toFixed(2)}；穩定度 {selectedRegion.pct}%）。紅框標出差異區域。</p>
            <div className="groupdiff-region-grid"><RegionGallery runId={run.run_id} region={selectedRegion} side="good" /><RegionGallery runId={run.run_id} region={selectedRegion} side="bad" /></div>
          </section> : run.verdict && <div className="alert alert-info">統計顯著，但沒有連通區域超過門檻。可查看上方熱圖。</div>}
          <details className="groupdiff-pca-card"><summary>整體旁證（PCA，非監督）</summary>
            {pca ? <GroupPca pca={pca} /> : <p className="field-note" role="status">{loadingPca ? "正在計算 PCA 旁證…" : "目前無法繪製 PCA 旁證。"}</p>}
          </details>
          <section className="drift-card groupdiff-export-card">
            <div className="section-heading"><h2>匯出差異報告</h2></div>
            <div className="groupdiff-export-row"><input id="groupdiff-output-folder" aria-label="報告輸出資料夾" value={outputDir} onChange={(event) => setOutputDir(event.target.value)} placeholder="選擇另一個輸出資料夾" />
              <button type="button" className="host-picker" onClick={() => void chooseOutputFolder()}>瀏覽</button>
              <button type="button" className="secondary-action" onClick={() => void exportReport()} disabled={exportBusy || !outputDir.trim()}>{exportBusy ? "匯出中…" : "匯出報告"}</button>
            </div>
            <p className="field-note">匯出熱圖、Top 區域 CSV、Good／Bad 對照圖及統計摘要。輸出路徑不能位於來源資料夾內。</p>
            {exportFeedback && <p className={`alert ${exportFeedback.complete ? "alert-info" : "alert-error"}`} role={exportFeedback.complete ? "status" : "alert"}>{exportFeedback.message}</p>}
          </section>
        </> : !busy && <section className="comparison-start" aria-labelledby="groupdiff-start-title">
          <h3 id="groupdiff-start-title">準備兩組對齊影像</h3>
          <p>選擇同一拍攝站點、相近角度與比例的影像。每組至少選一個資料夾。</p>
          <dl className="comparison-start-options">
            <div><dt>Good（良品）</dt><dd>可代表正常狀態的一組影像。</dd></div>
            <div><dt>Bad（不良品）</dt><dd>要與正常組比較的一組影像。</dd></div>
          </dl>
          <button type="button" className="comparison-primary-action" onClick={() => {
            if (!effectiveGoodFolders.length) void chooseFolder("good");
            else if (!effectiveBadFolders.length) void chooseFolder("bad");
            else document.getElementById("groupdiff-model")?.focus();
          }}>{!effectiveGoodFolders.length ? "設定 Good 資料夾" : !effectiveBadFolders.length ? "設定 Bad 資料夾" : "檢查模型設定"}</button>
        </section>}
      </main>
    </div>
  );
}

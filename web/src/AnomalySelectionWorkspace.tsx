import { useEffect, useState, type CSSProperties, type FormEvent, type ReactNode } from "react";
import {
  api,
  type AnomalyBatch,
  type AnomalyModel,
  type AnomalyMonitor,
  type AnomalyMonitorDecision,
  type AnomalyMonitorLocation,
  type AnomalyReferenceInput,
  type AnomalyRun,
  type AnomalySelectionObjective,
} from "./api";
import { useUiLanguage } from "./UiLanguage";
import AnomalyReferencePicker from "./AnomalyReferencePicker";
import { LocalFolderInput } from "./AnomalyFolderFields";

type Props = {
  model: AnomalyModel | null;
  targets: string[];
  run: AnomalyRun | null;
  disabled: boolean;
  onCurationCountChange: (count: number) => void;
  onModelSaved: () => Promise<void>;
  afterBatch?: ReactNode;
};

type SelectionSettings = {
  objective: AnomalySelectionObjective;
  k: number;
  reference: AnomalyReferenceInput | null;
};

const defaultSettings: SelectionSettings = { objective: "novelty", k: 100, reference: null };

function SelectionControls({ settings, changeSettings, model, run, disabled, monitoring = false }: {
  settings: SelectionSettings;
  changeSettings: (settings: SelectionSettings) => void;
  model: AnomalyModel | null;
  run: AnomalyRun | null;
  disabled: boolean;
  monitoring?: boolean;
}) {
  const { t } = useUiLanguage();
  const objectives: Array<{ value: AnomalySelectionObjective; label: string }> = [
    { value: "novelty", label: t("Find novel anomalies", "抓沒看過的異常") },
    { value: "uncertain", label: t("Anomaly and class uncertainty", "又異常又難分種類") },
    { value: "confusion", label: t("Class confusion", "最難分辨是哪一種") },
    { value: "similar", label: t("Find similar objects", "找同款物件") },
  ];
  return <>
    <fieldset className="anomaly-selection-objective">
      <legend>{monitoring ? t("Monitor selection objective", "監看選樣目標") : t("Selection objective", "選樣目標")}</legend>
      <div role="group" aria-label={monitoring ? t("Monitor selection objective", "監看選樣目標") : t("Selection objective", "選樣目標")}>
        {objectives.map(({ value, label }) => <button key={value} type="button" aria-pressed={settings.objective === value} disabled={disabled}
          onClick={() => changeSettings({ ...settings, objective: value })}>{label}</button>)}
      </div>
    </fieldset>
    <label className="anomaly-selection-count">{monitoring ? t("Candidates per monitor scan", "每次監看保留候選數") : t("Keep top candidates", "保留候選數")} · {settings.k}
      <input type="range" min={10} max={500} step={10} value={Number.isFinite(settings.k) ? settings.k : 100}
        disabled={disabled} onChange={(event) => changeSettings({ ...settings, k: event.target.valueAsNumber })} />
    </label>
    {settings.objective === "novelty" && <p>{t("Ranks candidates by anomaly score.", "依純異常分數排序候選。")}</p>}
    {settings.objective === "uncertain" && <p>{t("A resumable scan uses model uncertainty to approximate class ambiguity.", "可續跑的批次掃描會用模型不確定度近似類別難判程度。")}</p>}
    {settings.objective === "similar" && <AnomalyReferencePicker modelId={model?.training_available ? model.model_id : undefined}
      runId={run?.run_id} value={settings.reference} onChange={(reference) => changeSettings({ ...settings, reference })} disabled={disabled} />}
    {(settings.objective === "uncertain" || settings.objective === "confusion") && !model?.summary.has_head && (
      <p role="status">{t("This objective needs a trained anomaly classification head.", "這個選樣目標需要已訓練的瑕疵分類頭。")}</p>
    )}
  </>;
}

function BatchScoreDistribution({ scores }: { scores: number[] }) {
  const { t } = useUiLanguage();
  const min = Math.min(0, ...scores);
  const max = Math.max(0, ...scores);
  const height = 120;
  const position = (score: number) => height * (max - score) / (max - min || 1);
  const baseline = position(0);
  return <figure className="anomaly-batch-distribution">
    <figcaption>{t("Anomaly score distribution for this queue", "佇列異常分數分佈")}</figcaption>
    <svg viewBox={`0 0 ${scores.length} ${height}`} preserveAspectRatio="none"
      role="img" aria-label={t("Anomaly scores in ranked order", "依排名顯示異常分數")}>
      {scores.map((score, index) => <rect key={index} width={0.75} x={index + 0.125}
        y={Math.min(baseline, position(score))} height={Math.max(0.7, Math.abs(position(score) - baseline))} />)}
    </svg>
  </figure>;
}

export default function AnomalySelectionWorkspace({ model, targets, run, disabled, onCurationCountChange, onModelSaved, afterBatch }: Props) {
  const { t } = useUiLanguage();
  const [batchSettings, setBatchSettings] = useState(defaultSettings);
  const [monitorSettings, setMonitorSettings] = useState(defaultSettings);
  const [workspaceDir, setWorkspaceDir] = useState("");
  const [batch, setBatch] = useState<AnomalyBatch | null>(null);
  const [monitorOpen, setMonitorOpen] = useState(false);
  const [monitorState, setMonitorState] = useState<{ key: string; result: AnomalyMonitor | null; error?: string } | null>(null);
  const [batchLimit, setBatchLimit] = useState(60);
  const [monitorLimit, setMonitorLimit] = useState(30);
  const [batchColumns, setBatchColumns] = useState(3);
  const [thumbnailHeight, setThumbnailHeight] = useState(200);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState("");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [scoreRange, setScoreRange] = useState<[number, number] | null>(null);

  const sources = {
    model_id: model?.model_id ?? "",
    target_folders: targets,
    folder_grant_ids: api.folderGrantIds(targets),
  };
  const folder = workspaceDir.trim();
  const location: AnomalyMonitorLocation = { ...sources, workspace_dir: folder, workspace_grant_id: api.folderGrantIds([folder])[0] };
  const monitorKey = JSON.stringify([model?.model_id, location]);
  const monitor = monitorState?.key === monitorKey ? monitorState.result : null;
  const monitorError = monitorState?.key === monitorKey ? monitorState.error : "";
  const disabledActions = busy || disabled;
  const blocked = disabledActions || !model || !targets.length;

  function validReference(reference: AnomalyReferenceInput | null) {
    return reference?.reference_index !== undefined && (
      (reference.reference_run_id && reference.reference_run_id === run?.run_id)
      || (reference.reference_model_id && reference.reference_model_id === model?.model_id && model?.training_available)
    );
  }

  function blockedSettings({ objective, k, reference }: SelectionSettings) {
    return blocked || ((objective === "uncertain" || objective === "confusion") && !model?.summary.has_head)
      || (objective === "similar" && !validReference(reference)) || !Number.isFinite(k) || k < 10 || k > 500 || k % 10 !== 0;
  }

  function options({ objective, k, reference }: SelectionSettings) {
    return { ...sources, objective, k, ...(objective === "similar" && validReference(reference) ? reference : {}) };
  }

  useEffect(() => {
    if (!monitorOpen || disabled || !model || !targets.length || monitorState?.key === monitorKey) return;
    if (folder && window.cimHost?.chooseFile && !location.workspace_grant_id) return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const { monitor: existing } = await api.openAnomalyMonitor(location, controller.signal);
        if (controller.signal.aborted) return;
        setMonitorState({ key: monitorKey, result: existing });
        if (existing) setMonitorSettings({ objective: existing.objective, k: existing.k, reference: null });
        setMonitorLimit(30);
      } catch (reason) {
        if (!controller.signal.aborted) setMonitorState({
          key: monitorKey, result: null, error: reason instanceof Error ? reason.message : t("Could not open the monitor.", "無法開啟監看工作區。"),
        });
      }
    }, 300);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [monitorOpen, monitorKey, monitorState?.key, disabled, t]);

  async function action(operation: () => Promise<void>) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await operation();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("The anomaly selection operation failed.", "瑕疵選樣操作失敗。"));
    } finally {
      setBusy(false);
      setProgress("");
    }
  }

  async function awaitSelection(jobId: string) {
    let job = await api.anomalySelectionJob(jobId);
    while (job.state === "queued" || job.state === "running") {
      setProgress(job.message);
      await new Promise((resolve) => window.setTimeout(resolve, 400));
      job = await api.anomalySelectionJob(jobId);
    }
    if (job.state !== "completed" || !job.result) throw new Error(job.error?.message || job.message);
    return job.result;
  }

  function startBatch() {
    void action(async () => {
      const started = await api.createAnomalyBatch({ ...options(batchSettings), resume: true });
      const result = await awaitSelection(started.job_id);
      if (!("batch_id" in result)) throw new Error(t("Missing batch result.", "未取得分批掃描結果。"));
      setBatch(result);
      setScoreRange(null);
      setBatchLimit(60);
      await onModelSaved();
    });
  }

  function startMonitor(event: FormEvent) {
    event.preventDefault();
    void action(async () => {
      const result = await api.initializeAnomalyMonitor({ ...options(monitorSettings), ...location });
      setMonitorState({ key: monitorKey, result });
      setMonitorLimit(30);
      await onModelSaved();
    });
  }

  function refreshMonitor() {
    void action(async () => {
      let existing = monitor ?? (await api.openAnomalyMonitor(location)).monitor;
      if (!existing) {
        existing = await api.initializeAnomalyMonitor({ ...options(monitorSettings), ...location });
        await onModelSaved();
      } else if (!monitor) {
        setMonitorSettings({ objective: existing.objective, k: existing.k, reference: null });
      }
      setMonitorState({ key: monitorKey, result: existing });
      const started = await api.scanAnomalyMonitor(existing.workspace_id);
      const result = await awaitSelection(started.job_id);
      if (!("workspace_id" in result)) throw new Error(t("Missing monitor result.", "未取得監看結果。"));
      setMonitorState({ key: monitorKey, result });
      setNotice(t("Monitor scan complete.", "監看掃描完成。"));
    });
  }

  function labelMonitor(itemId: string, decision: AnomalyMonitorDecision) {
    if (!monitor) return;
    void action(async () => {
      const result = await api.labelAnomalyMonitor(monitor.workspace_id, itemId, decision);
      setMonitorState({ key: monitorKey, result });
    });
  }

  const batchScores = batch?.candidates.map((item) => item.score) ?? [];
  const scoreMin = batchScores.length ? Math.min(...batchScores) : 0;
  const scoreMax = batchScores.length ? Math.max(...batchScores) : 0;
  const selectedScoreRange = scoreRange ?? [scoreMin, scoreMax];
  const candidates = batch?.candidates.filter((item) => batch.objective !== "novelty"
    || (item.score >= selectedScoreRange[0] && item.score <= selectedScoreRange[1])) ?? [];
  const monitorDecisions = { good: t("Normal", "正常"), defect: t("Defect", "瑕疵"), skip: t("Skip", "略過") };

  return <section className="anomaly-card" data-testid="anomaly-selection-workspace">
    <h2>{t("Scan and select candidates", "掃描選樣與監看")}</h2>
    <p>{t("Batch scans can resume from the last saved point. Monitoring keeps a queue for review.", "分批掃描中斷後可接續上次進度。監看會將新影像加入待確認清單。")}</p>
    <SelectionControls settings={batchSettings} changeSettings={setBatchSettings} model={model} run={run} disabled={disabledActions} />
    <div className="anomaly-persist-controls">
      <button type="button" className="run-button" data-testid="anomaly-batch-start" disabled={blockedSettings(batchSettings)} onClick={startBatch}>{t("Start batch scan", "開始分批掃描")}</button>
      <button type="button" className="secondary-action" data-testid="anomaly-batch-resume" disabled={blockedSettings(batchSettings)} onClick={startBatch}>{t("Resume last scan", "繼續上次掃描")}</button>
    </div>
    {progress && <p role="status">{progress}</p>}
    {notice && <p role="status">{notice}</p>}
    {error && <p role="alert">{error}</p>}
    {batch && <details open>
      <summary>{t("Batch candidates", "分批掃描候選")} · {batch.objects_scored} {t("objects scored", "個物件已評分")} · {batch.images_processed}/{batch.images_total} {t("images", "張影像")}</summary>
      {batch.diversity_applied && <p>{t("Diversity ranking applied", "已套用多樣性排序")}</p>}
      {batch.skipped_count > 0 && <p>{batch.skipped_count} {t("unreadable images skipped", "張無法讀取的影像已略過")}</p>}
      <p data-testid="anomaly-batch-filter-count">{t(`Showing ${candidates.length} of ${batch.candidates.length} candidates`, `符合篩選 ${candidates.length}／${batch.candidates.length} 個候選`)}</p>
      {batch.objective === "novelty" && batchScores.length > 0 && <>
        {scoreMax > scoreMin && <fieldset className="anomaly-score-range" data-testid="anomaly-batch-score-range">
          <legend>{t("Filter: anomaly score range [low–high]", "篩選：異常分數範圍［低–高］")}</legend>
          <output>{selectedScoreRange[0].toFixed(2)}–{selectedScoreRange[1].toFixed(2)}</output>
          <div className="anomaly-dual-range" role="group" aria-label={t("Anomaly score range", "異常分數範圍")}
            style={{ "--range-start": `${(selectedScoreRange[0] - scoreMin) / (scoreMax - scoreMin) * 100}%`,
              "--range-end": `${(selectedScoreRange[1] - scoreMin) / (scoreMax - scoreMin) * 100}%` } as CSSProperties}>
            <div className="anomaly-dual-range-track" aria-hidden="true" />
            <input className="anomaly-dual-range-low" type="range" min={scoreMin} max={selectedScoreRange[1]} step="0.01" value={selectedScoreRange[0]}
              aria-label={t("Minimum anomaly score", "異常分數下限")}
              onChange={(event) => setScoreRange([event.currentTarget.valueAsNumber, selectedScoreRange[1]])} />
            <input className="anomaly-dual-range-high" type="range" min={selectedScoreRange[0]} max={scoreMax} step="0.01" value={selectedScoreRange[1]}
              aria-label={t("Maximum anomaly score", "異常分數上限")}
              onChange={(event) => setScoreRange([selectedScoreRange[0], event.currentTarget.valueAsNumber])} />
          </div>
          <div className="anomaly-dual-range-labels"><span>{scoreMin.toFixed(2)}</span><span>{scoreMax.toFixed(2)}</span></div>
        </fieldset>}
        {candidates.length > 0 && <BatchScoreDistribution scores={candidates.map((item) => item.score)} />}
      </>}
      {candidates.length > 0 ? <div className="anomaly-persist-controls">
        <label>{t("Images per row", "每列張數")} · {batchColumns}<input type="range" min={2} max={6} value={batchColumns}
          onChange={(event) => setBatchColumns(event.target.valueAsNumber)} /></label>
        <label>{t("Thumbnail height", "縮圖高度")} · {thumbnailHeight} px<input type="range" min={120} max={400} step={10} value={thumbnailHeight}
          onChange={(event) => setThumbnailHeight(event.target.valueAsNumber)} /></label>
      </div> : <p>{batch.candidates.length ? t("No candidates match the score range.", "此分數區間沒有候選，請放寬篩選範圍。") : t("The batch queue is empty.", "這次掃描沒有找到候選。")}</p>}
      <div className="anomaly-selection-grid" style={{ "--selection-cols": batchColumns, "--selection-thumb-height": `${thumbnailHeight}px` } as CSSProperties}>
        {candidates.slice(0, batchLimit).map((item) => <article key={item.item_id} className="anomaly-object" data-testid="anomaly-batch-candidate">
        <img className="anomaly-object-preview" loading="lazy" src={api.anomalyBatchPreviewUrl(batch.batch_id, item.index)} alt={item.filename} />
        <div><strong>{item.filename}</strong><p>{item.label} · {item.score.toFixed(3)} · {item.reason}</p></div>
      </article>)}</div>
      {batchLimit < candidates.length && <button type="button" className="secondary-action" onClick={() => setBatchLimit((value) => value + 60)}>{t("More candidates", "載入更多候選")}</button>}
      <button type="button" className="secondary-action anomaly-batch-add" disabled={disabledActions || !candidates.length} onClick={() => void action(async () => {
        const result = await api.queueAnomalyBatch(batch.batch_id, candidates.map(({ index }) => index));
        onCurationCountChange(result.total);
        setNotice(t(`Added ${result.added} original images to Curation.`, `已將 ${result.added} 張原圖加入策展清單。`));
      })}>{t(`Add ${candidates.length} candidates to Curation`, `將 ${candidates.length} 個候選加入策展`)}</button>
    </details>}
    {afterBatch}
    <details onToggle={(event) => setMonitorOpen(event.currentTarget.open)} data-testid="anomaly-monitor">
      <summary>{t("Monitor new images", "監看新影像")}</summary>
      <SelectionControls settings={monitorSettings} changeSettings={setMonitorSettings} model={model} run={run} disabled={disabledActions} monitoring />
      <form className="anomaly-persist-controls" onSubmit={startMonitor}>
        <label>{t("Monitor workspace folder", "監看工作區資料夾")}
          <LocalFolderInput value={workspaceDir} disabled={disabledActions} onChangeValue={setWorkspaceDir}
            placeholder={t("Default: application cache / al_watch", "預設：本機快取 / al_watch")} />
        </label>
        {window.cimHost?.chooseFile && <button type="button" className="secondary-action" disabled={disabledActions} onClick={() => void action(async () => {
          const folders = await api.chooseNativeFolders();
          if (!folders.length) return;
          if (folders.length !== 1) throw new Error(t("Choose one workspace folder.", "請選一個監看工作區資料夾。"));
          setWorkspaceDir(folders[0]);
        })}>{t("Choose workspace folder", "選擇工作區資料夾")}</button>}
        <button type="submit" className="secondary-action" disabled={blockedSettings(monitorSettings) || !!monitor?.locked}>{t("Initialize monitor", "初始化監看")}</button>
        <button type="button" className="run-button" disabled={blocked || !!monitor?.locked || (!monitor && blockedSettings(monitorSettings))} onClick={refreshMonitor}>{t("Scan now", "立即掃描一次")}</button>
        {(monitor || monitorError) && <button type="button" className="secondary-action" disabled={blocked} onClick={() => setMonitorState(null)}>
          {t("Reload workspace", "重新讀取工作區")}
        </button>}
      </form>
      {monitorError && <p role="alert">{monitorError}</p>}
      {!monitor && !monitorError && <p>{t("The workspace has not been initialized. Scan now will initialize it.", "尚未初始化監看工作區，立即掃描會先自動初始化。")}</p>}
      {monitor && <>
        {monitor.locked && <p role="status">{t("The workspace is already being scanned.", "監看工作區正在掃描。")}</p>}
        {monitor.last_run ? <p data-testid="anomaly-monitor-last-run">{t(
          `Last scan ${monitor.last_run.run_id} · ${monitor.last_run.new} new · ${monitor.last_run.objects_scored} scored · ${monitor.last_run.queue_len} queued`,
          `上次掃描 ${monitor.last_run.run_id} · 新增 ${monitor.last_run.new} 張 · 評分 ${monitor.last_run.objects_scored} 個 · 佇列 ${monitor.last_run.queue_len} 個`,
        )}</p> : <p>{t("The monitor is initialized and has not been scanned yet.", "已初始化監看，尚未掃描。")}</p>}
        <a href={api.anomalyMonitorProfileUrl(monitor.workspace_id)} download>{t("Export monitor profile", "匯出監看設定")}</a>
        <h3>{t("Review queue", "待確認清單")} · {monitor.items.length}</h3>
        {monitor.items.length > 0 && <p>{t("Normal and defect decisions leave the queue at the next scan. Skipped candidates remain for later review.", "正常與瑕疵會在下次掃描時移出佇列，略過的候選會保留供日後覆核。")}</p>}
        {!monitor.items.length && <p>{t("No candidates are waiting for review.", "目前沒有待覆核候選。")}</p>}
        <div className="anomaly-selection-grid">{monitor.items.slice(0, monitorLimit).map((item) => <article key={item.item_id} className="anomaly-object" data-testid="anomaly-monitor-candidate">
          <img className="anomaly-object-preview" loading="lazy" src={api.anomalyMonitorPreviewUrl(monitor.workspace_id, item.index)} alt={item.filename} />
          <div><strong>{item.filename}</strong><p>{item.score.toFixed(3)} · {item.reason}</p>
            {(["good", "defect", "skip"] as const).map((decision) => <button key={decision} type="button" className="secondary-action" disabled={disabledActions} aria-pressed={item.human_decision === decision} onClick={() => labelMonitor(item.item_id, decision)}>{monitorDecisions[decision]}</button>)}
          </div>
        </article>)}</div>
        {monitorLimit < monitor.items.length && <button type="button" className="secondary-action" onClick={() => setMonitorLimit((value) => value + 30)}>{t("More candidates", "載入更多候選")}</button>}
      </>}
    </details>
  </section>;
}

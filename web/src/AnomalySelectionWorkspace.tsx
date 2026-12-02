import { useState, type FormEvent } from "react";
import {
  api,
  type AnomalyBatch,
  type AnomalyModel,
  type AnomalyMonitor,
  type AnomalyMonitorDecision,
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
};

export default function AnomalySelectionWorkspace({ model, targets, run, disabled, onCurationCountChange, onModelSaved }: Props) {
  const { t } = useUiLanguage();
  const [objective, setObjective] = useState<AnomalySelectionObjective>("novelty");
  const [k, setK] = useState(100);
  const [reference, setReference] = useState<AnomalyReferenceInput | null>(null);
  const [workspaceDir, setWorkspaceDir] = useState("");
  const [batch, setBatch] = useState<AnomalyBatch | null>(null);
  const [monitor, setMonitor] = useState<AnomalyMonitor | null>(null);
  const [batchLimit, setBatchLimit] = useState(60);
  const [monitorLimit, setMonitorLimit] = useState(30);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState("");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [scoreMin, setScoreMin] = useState("");
  const [scoreMax, setScoreMax] = useState("");

  const validReference = reference?.reference_index !== undefined && (
    (reference.reference_run_id && reference.reference_run_id === run?.run_id)
    || (reference.reference_model_id && reference.reference_model_id === model?.model_id && model?.training_available)
  );
  const options = {
    target_folders: targets,
    folder_grant_ids: api.folderGrantIds(targets),
    objective,
    k,
    ...(validReference ? reference : {}),
  };
  const requiresHead = objective === "uncertain" || objective === "confusion";
  const blocked = disabled || busy || !model || !targets.length || (requiresHead && !model.summary.has_head)
    || (objective === "similar" && !validReference);
  const disabledActions = busy || disabled;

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

  function startBatch(resume: boolean) {
    void action(async () => {
      const started = await api.createAnomalyBatch({ ...options, resume });
      const result = await awaitSelection(started.job_id);
      if (!("batch_id" in result)) throw new Error(t("Missing batch result.", "未取得分批掃描結果。"));
      setBatch(result);
      setScoreMin("");
      setScoreMax("");
      setBatchLimit(60);
      await onModelSaved();
    });
  }

  function startMonitor(event: FormEvent) {
    event.preventDefault();
    void action(async () => {
      const folder = workspaceDir.trim();
      setMonitor(await api.initializeAnomalyMonitor({ ...options, workspace_dir: folder, workspace_grant_id: api.folderGrantIds([folder])[0] }));
      setMonitorLimit(30);
      await onModelSaved();
    });
  }

  function refreshMonitor() {
    if (!monitor) return;
    void action(async () => {
      const started = await api.scanAnomalyMonitor(monitor.workspace_id);
      const result = await awaitSelection(started.job_id);
      if (!("workspace_id" in result)) throw new Error(t("Missing monitor result.", "未取得監看結果。"));
      setMonitor(result);
    });
  }

  function labelMonitor(itemId: string, decision: AnomalyMonitorDecision) {
    if (!monitor) return;
    void action(async () => setMonitor(await api.labelAnomalyMonitor(monitor.workspace_id, itemId, decision)));
  }

  const candidates = batch?.candidates.filter((item) => batch.objective !== "novelty"
    || ((scoreMin === "" || item.score >= Number(scoreMin)) && (scoreMax === "" || item.score <= Number(scoreMax)))) ?? [];
  const monitorDecisions = { good: t("Normal", "正常"), defect: t("Defect", "瑕疵"), skip: t("Skip", "略過") };

  return <section className="anomaly-card" data-testid="anomaly-selection-workspace">
    <h2>{t("Scan and select candidates", "掃描選樣與監看")}</h2>
    <p>{t("Batch scans can resume from the last saved point. Monitoring keeps a queue for review.", "分批掃描中斷後可接續上次進度。監看會將新影像加入待確認清單。")}</p>
    <div className="anomaly-persist-controls">
      <label>{t("Selection objective", "選樣目標")}<select value={objective} disabled={disabledActions} onChange={(event) => setObjective(event.target.value as AnomalySelectionObjective)}>
        <option value="novelty">{t("Find novel anomalies", "抓沒看過的異常")}</option>
        <option value="uncertain">{t("Anomaly and class uncertainty", "又異常又難分種類")}</option>
        <option value="confusion">{t("Class confusion", "最難分辨是哪一種")}</option>
        <option value="similar">{t("Find similar objects", "找同款物件")}</option>
      </select></label>
      <label>{t("Keep top candidates", "保留候選數")} <input type="number" min={10} max={500} step={10} value={k} disabled={disabledActions} onChange={(event) => setK(event.target.valueAsNumber)} /></label>
    </div>
    {objective === "similar" && <AnomalyReferencePicker modelId={model?.training_available ? model.model_id : undefined}
      runId={run?.run_id} value={reference} onChange={setReference} disabled={disabledActions} />}
    {requiresHead && !model?.summary.has_head && <p role="status">{t("This objective needs a trained anomaly classification head.", "這個選樣目標需要已訓練的瑕疵分類頭。")}</p>}
    <div className="anomaly-persist-controls">
      <button type="button" className="run-button" data-testid="anomaly-batch-start" disabled={blocked || !Number.isFinite(k) || k < 10 || k > 500 || k % 10 !== 0} onClick={() => startBatch(false)}>{t("Start batch scan", "開始分批掃描")}</button>
      <button type="button" className="secondary-action" data-testid="anomaly-batch-resume" disabled={blocked || !Number.isFinite(k) || k < 10 || k > 500 || k % 10 !== 0} onClick={() => startBatch(true)}>{t("Resume last scan", "繼續上次掃描")}</button>
    </div>
    {progress && <p role="status">{progress}</p>}
    {notice && <p role="status">{notice}</p>}
    {error && <p role="alert">{error}</p>}
    {batch && <details open>
      <summary>{t("Batch candidates", "分批掃描候選")} · {batch.objects_scored} {t("objects scored", "個物件已評分")} · {batch.images_processed}/{batch.images_total} {t("images", "張影像")}</summary>
      {batch.skipped_count > 0 && <p>{batch.skipped_count} {t("unreadable images skipped", "張無法讀取的影像已略過")}</p>}
      {batch.objective === "novelty" && <div className="anomaly-persist-controls">
        <label>{t("Minimum anomaly score", "最低異常分數")}<input type="number" step="0.01" value={scoreMin} onChange={(event) => setScoreMin(event.target.value)} /></label>
        <label>{t("Maximum anomaly score", "最高異常分數")}<input type="number" step="0.01" value={scoreMax} onChange={(event) => setScoreMax(event.target.value)} /></label>
      </div>}
      <button type="button" className="secondary-action" disabled={disabledActions || !candidates.length} onClick={() => void action(async () => {
        const result = await api.queueAnomalyBatch(batch.batch_id, candidates.map(({ index }) => index));
        onCurationCountChange(result.total);
        setNotice(t(`Added ${result.added} original images to Curation.`, `已將 ${result.added} 張原圖加入策展清單。`));
      })}>{t(`Add ${candidates.length} candidates to Curation`, `將 ${candidates.length} 個候選加入策展`)}</button>
      <div className="anomaly-object-list">{candidates.slice(0, batchLimit).map((item) => <article key={item.item_id} className="anomaly-object">
        <img className="anomaly-object-preview" loading="lazy" src={api.anomalyBatchPreviewUrl(batch.batch_id, item.index)} alt={item.filename} />
        <div><strong>{item.filename}</strong><p>{item.label} · {item.score.toFixed(3)} · {item.reason}</p></div>
      </article>)}</div>
      {batchLimit < candidates.length && <button type="button" className="secondary-action" onClick={() => setBatchLimit((value) => value + 60)}>{t("More candidates", "載入更多候選")}</button>}
    </details>}
    <details>
      <summary>{t("Monitor new images", "監看新影像")}</summary>
      <form className="anomaly-persist-controls" onSubmit={startMonitor}>
        <label>{t("Monitor workspace folder", "監看工作區資料夾")}<LocalFolderInput value={workspaceDir} disabled={disabledActions} onChangeValue={setWorkspaceDir} /></label>
        {window.cimHost?.chooseFile && <button type="button" className="secondary-action" disabled={disabledActions} onClick={() => void action(async () => {
          const selected = await window.cimHost?.chooseFile?.();
          if (!selected || selected.canceled) return;
          const folders = api.acceptFolderSelection(selected);
          if (folders.length !== 1) throw new Error(t("Choose one workspace folder.", "請選一個監看工作區資料夾。"));
          setWorkspaceDir(folders[0]);
        })}>{t("Choose workspace folder", "選擇工作區資料夾")}</button>}
        <button type="submit" className="run-button" disabled={blocked || !workspaceDir.trim() || !Number.isFinite(k) || k < 10 || k > 500 || k % 10 !== 0}>{t("Initialize monitor", "初始化監看")}</button>
        <button type="button" className="secondary-action" disabled={disabledActions || !monitor} onClick={refreshMonitor}>{t("Scan now", "立即掃描一次")}</button>
      </form>
      {monitor && <>
        <a href={api.anomalyMonitorProfileUrl(monitor.workspace_id)} download>{t("Export monitor profile", "匯出監看設定")}</a>
        <h3>{t("Review queue", "待確認清單")} · {monitor.items.length}</h3>
        <div className="anomaly-object-list">{monitor.items.slice(0, monitorLimit).map((item) => <article key={item.item_id} className="anomaly-object">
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

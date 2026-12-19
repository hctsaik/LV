import { useEffect, useRef, useState } from "react";
import { api, type CleanLabJob, type RunRecord } from "./api";
import { useUiLanguage } from "./UiLanguage";

// Keep only the launch handle. Re-entering the view always asks the worker for current results.
const launches = new Map<string, {runId: string; id: Promise<string>}>();
const messages: Record<string, string> = {
  NEED_CLASSES: "訓練資料須包含至少兩個類別。",
  NEED_GROUPS: "每個類別至少需要三張內容不同的原圖。同一張圖的多個框只算一張。",
  INVALID_FOLD: "無法分成三折，請為各類別增加不同的原圖。",
  EMPTY_LABEL: "請補上空白標籤，再重新分析。",
  FEATURE_SHAPE: "特徵與資料筆數不符，請重新分析。",
  INVALID_FEATURES: "特徵含有無效值或零向量，請重新分析。",
  INVALID_IDENTITY: "無法辨識原圖或紀錄，請重新分析。",
  INVALID_PROBABILITIES: "分類器輸出無效，請檢查資料後重新訓練。",
  JOB_ALREADY_RUNNING: "已有工作正在進行，請等待完成後再試。",
  CLEANLAB_STALE_SOURCE: "來源或分析已變更，請重新分析。",
  MODEL_TRAINING_FAILED: "訓練失敗，請檢查資料後重新訓練。",
};

type Props = {
  runId: string; modelId: string; records: RunRecord[]; needsObjects: boolean;
  onReview: (rankingId: string) => void;
};

export default function CleanLabTraining({runId, modelId, records, needsObjects, onReview}: Props) {
  const { t } = useUiLanguage();
  const splits = new Set(records.map(r => (r.split || "").trim().toLowerCase()));
  const train = splits.has("train") || splits.has("training");
  const unsplit = !train && splits.size === 1 && !["val","valid","validation","test","testing"].some(s => splits.has(s));
  const [useReviews, setUseReviews] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const [launch, setLaunch] = useState(() => {
    const previous = launches.get(modelId);
    return previous?.runId === runId ? previous : undefined;
  });
  const [job, setJob] = useState<CleanLabJob>();
  const [error, setError] = useState<{code?: string; message: string}>();
  const [attempt, setAttempt] = useState(0);
  const [cancel, setCancel] = useState(false);
  const busy = useRef(Boolean(launch));

  function start() {
    if (busy.current) return;
    busy.current = true;
    setError(undefined);
    setJob(undefined);
    const id = api.cleanlabCandidates(runId, modelId, 0, 1)
      .then(page => api.startCleanlabTraining(runId, modelId, page.snapshot_id, unsplit ? "confirmed_unsplit" : "train_only", useReviews))
      .then(result => result.job_id);
    const next = {runId, id};
    launches.set(modelId, next);
    setLaunch(next);
  }

  useEffect(() => {
    if (!launch) return;
    const controller = new AbortController();
    let timer: number | undefined;
    async function poll(id: string, cancelling: boolean) {
      try {
        const result = await api.cleanlabTraining(runId, id, controller.signal, cancelling);
        if (controller.signal.aborted) return;
        setJob(result);
        if (cancelling) {
          setCancel(false);
          return;
        }
        if (["queued", "running", "cancelling"].includes(result.state)) {
          timer = window.setTimeout(() => void poll(id, false), 1000);
        } else {
          busy.current = false;
          setError(result.error ?? undefined);
        }
      } catch (reason) {
        if (controller.signal.aborted) return;
        if (cancelling) {
          setCancel(false); // A completed job can win the cancellation race. Recheck its status.
        } else if ((reason as {status?: number}).status === 404) {
          setLaunch(undefined);
          setJob(undefined);
          launches.delete(modelId);
          busy.current = false;
        } else {
          setError({code: "POLL", message: "Could not check training progress."});
        }
      }
    }
    launch.id.then(id => {
      if (!controller.signal.aborted) void poll(id, cancel);
    }, reason => {
      if (controller.signal.aborted) return;
      busy.current = false;
      setLaunch(undefined);
      if (launches.get(modelId) === launch) launches.delete(modelId);
      setError({code: reason.payload?.code, message: reason.message});
    });
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [launch, attempt, cancel, runId, modelId]);

  const active = launch && (!job || ["queued", "running", "cancelling"].includes(job.state));
  const blocked = needsObjects || (!train && !unsplit);
  return <section className="cleanlab-training" data-testid="model-training">
    <h3>{t("Local model assistance", "本機模型輔助")} · {modelId}</h3>
    <p>{t("Three local folds score labels using existing image features. Only your saved decisions affect exports.",
      "使用現有影像特徵在本機進行三折訓練，分數只供人工覆核。匯出只套用已儲存的決定。")}</p>
    {needsObjects ? <p>{t("Analyze detection data in object mode.", "偵測資料請切換至物件模式重新分析。")}</p>
      : train ? <p>{t("Only training data is scored. Copies seen in other splits are excluded.",
        "僅評分訓練集，排除在其他分割中也出現的原圖。")}</p>
      : unsplit ? <label><input type="checkbox" checked={confirmed} disabled={Boolean(active)}
        onChange={event => setConfirmed(event.target.checked)} />
        {t("This dataset contains no held-out validation or test data.", "這批資料不含保留的驗證或測試資料。")}</label>
      : <p>{t("Include a train split to continue.", "請加入 train 訓練集後重新分析。")}</p>}
    {!blocked && <label><input type="checkbox" checked={useReviews} disabled={Boolean(active)}
      onChange={event => setUseReviews(event.target.checked)} />
      {t("Rescore with reviewed labels, ignoring excluded samples and hiding resolved candidates.",
        "依覆核結果重新評分，套用已改類別、略過排除樣本並隱藏已定案候選。")}</label>}
    <div role="status">
      {job?.state === "completed" && job.previous_count != null && <p>
        {t("Flags before hiding finalized items, previous → current", "隱藏已定案項目前的疑點數，上次 → 本次")} {job.previous_count} → {job.raw_count}
      </p>}
      {job?.state === "completed" && job.corrected_count != null && <p>
        {t("Corrected training labels", "已採用改標")} {job.corrected_count} · {t("Excluded", "排除")} {job.excluded_by_reason.review_excluded ?? 0}
      </p>}
      {!launch && !blocked && t("After a restart, train again to score this dataset.", "重啟後需重新訓練，才能查看這批資料的評分。")}
      {launch && <p>{t("Folds completed", "已完成折數")} {job?.completed_folds ?? 0} / 3
        <progress max={3} value={job?.completed_folds ?? 0} /></p>}
      {(cancel || job?.state === "cancelling") && t("Cancelling…", "正在取消…")}
      {job?.state === "cancelled" && t("Training cancelled", "已取消訓練")}
      {job?.state === "completed" && <>
        <p>{t(`${job.scored_count} scored · ${job.excluded_by_reason.non_training} outside training · ${job.excluded_by_reason.cross_split_duplicate} duplicate(s) · ${job.candidate_count} candidates`,
          `已評分 ${job.scored_count} 筆 · 非訓練集 ${job.excluded_by_reason.non_training} 筆 · 跨分割重複 ${job.excluded_by_reason.cross_split_duplicate} 筆 · 候選 ${job.candidate_count} 筆`)}</p>
        {job.candidate_count === 0 && t("Scoring complete. No candidates met the criteria.", "已完成評分，沒有符合條件的候選。")}
      </>}
    </div>
    {error && <p role="alert">{t(error.message, error.code === "POLL" ? "進度查詢失敗，請重試查詢。" :
      messages[error.code || ""] || "無法啟動訓練，請檢查分析結果後重試。")}</p>}
    <div className="cleanlab-header-actions">
      {job?.state === "completed" && job.candidate_count > 0 &&
        <button className="primary-action" type="button" onClick={() => onReview(job.ranking_id)}>
          {t("Review model candidates", "檢視模型候選")}</button>}
      {error?.code === "POLL" ? <button type="button" className="workspace-secondary"
        onClick={() => {setError(undefined); setAttempt(n => n + 1);}}>{t("Retry status", "重試查詢")}</button>
        : active ? <button type="button" className="workspace-secondary" disabled={!job || cancel || job.state === "cancelling"}
          onClick={() => setCancel(true)}>{t("Cancel training", "取消訓練")}</button>
        : <button type="button" className="workspace-secondary" disabled={blocked || (unsplit && !confirmed)}
          onClick={start}>{job?.state === "completed" || job?.state === "failed"
            ? t("Train again", "重新訓練") : t("Start training", "開始訓練")}</button>}
    </div>
  </section>;
}

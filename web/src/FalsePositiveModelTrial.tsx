import { useEffect, useRef, useState, type FormEvent } from "react";
import { api, type ExternalModelTrial, type ExternalModelTrialPublication, type ExternalModelTrialResult, type FalsePositiveCase, type FalsePositiveExternalProfile } from "./api";
import { CaseImageFields, caseImageInput, emptyImagePath } from "./CaseImageFields";
import ExternalModelImagePreview from "./ExternalModelImagePreview";

const states: Record<ExternalModelTrial["state"], string> = {
  queued: "等待執行", running: "執行中", succeeded: "已完成", failed: "執行失敗", cancelled: "已取消", interrupted: "執行中斷",
};

function message(error: unknown) {
  return error instanceof Error ? error.message : "無法完成模型試跑。";
}

export default function FalsePositiveModelTrial({ active, profileId, profile, cases, onPublished }: {
  active: boolean;
  profileId: string;
  profile: FalsePositiveExternalProfile | null;
  cases: FalsePositiveCase[];
  onPublished: (result: ExternalModelTrialPublication) => void;
}) {
  const [local, setLocal] = useState(emptyImagePath);
  const [hasFile, setHasFile] = useState(false);
  const [caseId, setCaseId] = useState("");
  const [sourceId, setSourceId] = useState("");
  const [jobs, setJobs] = useState<ExternalModelTrial[]>([]);
  const [trialId, setTrialId] = useState("");
  const [result, setResult] = useState<{ id: string; data: ExternalModelTrialResult } | null>(null);
  const [error, setError] = useState("");
  const [pollError, setPollError] = useState("");
  const [busy, setBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const selectedCase = cases.find(({ id }) => id === caseId);
  const source = selectedCase?.sources.find(({ id }) => id === sourceId) ?? selectedCase?.sources[0];
  const job = jobs.find(({ id }) => id === trialId) ?? jobs[0];
  const activeJobId = job?.id;
  const activeState = job?.state;
  const running = activeState === "queued" || activeState === "running";
  const resultData = result && result.id === activeJobId ? result.data : null;
  const canStart = !busy && Boolean(source || (!caseId && (hasFile || local.path.trim())));
  const trialAvailable = profile && (profile.asset.format !== "pt" || Boolean(profile.inspection));

  useEffect(() => {
    if (!active) return;
    let current = true;
    let timer: number;
    async function refresh() {
      try {
        const { items } = await api.externalModelTrials(profileId);
        if (current) {
          setJobs(items);
          setPollError("");
        }
      } catch (reason) {
        if (current) setPollError(message(reason));
      } finally {
        if (current) timer = window.setTimeout(() => void refresh(), 1500);
      }
    }
    void refresh();
    return () => { current = false; window.clearTimeout(timer); };
  }, [active, profileId]);

  useEffect(() => {
    if (!active || activeState !== "succeeded" || !activeJobId) return;
    let current = true;
    void api.externalModelTrialResult(profileId, activeJobId)
      .then((data) => { if (current) setResult({ id: activeJobId, data }); })
      .catch((reason: unknown) => { if (current) setError(message(reason)); });
    return () => { current = false; };
  }, [active, profileId, activeJobId, activeState]);

  function track(next: ExternalModelTrial) {
    setJobs((current) => [next, ...current.filter(({ id }) => id !== next.id)]);
    setTrialId(next.id);
  }

  async function execute(operation: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await operation();
    } catch (reason) {
      setError(message(reason));
    } finally {
      setBusy(false);
    }
  }

  function start(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canStart || !trialAvailable || !profile) return;
    void execute(async () => {
      const selection = selectedCase && source ? { case_id: selectedCase.id, source_id: source.id }
        : { image: await caseImageInput(fileRef.current?.files?.[0], local, "original") };
      track(await api.createExternalModelTrial(profileId, { profile_revision: profile.revision, ...selection }));
    });
  }

  return <section className="fp-model-trial" data-testid="fp-model-trial" aria-labelledby="fp-model-trial-title">
    <h3 id="fp-model-trial-title">試跑一張圖片</h3>
    <form className="fp-form" onSubmit={start} onChange={() => setHasFile(Boolean(fileRef.current?.files?.length))}>
      <CaseImageFields fileLabel="試跑原圖" fileRef={fileRef} local={local} setLocal={setLocal} disabled={busy || Boolean(caseId)} onError={setError} />
      <label>或選既有案件圖片
        <select value={caseId} onChange={(event) => { setCaseId(event.target.value); setSourceId(""); }} disabled={busy}>
          <option value="">使用上傳原圖</option>
          {cases.map((item) => <option key={item.id} value={item.id}>{item.title}</option>)}
        </select>
      </label>
      {selectedCase && <label>案件影像
        <select value={source?.id ?? ""} onChange={(event) => setSourceId(event.target.value)} disabled={busy}>
          {selectedCase.sources.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select>
      </label>}
      {!profile && <p className="fp-form-wide">正在讀取所選模型版本…</p>}
      {profile && !trialAvailable && <p className="fp-form-wide">請先檢查此 YOLO checkpoint，確認可用後即可試跑。</p>}
      <button className="run-button fp-form-wide" type="submit" disabled={!canStart || !trialAvailable}>試跑模型</button>
    </form>
    {(error || pollError) && <p className="alert alert-error" role="alert">{error || pollError}</p>}
    {job && <div className="fp-model-trial-result">
      <label>試跑紀錄
        <select value={job.id} onChange={(event) => { setTrialId(event.target.value); setError(""); }} disabled={busy}>
          {jobs.map((item) => <option key={item.id} value={item.id}>
            {item.source.name} · v{item.profile_revision} · {states[item.state]} · {item.created_at.slice(0, 19)}
          </option>)}
        </select>
      </label>
      <p role="status">{states[job.state]}{job.error && ` · ${job.error}`}</p>
      {running && <>
        <progress aria-label="試跑進度" value={job.progress} max={1} />
        <button className="fp-secondary-button" type="button" disabled={busy}
          onClick={() => void execute(async () => track(await api.updateExternalModelTrial(profileId, job.id, "cancel")))}>取消這項工作</button>
      </>}
      {(job.state === "cancelled" || job.state === "interrupted" || job.state === "failed") && <button className="fp-secondary-button" type="button" disabled={busy}
        onClick={() => void execute(async () => track(await api.updateExternalModelTrial(profileId, job.id, "retry")))}>重試工作</button>}
      {resultData && <>
        <p role="status">試跑完成，結果已保存。歷史部署判定尚待核對。</p>
        <ExternalModelImagePreview sourceUrl={api.externalModelTrialPreviewUrl(profileId, job.id, "source")}
          inputUrl={api.externalModelTrialPreviewUrl(profileId, job.id, "model_input")}
          size={resultData.source.size} detections={resultData.run.prediction.detections} />
        {resultData.run.prediction.task === "classification"
          ? <div className="fp-ext-classification"><strong>{resultData.run.prediction.class} · {resultData.run.prediction.score?.toFixed(5)}</strong>
            <div>{Object.entries(resultData.run.prediction.scores ?? {}).map(([label, score]) =>
              <span key={label}>{label} {score.toFixed(5)}</span>)}</div>
          </div>
          : resultData.run.prediction.detections.length === 0
            ? <p>本次沒有偵測框。可調整現場設定建立新版本再試。</p>
            : <div className="fp-ext-table-wrap"><table className="fp-ext-table">
              <thead><tr><th>類別</th><th>分數</th><th>偵測框座標</th><th>輸出索引</th></tr></thead>
              <tbody>{resultData.run.prediction.detections.map((row, index) => <tr key={index}>
                <td>{row.class}</td><td>{row.score.toFixed(5)}</td><td>{row.box.map((value) => value.toFixed(5)).join(", ")}</td>
                <td>{row.output_index ?? "—"}</td>
              </tr>)}</tbody>
            </table></div>}
        <button className="fp-secondary-button" type="button" disabled={busy}
          onClick={() => void execute(async () => onPublished(await api.publishExternalModelTrial(profileId, job.id)))}>
          {job.published_case_id ? "開啟已保存的案件" : job.case_id ? "儲存結果並返回原案件" : "用此圖建立案件"}
        </button>
      </>}
    </div>}
  </section>;
}

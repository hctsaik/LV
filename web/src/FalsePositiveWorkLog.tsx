import { useEffect, useState } from "react";
import { api, guardInvestigationWorkspace, type FalsePositiveCase, type FalsePositiveWorkLogDetail, type FalsePositiveWorkLogItem } from "./api";
import { detectorAttributionBatchApi, type DetectorAttributionBatchRecord } from "./detectorAttributionBatchApi";
import { falsePositiveExperimentApi } from "./falsePositiveExperimentApi";
import FalsePositiveWorkLogResult from "./FalsePositiveWorkLogResult";

export type CaseJobStep = "comparison" | "models" | "evaluation";
export type CaseJobTarget = { itemId?: string; sourceId?: string; runId?: string; searchId?: string };

const tasks: Record<FalsePositiveWorkLogItem["task"], string> = {
  inference: "圖片推論", trial: "圖片試跑", inspection: "模型檢查", comparison: "找對照",
  evaluation: "改善評估", experiment: "對照實驗", batch: "批次歸因", attribution: "框歸因",
};
const states: Record<FalsePositiveWorkLogItem["state"], string> = {
  queued: "等待執行", running: "執行中", succeeded: "已完成",
  failed: "失敗", cancelled: "已取消", interrupted: "中斷，可重試",
};
const publicationStatus = {
  published: "已加入案件", not_published: "尚未加入案件",
  conflict: "加入案件時發生衝突，計算結果仍保存。",
};
type Action = "cancel" | "retry" | "publish" | "publish-children";

const isRunning = (state?: string) => state === "queued" || state === "running";
const isStopped = (state?: string) => state === "failed" || state === "interrupted" || state === "cancelled";

export default function FalsePositiveWorkLog({ active, cases, onOpenCase, onCaseUpdated }: {
  active: boolean;
  cases: FalsePositiveCase[];
  onOpenCase: (caseId: string, step: CaseJobStep, target: CaseJobTarget) => void;
  onCaseUpdated: (caseData: FalsePositiveCase) => void;
}) {
  const [items, setItems] = useState<FalsePositiveWorkLogItem[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [pollError, setPollError] = useState("");
  const [resultError, setResultError] = useState("");
  const [detail, setDetail] = useState<FalsePositiveWorkLogDetail | null>(null);
  const [refreshDetail, setRefreshDetail] = useState(0);
  const [notice, setNotice] = useState("");
  const selected = items.find(({ id }) => id === selectedId) ?? items[0];
  const currentJobId = selected?.id;
  const currentState = selected?.state;
  const currentResult = detail?.item.id === currentJobId ? detail : null;
  const batch = currentResult?.result.batch as DetectorAttributionBatchRecord | undefined;

  useEffect(() => {
    if (!active) return;
    let current = true;
    let timer: number;
    async function refresh() {
      try {
        const result = await api.falsePositiveWorkLog();
        if (current) {
          setItems(result.items);
          setPollError("");
        }
      } catch (error) {
        if (current) setPollError(error instanceof Error ? error.message : "無法讀取工作紀錄。");
      } finally {
        if (current) {
          setLoading(false);
          timer = window.setTimeout(() => void refresh(), 2000);
        }
      }
    }
    void refresh();
    return () => { current = false; window.clearTimeout(timer); };
  }, [active]);

  useEffect(() => {
    if (!active || currentState !== "succeeded" || !currentJobId || busy) return;
    const controller = new AbortController();
    const id = currentJobId;
    let timer: number;
    async function read() {
      try {
        const result = await api.falsePositiveWorkLogDetail(id, controller.signal);
        if (controller.signal.aborted) return;
        setDetail(result);
        setResultError("");
        const batch = result.result.batch as DetectorAttributionBatchRecord | undefined;
        if (batch?.items.some(({ status }) => isRunning(status))) timer = window.setTimeout(() => void read(), 1500);
      } catch (error) {
        if (!controller.signal.aborted) setResultError(error instanceof Error ? error.message : "無法讀取工作結果。");
      }
    }
    void read();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [active, currentJobId, currentState, busy, refreshDetail]);

  async function act(job: FalsePositiveWorkLogItem, action: Action) {
    setBusy(true);
    setMessage("");
    setNotice("");
    const checkWorkspace = guardInvestigationWorkspace();
    try {
      const { case_id: id, id: jobId, item_id: item, profile_id: profile } = job;
      let result: { id?: string; case?: FalsePositiveCase } | undefined;
      if (job.legacy && ["comparison", "evaluation", "experiment", "attribution"].includes(job.task) && action !== "publish-children" && !(job.task === "attribution" && action === "publish")) {
        const folders: Record<string, string | null> = {};
        if (job.task === "comparison" && action === "retry" && window.cimHost?.chooseFile) {
          for (const kind of job.required_folder_kinds ?? []) {
            setNotice(`請重新選擇${kind === "normal" ? "正常" : "瑕疵"}對照資料夾。`);
            const selectedFolders = await api.chooseNativeFolders();
            if (selectedFolders.length !== 1) throw new Error("請選擇一個對照資料夾後再重試。");
            folders[`${kind}_folder`] = selectedFolders[0];
            folders[`${kind}_folder_grant_id`] = api.folderGrantIds(selectedFolders)[0] ?? null;
          }
        }
        result = await api.legacyWorkAction(jobId, action, folders);
      } else if (job.task === "trial" && profile && action !== "publish-children") {
        result = action === "publish"
          ? await api.publishExternalModelTrial(profile, jobId) : await api.updateExternalModelTrial(profile, jobId, action);
      } else if (id && action === "publish-children" && batch) {
        let saved = 0;
        const failures: string[] = [];
        for (const target of batch.items) {
          if (!target.job_id || target.status !== "succeeded" || target.published_evidence_id) continue;
          checkWorkspace();
          try {
            const current = await api.falsePositiveCase(id);
            checkWorkspace();
            const response = await api.publishDetectorAttribution(id, target.item_id, target.job_id, current.revision);
            checkWorkspace();
            onCaseUpdated(response.case);
            saved += 1;
          } catch {
            checkWorkspace();
            failures.push(target.label || target.item_id);
          }
        }
        setNotice(`已保存 ${saved} 個完成目標。`);
        if (failures.length) setMessage(`無法加入案件的目標：${failures.join("、")}。原工作結果仍可查看。`);
      } else if (id && action === "publish") {
        if (job.task === "comparison") result = await api.saveFalsePositiveComparisonResult(id, jobId);
        if (job.task === "evaluation") result = await api.saveFalsePositiveEvaluationResult(id, jobId);
        if (job.task === "experiment") result = await falsePositiveExperimentApi.publish(id, jobId);
        if (job.task === "batch" || (job.task === "attribution" && item)) {
          const current = await api.falsePositiveCase(id);
          checkWorkspace();
          if (job.task === "batch") {
            await detectorAttributionBatchApi.saveSummary(id, jobId, current.revision);
            checkWorkspace();
            result = { case: await api.falsePositiveCase(id) };
          } else if (item) {
            result = await api.publishDetectorAttribution(id, item, jobId, current.revision);
          }
        }
      } else if (id && (action === "retry" || action === "cancel")) {
        if (job.task === "comparison") {
          const folders = { normal_folder: "", defect_folder: "", normal_folder_grant_id: null, defect_folder_grant_id: null };
          result = await api.falsePositiveComparisonJob(id, jobId, action, action === "retry" ? folders : undefined);
        }
        if (job.task === "evaluation") result = await api.falsePositiveEvaluationJob(id, jobId, action);
        if (job.task === "experiment") result = await falsePositiveExperimentApi.read(id, jobId, action);
        if (job.task === "batch") result = await detectorAttributionBatchApi[action](id, jobId);
        if (job.task === "attribution" && item) result = action === "cancel"
          ? await api.cancelDetectorAttribution(id, item, jobId) : await api.retryDetectorAttribution(id, item, jobId);
      }
      checkWorkspace();
      if (result?.case) onCaseUpdated(result.case);
      const response = await api.falsePositiveWorkLog();
      checkWorkspace();
      setItems(response.items);
      if (result?.id) setSelectedId(result.id);
      setRefreshDetail((value) => value + 1);
      if (action !== "publish-children") setNotice(action === "publish" ? "已保存案件證據。"
        : job.legacy && action === "retry" && result?.id && result.id !== jobId
          ? `已建立新工作 ${result.id}，並切換至新工作；舊結果仍保留。`
          : "已更新工作紀錄。");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "無法完成工作操作。");
    } finally {
      setBusy(false);
    }
  }

  const running = isRunning(currentState);
  const stopped = isStopped(currentState);
  const batchRunning = batch?.items.some(({ status }) => isRunning(status));
  const batchStopped = batch?.items.some(({ status }) => isStopped(status));
  const batchSavable = batch?.items.some(({ status, job_id, published_evidence_id }) => status === "succeeded" && job_id && !published_evidence_id);
  const managedComparison = !selected?.legacy && selected?.requires_folders && Boolean(window.cimHost?.chooseFile);
  const targetStep = selected?.task === "comparison" ? "comparison" : selected?.task === "evaluation" ? "evaluation" : "models";
  const run = currentResult?.result.run as { id?: string; source_id?: string } | undefined;
  const comparison = (currentResult?.result.comparison ?? currentResult?.result) as { id?: string } | undefined;

  function selectJob(id: string) {
    setSelectedId(id);
    setMessage("");
    setNotice("");
    setResultError("");
  }

  return <section className="fp-job-log" aria-labelledby="fp-job-log-title">
    <header className="fp-investigation-heading"><h1 id="fp-job-log-title">工作紀錄</h1></header>
    {(pollError || message) && <p className="alert alert-error" role="alert">{message || pollError}</p>}
    {notice && <p role="status">{notice}</p>}
    {loading ? <p role="status">載入工作紀錄…</p> : !selected
      ? <p role="status">尚未執行模型工作。先建立案件或匯入模型即可開始。</p>
      : <div className="fp-card">
        <label>查看工作<select value={selected.id} onChange={(event) => selectJob(event.target.value)} disabled={busy}>
          {items.map((item) => <option value={item.id} key={item.id}>
            {item.created_at.slice(0, 19)} · {tasks[item.task]} · {states[item.state]} · {cases.find(({ id }) => id === item.case_id)?.title || item.case_id || "模型庫"}
          </option>)}
        </select></label>
        <p>{tasks[selected.task]} · {batchRunning ? "批次處理中" : states[selected.state]}</p>
        {(running || batchRunning) && <progress aria-label="工作進度" value={batch?.progress ?? selected.progress} max={1} />}
        {selected.error && <p role="alert">{selected.error}</p>}
        {selected.state === "succeeded" && !batchRunning && <p role="status">計算結果已保存。{publicationStatus[selected.publication]}</p>}
        <div className="fp-ext-downloads">
          {selected.case_id && <button type="button" className="fp-secondary-button" disabled={busy} onClick={() => {
            if (!selected.case_id) return;
            onOpenCase(selected.case_id, targetStep, {
              itemId: selected.item_id ?? undefined, sourceId: run?.source_id ?? selected.source_id ?? undefined,
              runId: run?.id ?? (selected.task === "inference" ? selected.id : undefined),
              searchId: selected.task === "comparison" ? comparison?.id : undefined,
            });
          }}>開啟所屬案件</button>}
          {selected.can_change && (running || batchRunning) && <button type="button" disabled={busy}
            onClick={() => void act(selected, "cancel")}>{batchRunning ? "取消尚未完成的批次目標" : "取消工作"}</button>}
          {selected.can_change && (stopped || batchStopped) && !managedComparison && <button type="button" disabled={busy}
            onClick={() => void act(selected, "retry")}>{batchStopped ? "只重試失敗目標" : "重試這項工作"}</button>}
          {selected.can_change && selected.state === "succeeded" && selected.publication !== "published" &&
            <button type="button" disabled={busy || !currentResult || Boolean(batch && !batch.cohort_summary)}
              onClick={() => void act(selected, "publish")}>
              {selected.task === "batch" ? "保存跨批次核對摘要" : selected.task === "trial" && !selected.case_id ? "用此圖建立案件" : "重新核對並加入案件"}
            </button>}
          {selected.can_change && batchSavable && <button type="button" disabled={busy}
            onClick={() => void act(selected, "publish-children")}>將完成的目標逐筆加入案件</button>}
        </div>
        {stopped && managedComparison && <p>重試前，請開啟所屬案件並重新選取原對照資料夾。</p>}
        {selected.legacy && stopped && selected.task === "evaluation" && <p>舊工作未保存模型與資料的完整指紋；重試會核對目前設定及檔案，建立新的評估紀錄。</p>}
        {selected.legacy && !selected.can_change && <p>已保存的舊版工作可在此查看。重新執行可從所屬案件開始。</p>}
        {selected.state === "succeeded" && resultError && <p className="alert alert-error" role="alert">{resultError}</p>}
        {selected.state === "succeeded" && !currentResult && !resultError && <p role="status">載入工作結果…</p>}
        {currentResult && <FalsePositiveWorkLogResult detail={currentResult} onOpenJob={selectJob} />}
      </div>}
  </section>;
}

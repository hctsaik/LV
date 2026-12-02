import { useEffect, useRef, useState } from "react";
import type { FalsePositiveEvaluationJob } from "./api";

type CaseJob = { id: string; state: FalsePositiveEvaluationJob["state"] };
export const caseJobRunning = (job: CaseJob) => job.state === "queued" || job.state === "running";

type Operations<Job extends CaseJob, Result, Retry> = {
  list: (caseId: string) => Promise<{ items: Job[] }>;
  read: (caseId: string, jobId: string, action?: "cancel" | "retry", retry?: Retry) => Promise<Job>;
  publish: (caseId: string, jobId: string) => Promise<Result>;
  published: (job: Job, result: Result) => Job;
  resultId: (job: Job) => string | undefined;
};

const errorMessage = (reason: unknown) => reason instanceof Error ? reason.message : "無法讀取工作進度。";

export function useCaseJob<Job extends CaseJob, Result, Retry>(
  caseId: string | undefined, operations: Operations<Job, Result, Retry>, onResult: (result: Result) => void,
) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [jobId, setJobId] = useState("");
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [loadedCase, setLoadedCase] = useState<string>();
  const activeCase = useRef(caseId);
  activeCase.current = caseId;
  const receiveResult = useRef(onResult);
  receiveResult.current = onResult;
  const visibleJobs = loadedCase === caseId ? jobs : [];
  const job = visibleJobs.find((row) => row.id === jobId);
  const state = job?.state;
  const resultId = job && operations.resultId(job);

  function update(next: Job) {
    setJobs((current) => current.some((row) => row.id === next.id)
      ? current.map((row) => row.id === next.id ? next : row) : [next, ...current]);
  }

  function select(id: string) {
    setError("");
    setJobId(id);
  }

  function track(next: Job) {
    select(next.id);
    setLoadedCase(caseId);
    update(next);
  }

  useEffect(() => {
    let open = true;
    setLoadedCase(undefined);
    setJobs([]);
    setJobId("");
    setError("");
    if (caseId) void operations.list(caseId).then(({ items }) => {
      if (!open) return;
      setLoadedCase(caseId);
      setJobs((old) => [...old, ...items.filter((item) => !old.some((row) => row.id === item.id))]);
      setJobId((old) => old || (items.find(caseJobRunning) ?? items.find((row) => !operations.resultId(row)) ?? items[0])?.id || "");
    }).catch((reason: unknown) => {
      if (open) setError(errorMessage(reason));
    });
    return () => { open = false; };
  }, [caseId, operations]);

  useEffect(() => {
    if (!caseId || !jobId || !state || resultId) return;
    let open = true;
    let timer: ReturnType<typeof setTimeout>;
    const currentCase = caseId;
    async function publish() {
      const result = await operations.publish(currentCase, jobId);
      if (!open) return;
      receiveResult.current(result);
      setJobs((current) => current.map((row) => row.id === jobId ? operations.published(row, result) : row));
    }
    async function poll() {
      try {
        if (state === "succeeded") {
          await publish();
          return;
        }
        const latest = await operations.read(currentCase, jobId);
        if (!open) return;
        if (operations.resultId(latest)) {
          // Another window saved the result. Read it through the same idempotent action.
          await publish();
          return;
        }
        update(latest);
        if (latest.state === state && caseJobRunning(latest)) timer = setTimeout(() => void poll(), 600);
      } catch (reason) {
        if (open) setError(errorMessage(reason));
      }
    }
    if (state === "succeeded" || state === "queued" || state === "running") void poll();
    return () => { open = false; clearTimeout(timer); };
  }, [caseId, jobId, state, resultId, refresh, operations]);

  async function change(action: "cancel" | "retry", retry?: Retry) {
    if (!caseId || !job) return;
    setError("");
    try {
      const next = await operations.read(caseId, job.id, action, retry);
      if (activeCase.current === caseId) track(next);
    } catch (reason) {
      if (activeCase.current === caseId) setError(errorMessage(reason));
    }
  }

  function reload() {
    setError("");
    if (jobId) setRefresh((value) => value + 1);
    else if (caseId) void operations.list(caseId).then(({ items }) => {
      if (activeCase.current !== caseId) return;
      setLoadedCase(caseId);
      setJobs(items);
      if (items[0]) select(items[0].id);
    }).catch((reason: unknown) => {
      if (activeCase.current === caseId) setError(errorMessage(reason));
    });
  }

  return { jobs: visibleJobs, job, error, select, track, change, reload };
}

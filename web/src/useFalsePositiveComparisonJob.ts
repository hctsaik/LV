import { useEffect, useRef, useState } from "react";
import { api, type FalsePositiveCase, type FalsePositiveComparisonFolders, type FalsePositiveComparisonJob } from "./api";

export const comparisonRunning = (job: FalsePositiveComparisonJob) => job.state === "queued" || job.state === "running";

const fallbackError = (reason: unknown) => reason instanceof Error ? reason.message : "無法讀取對照搜尋工作。";

export function useFalsePositiveComparisonJob(
  caseId: string | undefined,
  onResult: (value: { case: FalsePositiveCase; search_id: string }) => void,
) {
  const [jobs, setJobs] = useState<FalsePositiveComparisonJob[]>([]);
  const [jobId, setJobId] = useState("");
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [loadedCase, setLoadedCase] = useState<string>();
  const activeCase = useRef(caseId);
  activeCase.current = caseId;
  const visibleJobs = loadedCase === caseId ? jobs : [];
  const visibleJob = visibleJobs.find((row) => row.id === jobId);
  const state = visibleJob?.state;
  const searchId = visibleJob?.search_id;

  function update(job: FalsePositiveComparisonJob) {
    setJobs((current) => {
      const index = current.findIndex((old) => old.id === job.id);
      return index < 0 ? [job, ...current] : current.map((row) => row.id === job.id ? job : row);
    });
  }

  function select(id: string) {
    setError("");
    setJobId(id);
  }

  function track(job: FalsePositiveComparisonJob) {
    setError("");
    setLoadedCase(caseId);
    update(job);
    setJobId(job.id);
  }

  useEffect(() => {
    let open = true;
    setJobs([]);
    setJobId("");
    setError("");
    if (caseId) void api.falsePositiveComparisonJobs(caseId).then(({ items }) => {
      if (!open) return;
      setLoadedCase(caseId);
      setJobs((old) => [...old, ...items.filter((item) => !old.some((row) => row.id === item.id))]);
      setJobId((old) => old || (items.find(comparisonRunning) ?? items.find((row) => !row.search_id) ?? items[0])?.id || "");
    }).catch((reason: unknown) => {
      if (open) setError(fallbackError(reason));
    });
    return () => { open = false; };
  }, [caseId]);

  useEffect(() => {
    if (!caseId || !jobId || !state || searchId) return;
    let open = true;
    let timer: ReturnType<typeof setTimeout>;
    const currentCase = caseId;
    async function poll() {
      try {
        if (state === "succeeded") {
          const result = await api.saveFalsePositiveComparisonResult(currentCase, jobId);
          if (!open) return;
          onResult(result);
          setJobs((current) => current.map((row) => row.id === jobId ? { ...row, search_id: result.search_id } : row));
          return;
        }
        const latest = await api.falsePositiveComparisonJob(currentCase, jobId);
        if (!open) return;
        update(latest);
        if (latest.search_id) {
          // Another open window may already have saved this job.
          const latestCase = await api.falsePositiveCase(currentCase);
          if (open) onResult({ case: latestCase, search_id: latest.search_id });
        } else if (latest.state === state && comparisonRunning(latest)) {
          timer = setTimeout(() => void poll(), 600);
        }
      } catch (reason) {
        if (open) setError(fallbackError(reason));
      }
    }
    if (state === "succeeded" || state === "queued" || state === "running") void poll();
    return () => { open = false; clearTimeout(timer); };
  }, [caseId, jobId, state, searchId, refresh, onResult]);

  async function change(action: "cancel" | "retry", folders?: FalsePositiveComparisonFolders) {
    if (!caseId || !visibleJob) return;
    setError("");
    try {
      const next = await api.falsePositiveComparisonJob(caseId, visibleJob.id, action, folders);
      if (activeCase.current === caseId) track(next);
    } catch (reason) {
      if (activeCase.current === caseId) setError(fallbackError(reason));
    }
  }

  return { jobs: visibleJobs, job: visibleJob, error, select, track, change, reload: () => {
    setError("");
    if (jobId) setRefresh((value) => value + 1);
    else if (caseId) void api.falsePositiveComparisonJobs(caseId).then(({ items }) => {
      if (activeCase.current !== caseId) return;
      setLoadedCase(caseId);
      setJobs(items);
      if (items.length) track(items[0]);
    }).catch((reason: unknown) => setError(fallbackError(reason)));
  } };
}

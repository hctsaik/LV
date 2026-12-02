import { api, type FalsePositiveCase, type FalsePositiveComparisonFolders, type FalsePositiveComparisonJob } from "./api";
import { caseJobRunning, useCaseJob } from "./useCaseJob";

type SearchResult = { case: FalsePositiveCase; search_id: string };

const operations = {
  list: api.falsePositiveComparisonJobs,
  read: api.falsePositiveComparisonJob,
  publish: api.saveFalsePositiveComparisonResult,
  resultId: (job: FalsePositiveComparisonJob) => job.search_id,
  published: (job: FalsePositiveComparisonJob, result: SearchResult) =>
    ({ ...job, state: "succeeded" as const, search_id: result.search_id }),
};

export const comparisonRunning = caseJobRunning;

export function useFalsePositiveComparisonJob(caseId: string | undefined, onResult: (value: SearchResult) => void) {
  return useCaseJob<FalsePositiveComparisonJob, SearchResult, FalsePositiveComparisonFolders>(caseId, operations, onResult);
}

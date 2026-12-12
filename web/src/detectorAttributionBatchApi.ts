import { request, type DetectorAttributionJob } from "./api";

export type DetectorCohortRole = "normal" | "true_defect" | "false_positive";

export type DetectorCohortDeclaration = {
  group_id: string;
  role: DetectorCohortRole;
  reviewer: string;
  reason: string;
  verified: boolean;
};

export type DetectorBatchTarget = {
  item_id: string;
  label: string;
  source_id: string;
  source_sha256: string;
  source_name?: string;
  available: boolean;
  message?: string;
  review_verdict?: string;
  cohort?: Partial<DetectorCohortDeclaration> & { validation_reason?: string };
};

export type DetectorBatchItem = {
  item_id: string;
  job_id?: string | null;
  label?: string;
  source_id?: string;
  status: DetectorAttributionJob["state"];
  matched?: boolean;
  progress?: number;
  stage?: string;
  error?: string | null;
  published_evidence_id?: string | null;
};

export type DetectorBatchSummary = {
  unique_images: number;
  limitation?: string;
  fractions?: Record<string, {
    support: number;
    mean: number | null;
    std: number | null;
    identity?: {
      fraction?: number;
      fill_method?: string;
      model_sha256?: string;
      execution?: { runtime_id?: string; head_path?: string };
    };
  }>;
};

type CohortContrast = {
  role: DetectorCohortRole;
  fraction: number;
  fill_method: string;
  unique_images: number;
  unique_groups: number;
  mean_group_excess_drop: number | null;
};

export type DetectorBatchCohortSummary = {
  unique_images: number;
  verified_images: number;
  unique_groups: number;
  excluded?: Array<unknown>;
  partitions?: Array<{
    identity_key: string;
    roles?: Partial<Record<DetectorCohortRole, { unique_images: number; unique_groups: number }>>;
    contrasts?: { rows?: CohortContrast[] };
  }>;
};

export type DetectorAttributionBatchRecord = {
  mixed_settings?: boolean;
  id: string;
  state: DetectorAttributionJob["state"] | "partial";
  created_at?: string;
  progress: number;
  stage?: string;
  error?: string | null;
  settings: { fractions: number[] };
  items: DetectorBatchItem[];
  published_evidence_id?: string | null;
  summary?: DetectorBatchSummary | null;
  cohort_summary?: DetectorBatchCohortSummary | null;
  localization_groups?: Record<string, { targets: number; localized_targets: number; pointing_hits: number }>;
  correspondence_support?: { requested_targets: number; matched_targets: number; unique_images: number; scope?: string };
};

export type DetectorAttributionBatchContext = {
  case_revision: number;
  targets: DetectorBatchTarget[];
  batches: DetectorAttributionBatchRecord[];
};

function casePath(caseId: string) {
  return `/api/v1/fp-cases/${encodeURIComponent(caseId)}`;
}

function batchPath(caseId: string, batchId?: string) {
  const collection = `${casePath(caseId)}/detector-attribution/batches`;
  return batchId ? `${collection}/${encodeURIComponent(batchId)}` : collection;
}

function post(body?: object): RequestInit {
  return { method: "POST", ...(body ? { body: JSON.stringify(body) } : {}) };
}

export const detectorAttributionBatchApi = {
  context: (caseId: string, signal?: AbortSignal) =>
    request<DetectorAttributionBatchContext>(batchPath(caseId), { signal }),
  detail: (caseId: string, batchId: string, signal?: AbortSignal) =>
    request<DetectorAttributionBatchRecord>(batchPath(caseId, batchId), { signal }),
  start: (caseId: string, input: { expected_revision: number; item_ids: string[]; fractions: number[] }) =>
    request<DetectorAttributionBatchRecord>(batchPath(caseId), post(input)),
  cancel: (caseId: string, batchId: string) =>
    request<DetectorAttributionBatchRecord>(`${batchPath(caseId, batchId)}/cancel`, post()),
  retry: (caseId: string, batchId: string) =>
    request<DetectorAttributionBatchRecord>(`${batchPath(caseId, batchId)}/retry`, post()),
  saveCohort: (caseId: string, itemId: string, input: DetectorCohortDeclaration & { expected_revision: number }) =>
    request<{ case_revision: number; cohort: DetectorBatchTarget["cohort"] }>(
      `${casePath(caseId)}/regions/${encodeURIComponent(itemId)}/detector-attribution/cohort`,
      { method: "PATCH", body: JSON.stringify(input) },
    ),
  saveSummary: (caseId: string, batchId: string, expectedRevision: number) =>
    request<{ case_revision: number; evidence_id: string }>(
      `${batchPath(caseId, batchId)}/evidence`, post({ expected_revision: expectedRevision }),
    ),
};

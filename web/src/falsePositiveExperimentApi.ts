import { localApiUrl, request, type FalsePositiveCase, type FalsePositiveEvaluationJob, type FalsePositiveRegion } from "./api";

export type ExperimentMode = "brightness" | "occlusion";
export type ExperimentRoi = FalsePositiveRegion["roi"];
export type ExperimentRequest = {
  expected_revision: number;
  baseline_id: string;
  target_item_id: string;
  target_class: string;
  intervention_roi: ExperimentRoi;
  mode: ExperimentMode;
  factor: number;
  fill: number;
  controls: number;
  seed: number;
  target_preserved: boolean;
};

type Observation = {
  status: "matched" | "unmatched" | "unavailable";
  score: number | null;
  final_present: boolean;
  raw_available: boolean;
  matched_box?: ExperimentRoi | null;
};

export type ExperimentVariant = {
  role: "selected" | "control";
  intervention_roi: ExperimentRoi;
  factor: number;
  target: Observation;
  score_drop: number | null;
  status: "single_image_sensitivity" | "inconclusive";
  image_artifact?: string;
  model_input_artifact?: string;
  overlay_artifact?: string;
  run?: { id: string };
};

export type ExperimentResult = {
  id: string;
  job_id?: string;
  at?: string;
  baseline_id: string;
  item_id: string;
  source_id: string;
  contract_id: string;
  target_class: string;
  target_roi: ExperimentRoi;
  mode: ExperimentMode;
  seed: number;
  fill?: number;
  target_preserved_declared: boolean;
  baseline_target: Observation;
  requested_controls: number;
  available_controls: number;
  original_image_artifact?: string;
  variants: ExperimentVariant[];
  limitation: string;
  evidence_id?: string;
};

export type ExperimentCase = FalsePositiveCase & { experiments?: ExperimentResult[] };
export type ExperimentJob = Pick<FalsePositiveEvaluationJob, "id" | "state" | "progress" | "stage" | "error"> & {
  baseline_id: string;
  item_id: string;
  experiment_id?: string;
};
export type PublishedExperiment = { case: ExperimentCase; experiment: ExperimentResult };

const casePath = (caseId: string) => `/api/v1/fp-cases/${encodeURIComponent(caseId)}`;
const listPath = (caseId: string) => `${casePath(caseId)}/experiment-jobs`;
const jobPath = (caseId: string, jobId: string) => `${listPath(caseId)}/${encodeURIComponent(jobId)}`;
const experimentPath = (caseId: string, experimentId: string) =>
  `${casePath(caseId)}/experiments/${encodeURIComponent(experimentId)}`;

export const falsePositiveExperimentApi = {
  start: (caseId: string, input: ExperimentRequest) =>
    request<{ job: ExperimentJob }>(`${casePath(caseId)}/experiments`, { method: "POST", body: JSON.stringify(input) }),
  list: (caseId: string) => request<{ items: ExperimentJob[] }>(listPath(caseId)),
  read: (caseId: string, jobId: string, action?: "cancel" | "retry") =>
    action ? request<ExperimentJob>(`${jobPath(caseId, jobId)}/${action}`, { method: "POST" })
      : request<ExperimentJob>(jobPath(caseId, jobId)),
  result: (caseId: string, jobId: string) => request<{ experiment: ExperimentResult }>(`${jobPath(caseId, jobId)}/result`),
  publish: (caseId: string, jobId: string) =>
    request<PublishedExperiment>(`${jobPath(caseId, jobId)}/publish`, { method: "POST" }),
  artifact: (caseId: string, id: string, filename: string, published: boolean) =>
    localApiUrl(`${published ? experimentPath(caseId, id) : jobPath(caseId, id)}/artifacts/${encodeURIComponent(filename)}`),
  legacyVariant: (caseId: string, experimentId: string, index: number, view: "model-input" | "overlay") =>
    localApiUrl(`${experimentPath(caseId, experimentId)}/legacy-variants/${index}/${view}.png`),
};

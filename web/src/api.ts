export type ModelOption = {
  model_id: string;
  name: string;
  available: boolean;
};

export type ProjectionMethod = "pca" | "tsne" | "umap" | "lda" | "sumap";
export type VisualizeUnit = "image" | "object";
export type VisualizeSamplingInput = {
  model_id: string;
  count: number;
  strategy: "fps" | "hybrid";
  uncertainty: "outlier" | "disagreement" | "low_conf";
  seed_from_curation: boolean;
  oversample: number;
  weak_quota: boolean;
  skip_handled: boolean;
  prediction_folder?: string;
  prediction_folder_grant_id?: string | null;
};
export type VisualizeSamplingResult = {
  indices: number[]; seeded: boolean; strategy: "fps" | "hybrid"; excluded: number;
  quota: Record<string, number> | null; duplicates: number | null; top_k_duplicates: number | null;
};
export type VisualizeSignal = "確無" | "疑似" | "明顯" | "未知";
export type VisualizeHealthCard = {
  index: number; cause: string; action: string; add_data: string; caveat: string;
  signal_level: VisualizeSignal; signal_source: string; image_type: string | null;
  gate: { source: string; snr_none: number; snr_obvious: number; calibrated: boolean; n: number | null };
  consistency: number; density: number; radius: number; uncertainty: number; uncertainty_source: string;
  score: number | null; score_threshold: number | null;
  neighbors: { index: number; distance: number }[];
};
export type VisualizeBucketOne = {
  calibrated: boolean;
  rows: { image_type: string; measured: number; proportion: number | null; indices: Record<VisualizeSignal, number[]> }[];
};
export type VisualizePredictionQueue = "fn" | "fp" | "confused" | "low_conf";
export type VisualizePredictionMining = {
  scanned: number; compared: number;
  rows: ({ index: number; score: number } & Record<VisualizePredictionQueue, number>)[];
  totals: Record<VisualizePredictionQueue, number>;
};
export type ComparisonObjectPolicy = {
  pad: number;
  target_res: 168 | 196 | 224 | 280 | 336 | 392 | 448;
  head: "cls" | "meanpool";
};

export type VisualizeSetupFolder = { name: string; selection?: string | null; grant_id?: string | null };
export type VisualizeSetupPreferences = {
  mode: "classifier" | "detector";
  unit: VisualizeUnit;
  models: string[];
  methods: ProjectionMethod[];
  object_policy: ComparisonObjectPolicy;
  umap_reference: boolean;
  folders: VisualizeSetupFolder[];
  folder_draft: string;
  class_names: string;
  class_file: { name: string; names: string[] } | null;
  prediction_folder: VisualizeSetupFolder | null;
};

export type ObjectPolicyAutotuneResult = {
  rows: Array<{
    policy: ComparisonObjectPolicy;
    macro_purity: number | null;
    purity: number;
    k: number;
    buckets: Record<string, { n: number; purity: number | null }>;
  }>;
  best_policy: ComparisonObjectPolicy;
  fingerprint: {
    n_objects: number;
    n_classes: number;
    size_q: number[];
    ar_q: number[];
  };
  similar_profile: {
    name: string;
    similarity: number;
    policy: ComparisonObjectPolicy;
  } | null;
};

export type ObjectPolicyProfileMatch = {
  fingerprint: ObjectPolicyAutotuneResult["fingerprint"];
  similar_profile: ObjectPolicyAutotuneResult["similar_profile"];
};

export type JobStatus = {
  job_id: string;
  state: "queued" | "running" | "cancelling" | "completed" | "failed" | "cancelled";
  phase: string;
  done: number;
  total: number;
  percent: number;
  message: string;
  run_id: string | null;
  result?: ObjectPolicyAutotuneResult | null;
  error: { code: string; message: string; request_id: string; only_in_a?: string[]; only_in_b?: string[] } | null;
  can_cancel: boolean;
};

export type DetectionEvaluationClass = {
  class_name: string;
  tp: number;
  fp: number;
  fn: number;
  n_gt: number;
  precision: number;
  recall: number;
};

export type DetectionEvaluation = {
  evaluation_id: string;
  demo?: boolean;
  overall: Omit<DetectionEvaluationClass, "class_name">;
  per_class: DetectionEvaluationClass[];
  escape_count: number;
  escapes: Array<{
    index: number;
    filename: string;
    class_name: string;
    box: { cx: number; cy: number; w: number; h: number };
  }>;
  confusion: Array<{ ground_truth: string; predicted: string; count: number }>;
  gray_gt_count: number;
  consensus_gt_count: number | null;
  image_count: number;
  prediction_image_count: number;
  used_consensus: boolean;
  warnings: Array<"NO_PREDICTIONS_MATCHED" | "CLASS_NAMESPACE_MISMATCH" | "CONSENSUS_NOT_PROVIDED">;
};

const nativeFolderGrants = new Map<string, { grantId: string; displayName?: string }>();

export type AnomalyModel = {
  model_id: string;
  source: "built" | "saved" | "loaded";
  saved: boolean;
  active?: boolean;
  default_model_location?: string;
  default_location_unavailable?: boolean;
  saved_at: number | null;
  built_at: number | null;
  training_available?: boolean;
  training_confirmed?: Record<string, "good" | "bad">;
  meta: {
    model: string;
    target_res: number;
    score_mode: "patch" | "object";
    object_source: "yolo" | "whole_image";
    patch_dim: number | null;
    obj_dim: number | null;
    n_objects: number;
    label_semantic: "object" | "defect";
    semantic_hint?: { suggested: "object" | "defect" | "unknown"; hint: string };
    embedding_recipe: Record<string, unknown>;
  };
  summary: {
    n_images: number;
    n_objects: number;
    has_normal_bank: boolean;
    has_head: boolean;
    head_status: string;
    eligible_classes: string[];
  };
};

export type AnomalyModelJob = {
  job_id: string;
  state: JobStatus["state"];
  phase: string;
  done: number;
  total: number;
  percent: number;
  message: string;
  model_id: string | null;
  result: AnomalyModel | null;
  error: JobStatus["error"];
  can_cancel: boolean;
};

export type AnomalyScoreJob = {
  job_id: string;
  state: JobStatus["state"];
  phase: string;
  done: number;
  total: number;
  percent: number;
  message: string;
  run_id: string | null;
  result: AnomalyRun | null;
  error: JobStatus["error"];
  can_cancel: boolean;
};

export type FewshotSampleBank = {
  sample_bank_id: string;
  model_id: string;
  target_res: number;
  object_source: "yolo" | "whole_image";
  sample_count: number;
  class_counts: Record<string, number>;
  feature_dimension: number;
  training_head_ready: boolean;
};

export type FewshotSampleBankJob = {
  job_id: string;
  state: JobStatus["state"];
  phase: string;
  done: number;
  total: number;
  percent: number;
  message: string;
  result: FewshotSampleBank | null;
  error: JobStatus["error"];
  can_cancel: boolean;
};

export type FewshotCandidate = {
  index: number;
  item_id: string;
  filename: string;
  bbox: [number, number, number, number];
  obj_index: number;
  label: string;
  suggested_class: string;
  similarity: number;
  reason: string;
};

export type FewshotScan = {
  scan_id: string;
  sample_bank_id: string;
  model_id: string;
  target_res: number;
  object_source: "yolo" | "whole_image";
  k: number;
  images_total: number;
  images_processed: number;
  objects_scored: number;
  candidate_count: number;
  done: boolean;
  candidates: FewshotCandidate[];
};

export type FewshotScanJob = Omit<FewshotSampleBankJob, "result"> & {
  result: FewshotScan | null;
};

export type FewshotMonitorQueueItem = {
  index: number;
  item_id: string;
  filename: string;
  bbox: [number, number, number, number];
  obj_index: number;
  suggested_class: string;
  similarity: number;
  reason: string;
  run_id: string;
  status: string;
  human_decision: "defect" | "skip" | null;
  human_label: string;
};

export type FewshotMonitorStatus = {
  monitor_workspace_id: string;
  k: number;
  last_run: {
    run_id?: string;
    at?: number;
    new?: number;
    changed?: number;
    deleted?: number;
    objects_scored?: number;
    queue_len?: number;
    model_version?: string | null;
    objective?: string;
    done?: boolean;
  } | null;
  queue_len: number;
  locked: boolean;
  items: FewshotMonitorQueueItem[];
};

type FewshotMonitorLocation = {
  sample_bank_id: string;
  target_folders: string[];
  folder_grant_ids?: Array<string | null>;
  workspace_dir?: string;
  workspace_folder_grant_id?: string | null;
};

export type FewshotMonitorJob = Omit<FewshotSampleBankJob, "result"> & {
  result: {
    status: string;
    run_id: string;
    new: number;
    changed: number;
    deleted: number;
    objects_scored: number;
    queue_len: number;
    done: boolean;
  } | null;
};

export type AnomalyRun = {
  run_id: string;
  revision: number;
  model_id: string;
  model_bundle_id: string | null;
  model_meta: AnomalyModel["meta"];
  model_bank_sha256: string;
  score_mode: "patch" | "object";
  object_source: "yolo" | "whole_image";
  n_objects: number;
  n_bad: number;
  threshold: number;
  auroc: number | null;
  score_min: number | null;
  score_max: number | null;
  class_labels: string[];
  verdict_counts: { good: number; bad: number };
  confirmed_count: number;
  fewshot_aligned: number;
  fewshot_unmatched: number;
  skipped_count: number;
  created_at: number;
};

export type AnomalyObject = {
  index: number;
  filename: string;
  label: string;
  split: string;
  bbox: [number, number, number, number];
  obj_index: number;
  score: number;
  verdict: "good" | "bad";
  confirmed: "good" | "bad" | "";
};

export type AnomalyObjectPage = {
  run_id: string;
  revision: number;
  offset: number;
  limit: number;
  total: number;
  items: AnomalyObject[];
};

export type AnomalyObjectFilters = {
  verdict?: "good" | "bad";
  class_label?: string;
  class_labels?: string[];
  score_min?: number;
  score_max?: number;
};

export type AnomalyProjectionPoint = Pick<AnomalyObject, "index" | "filename" | "label" | "obj_index" | "score" | "verdict"> & {
  x: number;
  y: number;
  matches_filter: boolean;
};

export type AnomalyProjection = {
  run_id: string;
  revision: number;
  method: "fixed_reference" | "centered_svd" | null;
  total: number;
  matching: number;
  points: AnomalyProjectionPoint[];
  reference_total: number;
  reference: [number, number][];
  score_min: number | null;
  score_max: number | null;
};

export type AnomalyCostCurve = {
  run_id: string;
  revision: number;
  cost_ratio: number;
  n_good: number;
  n_bad: number;
  minimum_per_class: number;
  curve: {
    thresholds: number[];
    fn: number[];
    fp: number[];
    flagged: number[];
    cost: number[];
    best_idx: number;
    n: number;
    current: { threshold: number; cost: number; fn: number; fp: number; flagged: number } | null;
    method: string;
  } | null;
};

export type AnomalyMethodSlot = "A" | "B";
export type AnomalyMethodSlots = Partial<Record<AnomalyMethodSlot, Pick<AnomalyRun, "model_id" | "score_mode" | "threshold" | "n_objects">>>;
export type AnomalyMethodComparison = {
  n_labeled: number;
  only_a: number;
  only_b: number;
  dropped: number;
  stats: {
    verdict: "a_better" | "b_better" | "inconclusive";
    mean_diff: number;
    win_rate: number;
    n: number;
    n_ties: number;
    n_units: number;
    p: number;
    alpha: number;
    blocked: boolean;
    reasons: string[];
    method: string;
  } | null;
};
export type AnomalyMethodMetadata = {
  fields: string[];
  n_rows: number;
  n_matched_images: number;
  n_unmatched_images: number;
  n_unmatched_rows: number;
  warnings: string[];
};

export type AnomalySelectionObjective = "novelty" | "uncertain" | "confusion" | "similar";
export type AnomalySamplingMode = "novelty" | "confusion" | "balanced" | "pure";
export type AnomalyReferenceInput = { reference_run_id?: string; reference_model_id?: string; reference_index?: number };
export type AnomalyReferenceObject = { index: number; filename: string; label: string; obj_index: number };
export type AnomalySamplingItem = AnomalyReferenceObject & { score: number; priority: number; verdict: string };
export type AnomalySelectionOptions = AnomalyReferenceInput & {
  model_id: string;
  target_folders: string[];
  folder_grant_ids?: Array<string | null>;
  objective: AnomalySelectionObjective;
  k: number;
};
export type AnomalySelectionCandidate = {
  index: number;
  item_id: string;
  filename: string;
  label: string;
  score: number;
  reason: string;
};
export type AnomalyBatch = {
  batch_id: string;
  objective: AnomalySelectionObjective;
  done: boolean;
  images_processed: number;
  images_total: number;
  objects_scored: number;
  diversity_applied?: boolean;
  skipped_count: number;
  candidates: AnomalySelectionCandidate[];
};
export type AnomalyPatchPredictions = { prediction_folder: string; n_images: number; n_boxes: number };
export type AnomalyExplanationInput = {
  expected_revision: number;
  method: "attention" | "gradcam";
  scope: "object_crop" | "whole_image";
  attention_method: "last_layer_head_mean" | "single_head" | "rollout";
  head_index?: number;
  target_class?: string;
  display_mode: "signed" | "positive";
  opacity: number;
  grid: boolean;
};
export type AnomalyExplanation = {
  method: AnomalyExplanationInput["method"];
  metadata: Record<string, unknown>;
  overlay: string;
  model_input: string;
  original: string;
};
export type AnomalyMonitorDecision = "good" | "defect" | "skip";
export type AnomalyMonitor = {
  workspace_id: string;
  objective: AnomalySelectionObjective;
  k: number;
  locked: boolean;
  last_run: { run_id: string; new: number; changed: number; deleted: number; objects_scored: number; queue_len: number } | null;
  items: Array<AnomalySelectionCandidate & { human_decision: AnomalyMonitorDecision | null }>;
};

export type AnomalyMonitorLocation = Pick<AnomalySelectionOptions, "model_id" | "target_folders" | "folder_grant_ids"> & {
  workspace_dir: string;
  workspace_grant_id?: string | null;
};

export type AnomalyPrelabelItem = {
  index: number;
  filename: string;
  label: string;
  obj_index: number;
  bbox: [number, number, number, number];
  score: number;
  pred: string;
  confidence: number;
  accept: boolean;
};

export type AnomalyPrelabelPreview = {
  run_id: string;
  revision: number;
  min_conf: number;
  target_classes: string[];
  class_names: string[];
  total: number;
  accepted: number;
  offset: number;
  limit: number;
  items: AnomalyPrelabelItem[];
};

export type AnomalyPrelabelOptions = {
  expected_revision: number;
  min_conf: number;
  target_classes: string[];
};

export type AnomalyPrelabelExport = {
  run_id: string;
  revision: number;
  accepted: number;
  written: number;
  objects: number;
  class_names: string[];
};

export type RunRecord = {
  index: number;
  filename: string;
  split: string;
  label: string;
  class_id?: number | null;
  bbox?: [number, number, number, number] | null;
  obj_index?: number | null;
  score?: number | null;
  short_px?: number | null;
};

export type EmbeddingPoint = RunRecord & { x: number; y: number; z: number };

export type VisualizationView = {
  model_id: string;
  method: ProjectionMethod;
  points: EmbeddingPoint[];
  embedding_shape: [number, number];
  embedding_finite: boolean;
  embedding_nonzero: boolean;
};

export type UmapReferenceStatus = {
  refitted: boolean;
  new_points: number;
};

export type DiagnosticResolution = 168 | 196 | 224 | 280 | 336 | 392 | 448;

export type DiagnosticHeadStatus = {
  status: "ready" | "not_ready" | "stale" | "incompatible";
  resolution: DiagnosticResolution;
  reason?: string;
  model_id?: string;
  unit?: VisualizeUnit;
  pooling?: string;
  classes?: string[];
  training_samples?: number;
  embedding_dim?: number;
  oof_available?: boolean;
  oof_balanced_accuracy?: number | null;
  oof_macro_f1?: number | null;
  oof_samples?: number;
  oof_folds?: number;
  oof_reason?: string;
  oof_limitations?: string;
  oof_per_class?: Record<string, { precision: number; recall: number; f1: number; support: number }>;
  sample_oof?: { actual: string; predicted: string; confidence: number; correct: boolean } | null;
  predicted_class?: string;
  predicted_probability?: number;
  actual_class?: string;
  probability_calibrated?: boolean;
  reused?: boolean;
};

export type DiagnosticScope = "object_crop" | "whole_image";

export type DiagnosticAttributionMethod = "global_channel" | "token_gradient_product";

type DiagnosticExplanationView = {
  score_mode: "signed" | "positive";
  display_scores: number[][];
  overlay_png_base64: string;
  overlay_full_strength_png_base64: string;
};

export type DiagnosticExplanationResult = DiagnosticExplanationView & {
  status: "ready";
  run_id: string;
  context_id: string;
  record_index: number;
  resolution: DiagnosticResolution;
  model_id: string;
  unit: VisualizeUnit;
  scope: DiagnosticScope;
  embedding_scope: DiagnosticScope;
  preprocessing: {
    original_size: [number, number];
    crop_bbox_px: [number, number, number, number] | null;
    keep_aspect: boolean;
    pad: number | null;
    pooling: string;
    checkpoint_id: string;
  };
  method: "attention" | "gradcam";
  attention_method: "last_layer_head_mean" | "single_head" | "rollout" | null;
  attribution_method: DiagnosticAttributionMethod | null;
  alternate_view?: DiagnosticExplanationView;
  grid: [number, number];
  patch_size: number;
  raw_scores: number[][];
  classes: string[];
  predicted_class: string | null;
  predicted_probability: number | null;
  probability_calibrated?: boolean;
  class_probabilities: { class_name: string; probability: number }[];
  source_sha256: string;
  input_size: [number, number];
  timing_s: number | null;
  cls_mass: number | null;
  model_input_png_base64: string;
  target_class?: string;
  target_score?: number;
  reference_class?: string;
  runner_up_class?: string;
  runner_up_probability?: number;
  probability_margin?: number;
  target_probability?: number;
  reference_probability?: number;
  is_predicted_target?: boolean;
  positive_mass?: number;
  negative_mass?: number;
  faithfulness?: Record<string, unknown>;
  head_diagnostics?: Record<string, unknown>;
  sample_oof?: Record<string, unknown> | null;
  warning: string;
  warnings: string[];
};

export type DiagnosticExplanationInput = {
  current_run_id: string;
  resolution: DiagnosticResolution;
  method: "attention" | "gradcam";
  scope?: DiagnosticScope;
  attention_method: "last_layer_head_mean" | "single_head" | "rollout";
  head_index: number | null;
  target_class: string | null;
  attribution_method?: DiagnosticAttributionMethod;
  display_mode: "signed" | "positive";
};

export type DiagnosticReference = {
  context_id: string;
  run_id: string;
  record_index: number;
  filename: string;
  label: string;
  split: string;
  unit: VisualizeUnit;
  model_id: string;
  object_index: number | null;
  bbox: [number, number, number, number] | null;
  source_sha256: string | null;
  status: "current" | "stale" | "incompatible";
  reason: string;
};

export type VisualizationRun = {
  mode: "classifier" | "detector";
  unit: VisualizeUnit;
  object_policy: ComparisonObjectPolicy | null;
  class_names: string[];
  model_id: string;
  method: ProjectionMethod;
  records: RunRecord[];
  points: EmbeddingPoint[];
  views: VisualizationView[];
  models: string[];
  methods: ProjectionMethod[];
  embedding_shapes: Record<string, [number, number]>;
  embedding_shape: [number, number];
  embedding_finite: boolean;
  embedding_nonzero: boolean;
  umap_reference: { enabled: boolean; by_model: Record<string, UmapReferenceStatus> };
  warnings: string[];
};

export type ClassSimilarityMetric = "margin" | "same" | "other";

export type ClassSimilarityNeighbor = {
  index: number;
  filename: string;
  label: string | null;
  cosine: number;
};

export type ClassSimilarityItem = {
  record_id: string;
  index: number;
  filename: string;
  label: string | null;
  split: string;
  bbox: [number, number, number, number] | null;
  obj_index: number | null;
  same: number | null;
  other: number | null;
  margin: number | null;
  rival_class: string | null;
  same_k: number;
  rival_k: number;
  status: string;
  reasons: string[];
  same_neighbors: ClassSimilarityNeighbor[];
  rival_neighbors: ClassSimilarityNeighbor[];
  tied_rival_count: number;
  tied_rival_classes: string[];
};

export type NeighborSource = "knn" | "consensus" | "adaptive" | "consensus_adaptive";
export type CleanLabRankingSource = NeighborSource | "oof";
export type CleanLabVote = {
  model: string; suggested: string | null; share: number | null; threshold: number; agrees: boolean;
};
export type CleanLabPriorityInfo = {
  models: string[]; required: number; adaptive: boolean; before: number; after: number;
  classes: Array<{label: string; count: number; before: number; after: number; thresholds: number[]}>;
};
export type LabelQualityResult = {
  run_id: string;
  model_id: string;
  unit: VisualizeUnit;
  k: number;
  record_count: number;
  classes: string[];
  confusion: number[][];
  counts: number[];
  mismatch_count: number;
  candidates: Array<{
    index: number;
    filename: string;
    own: string;
    suggested: string;
    suggested_frac: number;
    model_votes?: CleanLabVote[];
    is_priority?: boolean;
    agreeing_models?: number;
    own_frac: number;
    disagreement: number;
    bbox: [number, number, number, number] | null;
    obj_index: number | null;
  }>;
};

export type CleanLabDecision = "accept_suggestion" | "keep_original" | "relabel" | "defer" | "exclude";
export type CleanLabExportFormat = "csv" | "json" | "yolo_zip";
export type CleanLabExport = {
  schema_version: number; snapshot_id: string; export_version: string;
  zip_available: boolean; zip_blockers: Array<{code: string; message: string}>;
  counts: {
    records: number; reviewed: number; unreviewed: number; deferred: number;
    keep: number; relabel: number; exclude_object: number; exclude_image: number;
    images_before?: number; images_after?: number; boxes_before?: number; boxes_after?: number;
  };
  view: "all" | "changed"; total: number; offset: number; limit: number;
  rows: Array<{
    record_id: string; source_key: string; filename: string; split: string; obj_index: number | null;
    original_label: string; output_label: string | null; suggested_label: string | null;
    decision: CleanLabDecision | null; action: "keep" | "relabel" | "exclude_image" | "exclude_object";
    model_id: string | null; record_revision: number;
  }>;
};

export type CleanLabStatus = "unreviewed" | CleanLabDecision;
export type CleanLabCounts = Record<CleanLabStatus, number>;

type TrainingScope = "train_only" | "confirmed_unsplit";
export type CleanLabJob = {
  job_id: string; run_id: string; snapshot_id: string; model_id: string;
  completed_folds: number; total_folds: number;
  error: { code: string; message: string } | null;
} & ({ state: "queued" | "running" | "cancelling" | "cancelled" | "failed" } | {
  state: "completed"; ranking_id: string; algorithm_version: string; scope: TrainingScope;
  scored_count: number; candidate_count: number;
  corrected_count?: number; previous_count?: number; raw_count?: number;
  excluded_by_reason: { non_training: number; cross_split_duplicate: number; review_excluded?: number };
});

type SavedEvidence = {
  ranking_source: CleanLabRankingSource;
  ranking_id: string | null;
  k: number | null;
  label_quality: number | null;
  suggested_score: number | null;
  algorithm_version: string | null;
};

export type CleanLabSavedReview = SavedEvidence & {
  snapshot_id: string;
  record_id: string;
  decision: CleanLabDecision;
  original_label: string;
  suggested_label: string;
  resolved_label: string | null;
  model_id: string;
  updated_at: string;
  revision: number;
};

type NeighborCandidate = LabelQualityResult["candidates"][number];
export type CleanLabCandidate = {
  record_id: string;
  review: CleanLabSavedReview | null;
  rank: number;
  record_revision: number;
} & ((NeighborCandidate & {consensus: "tie" | "weak" | "majority"})
  | (Omit<NeighborCandidate, "suggested_frac" | "own_frac" | "disagreement">
    & {label_quality: number; suggested_score: number; consensus?: never}));

export type CleanLabCandidatePage = {
  priority?: CleanLabPriorityInfo;
  snapshot_id: string;
  unit: "image" | "object";
  total: number;
  offset: number;
  limit: number;
  first_unreviewed_offset: number | null;
  next_unreviewed_offset: number | null;
  anchor_offset?: number | null;
  ranking_source: CleanLabRankingSource;
  ranking_id: string;
  ranking_total: number;
  counts: CleanLabCounts;
  classes: string[];
  valid_labels: string[];
  candidates: CleanLabCandidate[];
};

export type CleanLabEvidenceItem = {
  bbox: [number, number, number, number] | null;
  record_id: string;
  index: number;
  filename: string;
  obj_index: number | null;
  label: string;
  cosine: number;
  in_vote: boolean;
  same_image: boolean;
};

export type CleanLabEvidence = {
  snapshot_id: string;
  ranking_id: string;
  record_id: string;
  record_revision: number;
  review: CleanLabSavedReview | null;
  effective_k: number;
  vote_counts: Record<string, number>;
  consensus: "tie" | "weak" | "majority";
  voters: CleanLabEvidenceItem[];
  own_examples: CleanLabEvidenceItem[];
  suggested_examples: CleanLabEvidenceItem[];
};

export type CleanLabHistoryItem = SavedEvidence & {
  record_id?: string;
  revision: number;
  action: string;
  decision: CleanLabDecision | null;
  original_label: string;
  suggested_label: string;
  resolved_label: string | null;
  model_id: string;
  updated_at: string | null;
  batch_id: string | null;
  restorable: boolean;
  can_restore: boolean;
};

export type CleanLabReviewListItem = {
  record_id: string;
  record_revision: number;
  updated_at: string;
  filename: string;
  index: number;
  obj_index: number | null;
  review: CleanLabSavedReview | null;
};

export type CleanLabBatchPlan = {
  preview_id: string;
  snapshot_id: string;
  model_id: string;
  ranking_source: CleanLabRankingSource;
  ranking_id: string;
  decision: CleanLabDecision;
  unit: "image" | "object";
  items: Array<{
    record_id: string; index: number; filename: string; obj_index: number | null;
    before_label: string; suggested_label: string; decision: CleanLabDecision;
    resolved_label: string | null; expected_revision: number; blocker: string | null;
  }>;
  blockers: Array<{ record_id: string; reason: string }>;
  can_commit: boolean;
};

export type ClassSimilarityBoxSummary = {
  label: string;
  n_total: number;
  n_scored: number;
  n_unscored: number;
  metric: ClassSimilarityMetric;
  q1?: number;
  median?: number;
  q3?: number;
  iqr?: number;
  whisker_low?: number;
  whisker_high?: number;
};

export type ClassSimilarityScatterItem = {
  record_id: string;
  index: number;
  label: string | null;
  value: number;
  jitter: number;
};

export type ClassSimilarityResult = {
  analysis_key: string;
  run_id: string;
  model_id: string;
  unit: VisualizeUnit;
  k: number;
  analysis_split: string;
  source_status: string;
  summary: {
    input_count: number;
    valid_count: number;
    excluded_count: number;
    per_class_counts: Record<string, number>;
  };
  summaries: Record<ClassSimilarityMetric, ClassSimilarityBoxSummary[]>;
  scatter_items: Record<ClassSimilarityMetric, ClassSimilarityScatterItem[]>;
  items: ClassSimilarityItem[];
};

export type ClassSimilarityJob = {
  job_id: string;
  run_id: string;
  state: JobStatus["state"];
  done: number;
  total: number;
  percent: number;
  result: ClassSimilarityResult | null;
  error: JobStatus["error"];
  can_cancel: boolean;
};

export type ClassSimilarityPolicy = { mode: "threshold" | "none" | "all_eligible"; threshold: number | null; comparator: "lt"; score: "margin" };

export type ClassSimilarityEvaluationPreview = {
  policy: ClassSimilarityPolicy;
  summary: { eligible_n: number; candidate_n: number; unscorable_n: number; ratio: number | null; per_class: Array<Record<string, unknown>>; input_count: number };
  evaluation: { evaluation_id: string; evaluation_version: number; purpose: "tuning" | "heldout"; truth_digest: string; frozen_ids: string[]; pending_n: number } | null;
  frozen_policy: { policy_id: string; created_at: string; policy: ClassSimilarityPolicy; analysis_key: string; score_protocol_key: string; tuning_evaluation_key: string | null; tuning_ids: string[]; tuning_group_ids: string[] } | null;
  counts: {
    status: string; unavailable_reason: string | null; coverage: number | null;
    e0_n: number; e_n: number; known_incorrect_n: number; unknown_n: number; unscorable_in_e0: number;
    tp: number | null; fp: number | null; fn: number | null; tn: number | null;
    precision: number | null; recall: number | null; confusion_ids: Record<string, string[]>;
  } | null;
  workload_curve: Array<{ t: number | null; mode: string; candidate_n: number; label?: string | null }>;
  precision_recall_curve: Array<{ threshold: number | null; precision: number; recall: number; tp: number; fp: number; fn: number }>;
};

export type CoverageRun = {
  run_id: string;
  unit_run_ids?: Partial<Record<VisualizeUnit, string>>;
  model_id: string;
  unit: VisualizeUnit;
  available_units?: VisualizeUnit[];
  class_names: string[];
  dataset_summary?: CoverageDatasetSummary;
  object_policy: ComparisonObjectPolicy | null;
  method: ProjectionMethod;
  requested_method: ProjectionMethod;
  dimension: 2 | 3;
  records: RunRecord[];
  points: EmbeddingPoint[];
  embedding_shape: [number, number];
  k: number;
  sparsity: number[];
  sparse_threshold: number;
  sparse_count: number;
  sparse_percentile: number;
  warnings: string[];
};

export type CoverageDatasetSummary = {
  kind: "classification" | "detection";
  class_source?: string;
  image_count: number;
  object_count: number | null;
  class_count: number;
  classes: Array<{ label: string; count: number }>;
  missing_classes: string[];
  imbalance_ratio: number | null;
};

export type CoverageUnit = VisualizeUnit | "auto";

export type CoverageObjectViewInput = {
  class_label?: string | null;
  min_short_px?: number;
  confidence_min?: number;
  confidence_max?: number;
  method: ProjectionMethod;
  dimension: 2 | 3;
  k: number;
  block_k: number;
};

export type CoverageClassSummary = {
  label: string;
  count: number;
  analyzable: boolean;
  sparse_count: number;
  max_sparsity: number;
};

export type CoverageBlockSummary = {
  block_id: number;
  count: number;
  mean_sparsity: number;
};

export type CoverageObjectView = {
  class_label: string | null;
  method: ProjectionMethod;
  requested_method: ProjectionMethod;
  dimension: 2 | 3;
  records: RunRecord[];
  points: Array<EmbeddingPoint & { block_id?: number }>;
  k: number;
  sparsity: number[];
  sparse_threshold: number;
  sparse_count: number;
  sparse_percentile: number;
  class_summary: CoverageClassSummary[];
  block_k: number;
  blocks: CoverageBlockSummary[];
  has_confidence: boolean;
  warnings: string[];
};

export type CoverageCandidateRole = "pool" | "reference";

export type CoverageCandidateViewInput = {
  role: CoverageCandidateRole;
  class_label: string | null;
  min_short_px: number;
  confidence_min: number;
  confidence_max: number;
  method: ProjectionMethod;
  dimension: 2 | 3;
  k: number;
  limit: number;
  block_id?: number | null;
  block_k?: number;
};

export type CoverageCandidatePoint = EmbeddingPoint & {
  score: number | null;
  provisional_label: string;
  role: CoverageCandidateRole;
};

export type CoverageCandidateWorkRecord = RunRecord & {
  score: number;
  provisional_label: string;
};

export type CoverageClassGap = {
  label: string;
  main_count: number;
  candidate_count: number;
  uncovered_count: number;
  state: "missing" | "sparse" | "covered";
};

export type CoverageCandidateView = {
  role: CoverageCandidateRole;
  class_label: string | null;
  method: ProjectionMethod;
  requested_method: ProjectionMethod;
  dimension: 2 | 3;
  main_count: number;
  candidate_count: number;
  main_points: EmbeddingPoint[];
  candidate_points: CoverageCandidatePoint[];
  main_sparsity: number[];
  main_sparse_threshold: number;
  main_sparse_count: number;
  main_sparse_percentile: number;
  block_id: number | null;
  k: number;
  radius: number | null;
  recall: number | null;
  uncovered_count: number;
  work_indices: number[];
  work_scores: Record<number, number>;
  work_records: CoverageCandidateWorkRecord[];
  labeling_view_id: string | null;
  block_view_id: string | null;
  class_gaps: CoverageClassGap[];
  warnings: string[];
};

export type CoverageCandidateHandoff = {
  handoff_id: string;
  task: "fresh";
  source: "gap_filler" | "reference";
  sent: number;
  round_id: string;
  skipped_handled: number;
  saved_to_local_inbox: boolean;
};

export type CoverageRootCauses = {
  sample_count: number;
  sparse_count: number;
  add_data_count: number;
  physical_limit_count: number;
  causes: Array<{ cause: string; count: number }>;
};

export type AddCoverageCandidateCurationResult = {
  added: number;
  skipped: number;
  items: CurationItem[];
  total: number;
  journal_recorded: boolean | null;
};

export type CoverageProjectionResult = {
  method: ProjectionMethod;
  requested_method: ProjectionMethod;
  dimension: 2 | 3;
  points: EmbeddingPoint[];
  warnings: string[];
};

export type GroupDiffRegion = {
  rank: number;
  peak_z: number;
  mean_z: number;
  stability: number;
  pct: number;
  text: string;
  bbox_px: [number, number, number, number];
  good_count: number;
  bad_count: number;
};

export type GroupDiffRun = {
  run_id: string;
  grid: [number, number];
  score_map: number[][];
  z_map: number[][];
  stability_map: number[][];
  verdict: boolean;
  p_global: number;
  threshold_z: number;
  regions: GroupDiffRegion[];
  n_good: number;
  n_bad: number;
  skipped: { unreadable: number; grid: number };
  alignment_warning: boolean;
  warn_msgs: string[];
  meta: { model: string; target_res: number; n_perm: number; alpha: number; stab_q: number; seed: number; top_k: number };
  bases_good: string[];
  bases_bad: string[];
  base_good_index: number;
  base_bad_index: number;
};

export type GroupDiffPca = { xy_good: number[][]; xy_bad: number[][]; evr: number[] };

export type CoverageSparsityResult = {
  k: number;
  scores: number[];
  threshold: number;
  sparse_count: number;
  sparse_percentile: number;
};

export type CompletenessAxis = "label" | "split" | "brightness" | "contrast" | "sharpness" | "aspect";
export type CompletenessFrequency = "高" | "中" | "低" | "不適用";

export type CoverageCompletenessInput = {
  axis_x: CompletenessAxis;
  axis_y: CompletenessAxis;
  bins: number;
  t_abs: number;
  d_star: number;
  frequencies: Array<{ x: number; y: number; frequency: CompletenessFrequency }>;
};

export type CoverageCompletenessCell = {
  x: number;
  y: number;
  x_label: string;
  y_label: string;
  n: number;
  d: number;
  t: number;
  state: "空" | "缺" | "偏缺" | "健康" | "假完整" | "過多" | "不適用";
  sample_indices: number[];
  shortfall?: number;
};

export type CoverageCompletenessResult = {
  run_id: string;
  axis_x: CompletenessAxis;
  axis_y: CompletenessAxis;
  labels_x: string[];
  labels_y: string[];
  bins: number;
  t_abs: number;
  d_star: number;
  calibrated: boolean;
  frequency_classes: Array<{ x: number; y: number; frequency: CompletenessFrequency }>;
  cells: CoverageCompletenessCell[];
  health: {
    coverage_health: number;
    counts: Record<string, number>;
    gini: number;
    fake_ratio: number;
    top_gaps: CoverageCompletenessCell[];
  };
};

export type CoverageCompletenessCandidate = {
  index: number;
  filename: string;
  split: string;
  label: string;
  distance: number;
};

export type CoverageCompletenessCandidateResult = {
  run_id: string;
  query_id: string;
  cell: { x: number; y: number };
  items: CoverageCompletenessCandidate[];
  total: number;
};

export type KMeansCenter = {
  block_id: number;
  x: number;
  y: number;
  z: number;
  count: number;
};

export type KMeansBlocks = {
  k: number;
  centers: KMeansCenter[];
  points: Array<EmbeddingPoint & { block_id: number }>;
  block_id: number | null;
  drilldown_points: EmbeddingPoint[];
};

export type KMeansBlocksInput = {
  model_id: string;
  method: ProjectionMethod;
  k: number;
  label_filter?: string | null;
  split_filter?: string | null;
  min_short_px?: number;
  confidence_min?: number;
  confidence_max?: number;
  block_id?: number | null;
};

export type SimilarSearchResult = {
  query_index: number;
  model_id: string;
  results: Array<{ index: number; distance: number }>;
};

export type TextSearchResult = {
  query: string;
  model_id: string;
  results: Array<{ index: number; distance: number }>;
};

export type DuplicateScanInput = {
  method: "phash" | "embedding";
  model_id?: string;
  max_hamming: number;
  max_distance: number;
  cross_split_only: boolean;
  max_pairs?: number;
};

export type DuplicateScanResult = {
  method: "phash" | "embedding";
  model_id: string | null;
  cross_split_only: boolean;
  results: Array<{ left_index: number; right_index: number; distance: number }>;
};

export type DuplicateLabelingHandoffResult = {
  handoff_id: string;
  task: string;
  sent: number;
  pair_count: number;
  skipped_handled: number;
  skipped_pairs: number;
  round_id: string;
  created_round: boolean;
  saved_to_local_inbox: boolean;
};

export type RankingMetric = "outlier" | "disagreement";
export type RankingResult = {
  model_id: string;
  metric: RankingMetric;
  k: number;
  score_direction: "descending";
  interpretation: string;
  results: Array<{ rank: number; index: number; score: number }>;
};

export type LabelDisagreementView = {
  model_id: string;
  k: number;
  scores: number[];
  pairs: Array<[number, number]>;
};

export type CompareUnit = "whole" | "object";
export type ComparisonRecord = {
  index: number;
  filename: string;
  label: string;
  source_id: string;
  class_id: number | null;
  bbox: [number, number, number, number] | null;
  score: number | null;
  short_px: number | null;
};

export type DriftRow = {
  label: string;
  a_count: number;
  b_count: number;
  drift: number;
};

export type ComparisonRun = {
  unit: CompareUnit;
  model: string;
  name_a: string;
  name_b: string;
  records_a: ComparisonRecord[];
  records_b: ComparisonRecord[];
  rows: DriftRow[];
  a_only: Record<string, number>;
  b_only: Record<string, number>;
  policy: ComparisonObjectPolicy | null;
  policy_source: "automatic" | "manual" | null;
  autotune_rows: Array<{
    policy: ComparisonObjectPolicy;
    macro_purity: number | null;
    buckets: Record<string, { n: number; purity: number | null }>;
  }>;
  warnings: string[];
};

export type ComparisonJobStatus = JobStatus & {
  tuning_result?: {
    policy: ComparisonObjectPolicy;
    autotune_rows: ComparisonRun["autotune_rows"];
    warnings: string[];
    group: "A" | "B";
  };
};

export type ComparisonPoint = {
  group: "A" | "B";
  index: number;
  filename: string;
  label: string;
  x: number;
  y: number;
  z: number;
};

export type ComparisonProjection = {
  label: string;
  method: ProjectionMethod;
  requested_method: ProjectionMethod;
  dimension: 2 | 3;
  points: ComparisonPoint[];
  warnings: string[];
  a_count: number;
  b_count: number;
};

export type ComparisonBlockCenter = { block_id: number; count: number; x: number; y: number; z: number };
export type ComparisonBlocks = { centers: ComparisonBlockCenter[]; drilldown_points: ComparisonPoint[] };

export type ComparisonJobInput = {
  folders_a: string[];
  folder_grant_ids_a?: Array<string | null>;
  folders_b: string[];
  folder_grant_ids_b?: Array<string | null>;
  model_id: string;
  unit: CompareUnit;
  class_names?: string[];
  object_policy?: ComparisonObjectPolicy;
  tune_only?: boolean;
};

export type ComparisonCurationSelection = { group: "A" | "B"; index: number };

export type CurationItem = {
  id: string;
  index: number;
  filename: string;
  label: string;
  split: string;
  sha256: string;
  source: string;
  score: number | null;
  reason: string;
  level: "image" | "object";
  bbox?: [number, number, number, number] | null;
  obj_index?: number | null;
  added_at: string;
};

export type CurationItemsResponse = { items: CurationItem[]; total: number; image_issues?: Record<string, { thumbnail: string | null; original: string | null }> };
export type CurationModeSnapshotResponse = { snapshot_id: string; cleared: number; total: number };
export type RunImageDetails = {
  curation_id: string;
  in_curation: boolean;
  manifest: {
    sha256: string;
    phash: string | null;
    size: number;
    captured_at: string;
    embedding_refs: Record<string, number> | null;
  } | null;
};
export type CurationJournalEntry = { id: string; ts: string; reason: string; n: number };
export type CurationJournal = { entries: CurationJournalEntry[]; total: number };
export type AddCurationResponse = CurationItemsResponse & { added: number; skipped: number };
export type CurationSubsetOptions = {
  source: string;
  destination: string;
  destination_folder_grant_id?: string | null;
  mode: "copy" | "symlink" | "manifest-only";
  on_exists: "skip" | "rename" | "overwrite";
};
export type CurationSubsetPreview = {
  selected: number;
  available: number;
  unique_images: number;
  deduplicated: number;
  missing: number;
  missing_filenames: string[];
  corrupt: number;
  corrupt_filenames: string[];
  label_files: number;
  object_items: number;
  preview_token: string;
  destination_safe: boolean;
};
export type CurationSubsetExport = {
  exported: number;
  skipped: number;
  deduplicated: number;
  unresolved: number;
  corrupt: number;
  warnings: number;
  errors: number;
  issues: {
    severity: "error" | "warning" | "unresolved" | "corrupt" | "skipped";
    code: string;
    filename?: string;
    line?: number;
  }[];
  annotations_preserved: number;
  partial: boolean;
  training_warning: string;
};

export type CurationHandoffPreview = {
  selected: number;
  available: number;
  unavailable: number;
  unique_images: number;
  deduplicated: number;
  new_images: number;
  handled_images: number;
  sendable_images: number;
  skipped_handled: number;
};
export type CurationHandoffResult = {
  handoff_id: string;
  task: string;
  sent: number;
  deduplicated: number;
  skipped_handled: number;
  round_id: string;
  created_round: boolean;
  saved_to_local_inbox: boolean;
};
export type ActiveLearningRound = {
  round_id: string;
  ts: string;
  strategy: string;
  params: Record<string, unknown>;
  tool: string;
  note: string;
  batches: Array<{ batch_id: string; n_sent: number }>;
  n_sent: number;
  readbacks: Array<Record<string, unknown>>;
  n_labeled: number;
  n_changed: number;
  metrics: Array<{ name: string; value: number | null; source: string; ts: string }>;
  evaluations: DetectionEvaluationRoundReport[];
};
export type DetectionEvaluationRoundReport = {
  evaluation_id: string;
  ts: string;
  parameters: { iou_thresh: number; conf_thresh: number; class_aware: boolean };
  summary: {
    overall: Omit<DetectionEvaluationClass, "class_name">;
    per_class: DetectionEvaluationClass[];
    escape_count: number;
    confusion: Array<{ ground_truth: string; predicted: string; count: number }>;
    gray_gt_count: number;
    consensus_gt_count: number | null;
    image_count: number;
    prediction_image_count: number;
    used_consensus: boolean;
    warnings: DetectionEvaluation["warnings"];
  };
};
export type ActiveLearningRoundsResponse = {
  rounds: ActiveLearningRound[];
  orphan_events: Array<Record<string, unknown>>;
};
export type ProbeEvaluationResult = {
  round_id: string;
  model_id: string;
  acc: number;
  macro_f1: number;
  per_class: Record<string, { n: number; recall: number }>;
  n_train: number;
  n_test: number;
  classes: string[];
};
export type LearningCurveAdvice = {
  metric_name: string;
  xs: number[];
  ys: number[];
  advice: { status: "insufficient" | "improving" | "plateau"; slope_per_100: number | null; reason: string };
};
export type LabelingHandoff = {
  handoff_id: string;
  source: string;
  task: string;
  created_at: string;
  status: string;
  n_total: number | null;
  n_annotated: number | null;
  n_applied?: number;
  can_recover_round?: boolean;
};
export type LabelingHandoffsResponse = { items: LabelingHandoff[] };
export type LabelingReadbackResult = {
  handoff_id: string;
  run_id: string;
  round_id: string | null;
  n_labeled: number;
  n_changed: number;
  complete: boolean;
  annotator: string;
  orphan_round: boolean;
  changes: Array<{ filename: string | null; old_label: string | null; new_label: string | null }>;
};
export type ReadbackAuditResponse = {
  summary: { n_events: number; n_images: number; by_new_label: Record<string, number> };
  events: Array<{
    ts: string; sha256: string; filename: string; old_label: string; new_label: string;
    batch_id: string; round_id: string; annotator: string;
  }>;
};

export type FalsePositiveSource = {
  id: string;
  sha256: string;
  name: string;
  kind: "original" | "screenshot" | "reference";
  size: [number, number];
  added_at: string;
};

export type FalsePositiveRegion = {
  id: string;
  source_id: string;
  roi: [number, number, number, number];
  label: string;
  score: number | null;
  prediction_id: string;
  external_target?: { run_id: string; output_index: number; class: string };
  origin: string;
  withdrawn?: boolean;
  review: {
    verdict: "pending" | "normal" | "defect" | "disputed" | "insufficient";
    reviewer: string;
    reason: string;
    at: string;
  };
};

export type FalsePositiveSearchRow = {
  id: string;
  sha256: string;
  name: string;
  category: "normal" | "defect" | "history";
  roi: [number, number, number, number];
  similarity: number;
  reason: string;
  label_status: string;
  source_kind: string;
  source: FalsePositiveSource;
  label_conflict: boolean;
  evidence_id: string;
  external_model?: string;
  historical_case?: string;
  historical_revision?: number;
  dataset_id?: string;
  dataset_name?: string;
  review?: { verdict: string; reviewer: string; reason: string; at: string };
};

export type FalsePositiveSearchSourceSummary = {
  folder_name?: string;
  n_files?: number;
  n_regions?: number;
  truncated: boolean;
  label_status: string;
  folder_sha256?: string | null;
  dataset?: { id: string; name: string; n_files: number; truncated: boolean; label_status: string };
};

export type FalsePositiveSearch = {
  id: string;
  at: string;
  query_item_id: string;
  query_sha256: string;
  query_roi: [number, number, number, number];
  candidate_scope: "whole_image" | "same_roi";
  recipe: Record<string, unknown>;
  sources: Record<"normal" | "defect" | "history", FalsePositiveSearchSourceSummary>;
  groups: Record<"normal" | "defect" | "history", FalsePositiveSearchRow[]>;
  skipped: Array<{ name: string; category: string; reason: string }>;
  skipped_total: number;
  query_revision_stale?: boolean;
  top_k: number;
  limit_per_source: number;
};

export type FalsePositiveComparisonFolders = {
  normal_folder: string;
  defect_folder: string;
  normal_folder_grant_id: string | null;
  defect_folder_grant_id: string | null;
};

export type FalsePositiveComparisonJob = {
  id: string;
  item_id: string;
  state: "queued" | "running" | "succeeded" | "failed" | "cancelled" | "interrupted";
  progress: number;
  stage: string;
  search_id?: string;
  error?: string;
  required_folders: Array<"normal" | "defect">;
};

export type FalsePositiveCandidate = {
  id: string;
  source: FalsePositiveSource;
  roi: [number, number, number, number];
  reason: string;
  reference_category: "normal" | "defect" | "history";
  evidence_id: string;
  similarity: number;
  label_status: string;
  review: FalsePositiveRegion["review"];
  withdrawn?: boolean;
};

export type FalsePositiveClaim = {
  id: string;
  kind: "fact" | "hypothesis" | "action";
  text: string;
  refs: string[];
  at: string;
  updated_at?: string;
  authorship: "engineer";
  evidence_id?: string;
  needs_review?: boolean;
  review_reason?: string;
};

export type FalsePositiveBatch = {
  id: string;
  candidate_ids: string[];
  round_id: string;
  at: string;
  case_revision: number;
  training_export: false;
  unique_images: number;
};

export type ExternalYoloRuntimeId = "legacy-8.3.203" | "modern-8.4.142";
export type ExternalYoloHead = "one_to_many" | "one_to_one";
export type FalsePositiveExternalAsset = { sha256: string; name: string; format: "onnx" | "pt"; size: number };
export type ExternalModelWeightAttachment = {
  role: "deployment" | "gradient";
  asset: FalsePositiveExternalAsset;
  available: boolean;
};
export type ExternalYoloInspection = {
  model_sha256: string;
  runtime_id: ExternalYoloRuntimeId;
  runtime_release: string;
  head_path: ExternalYoloHead;
  family: string;
  class_names?: string[];
  available_head_paths?: ExternalYoloHead[];
  default_config: Record<string, unknown>;
};

export type FalsePositiveExternalProfile = {
  schema_version: number;
  id: string;
  revision: number;
  latest_revision: number;
  name: string;
  created_at: string;
  asset: FalsePositiveExternalAsset;
  config: Record<string, unknown>;
  gradient_asset?: FalsePositiveExternalAsset | null;
  gradient_config?: Record<string, unknown> | null;
  inspection?: ExternalYoloInspection | null;
  gradient_inspection?: ExternalYoloInspection | null;
  legacy?: boolean;
  archived?: boolean;
  metadata?: { station_name?: string; machine_rules?: string };
};

export type FalsePositiveExternalRun = {
  reported_comparisons?: Array<{ evidence_id: string; status: string; reason?: string; scope?: string; reported_count?: number; current_count?: number; matched_count?: number }>;
  id: string;
  at: string;
  case_id: string;
  source_id: string;
  source_context_id: string;
  source_kind: "original" | "screenshot" | "reference";
  profile_id: string;
  profile_revision: number;
  profile_name: string;
  profile_asset_sha256: string;
  image_sha256: string;
  contract: Record<string, unknown>;
  contract_id: string;
  runtime: { name: string; version: string; provider: string };
  input_sha256: string;
  output_sha256: string;
  input_shape: number[];
  output_shape: number[];
  prediction: {
    task: "classification" | "detection";
    alarm: boolean;
    class?: string;
    score?: number;
    decision?: string;
    scores?: Record<string, number>;
    detections: Array<{ class: string; score: number; box: [number, number, number, number]; output_index?: number }>;
    candidates?: Array<{ class: string; score: number; box: [number, number, number, number]; output_index?: number }>;
    candidate_count?: number;
    candidate_json_truncated?: boolean;
    raw_candidates_available?: boolean;
    nms_applied?: boolean;
  };
  geometry: Record<string, unknown>;
  parity: { status: "matched" | "mismatched" | "unavailable"; reasons: string[]; score_atol: number; box_atol: number };
  evidence_id: string;
};

export type ExternalModelTrial = {
  id: string;
  state: "queued" | "running" | "succeeded" | "failed" | "cancelled" | "interrupted";
  progress: number;
  created_at: string;
  profile_revision: number;
  case_id: string | null;
  source: FalsePositiveSource;
  published_case_id: string | null;
  error: string | null;
};
export type ExternalModelTrialResult = {
  run: Omit<FalsePositiveExternalRun, "case_id" | "evidence_id">;
  source: FalsePositiveSource;
};
export type ExternalModelTrialPublication = { case: FalsePositiveCase; run_id: string; source_id: string };

export type DetectorAttributionSettings = {
  method: "positive" | "signed";
  fractions: number[];
  controls: number;
  scalar: "confidence" | "class";
  randomization: boolean;
  mask_sha256?: string | null;
};

export type DetectorAttributionRequest = Omit<DetectorAttributionSettings, "mask_sha256"> & {
  expected_revision: number;
  mask_base64?: string;
};

export type DetectorAttributionJob = {
  id: string;
  state: "queued" | "running" | "succeeded" | "failed" | "cancelled" | "interrupted";
  stage: string;
  progress: number;
  error?: string | null;
  settings: DetectorAttributionSettings;
  result?: Record<string, unknown> | null;
  published_evidence_id?: string | null;
};

export type DetectorAttributionContext = {
  case_revision: number;
  case_id: string;
  case_title: string;
  item_id: string;
  label: string;
  roi: [number, number, number, number];
  source: Pick<FalsePositiveSource, "id" | "name" | "kind" | "size" | "sha256"> | null;
  run_id: string | null;
  target_identity?: string;
  target: { output_index: number; class_name: string; score: number } | null;
  profile: { id: string; revision: number; name: string; family: string | null; latest_revision: number | null } | null;
  availability: "ready" | "target_missing" | "gradient_missing" | "runtime_unavailable" | "target_invalid";
  message: string;
  jobs: DetectorAttributionJob[];
};

export type DetectorQuestion = "class_score" | "box_localization" | "postprocessing" | "machine_alarm";
export type DetectorPreservationVerdict = "uncertain" | "preserved" | "changed";

export type DetectorAssessment = {
  case_revision: number;
  question: DetectorQuestion;
  questions: { value: DetectorQuestion; label: string; needs?: string | null }[];
  saved_evidence_id: string | null;
  variant_sha256: string[];
  review: { status: DetectorPreservationVerdict | "unconfirmed"; reviewer: string; evidence_id: string | null } | null;
  summary_text: string | null;
  status?: "supports" | "opposes" | "unstable" | "inconclusive";
  observations: { text: string; evidence_ids: string[]; modified_sha256: string | null }[];
};

export type FalsePositiveEvaluation = {
  id: string;
  at: string;
  dataset_fingerprint: string;
  manifest: Record<string, unknown>;
  baseline_profile?: { id: string; revision: number; name: string; asset_sha256: string };
  candidate_profile?: { id: string; revision: number; name: string; asset_sha256: string };
  baseline_identity: Record<string, unknown>;
  candidate_identity: Record<string, unknown>;
  baseline: {
    normal_images: number; defect_images: number; false_alarms: number; misses: number;
    false_alarm_rate: number | null; miss_rate: number | null; abstentions: number;
    groups: Record<string, Record<string, number>>;
    detection: { tp: number; fp: number; fn: number; iou: number; precision: number | null; recall: number | null } | null;
  };
  candidate: FalsePositiveEvaluation["baseline"];
  gate: { status: string; reasons: string[]; policy: Record<string, number> };
  per_image: Array<Record<string, unknown>>;
  limitation: string;
  evidence_id: string;
};

export type FalsePositiveEvaluationJob = {
  id: string;
  state: "queued" | "running" | "succeeded" | "failed" | "cancelled" | "interrupted";
  progress: number;
  stage: string;
  dataset_fingerprint: string;
  evaluation_id?: string;
  error?: string;
};

export type FalsePositiveTrainingExport = {
  id: string;
  at: string;
  case_id: string;
  case_revision: number;
  format: "yolo_detection";
  class_names: string[];
  complete_images_declared: true;
  reviewer: string;
  reason: string;
  image_sha256: string[];
  n_images: number;
  n_boxes: number;
  n_negative_images: number;
  zip_file: string;
  provenance: Array<Record<string, unknown>>;
  evidence_id: string;
};

export type FalsePositiveEffortMeasurement = {
  study_id: string; pair_id: string; case_group: string; reviewer: string; quality_reviewer: string;
  setup_minutes: number; active_minutes: number; waiting_minutes: number;
  repeated_inputs: number; wrong_target_rework: number; evidence_returns: number;
  quality_errors: number; unsupported_claims: number;
  condition: "原有流程" | "LV 查案流程"; order: 1 | 2; completed: boolean; quality_reviewed: boolean;
};
export type FalsePositiveEffortComparison = {
  pairs: Array<{ study_id: string; pair_id: string; case_group: string; reviewer: string;
    active_minutes_difference: number; waiting_minutes_difference: number; quality_not_worse: boolean }>;
  matched_pairs: number; excluded: Array<{ index: number; reason: string }>;
  mean_active_minutes_difference: number | null; quality_not_worse_pairs: number; order_balanced: boolean;
};

export type FalsePositiveCase = {
  schema_version: number;
  id: string;
  revision: number;
  created_at: string;
  updated_at: string;
  title: string;
  description: string;
  sources: FalsePositiveSource[];
  items: FalsePositiveRegion[];
  candidates: FalsePositiveCandidate[];
  searches: FalsePositiveSearch[];
  claims: FalsePositiveClaim[];
  batches: FalsePositiveBatch[];
  external_runs: FalsePositiveExternalRun[];
  evaluations: FalsePositiveEvaluation[];
  training_exports: FalsePositiveTrainingExport[];
  reply_status: "draft" | "replied";
  cause_status: "unknown" | "hypothesis";
  improvement_status: string;
  model_profile?: { id: string; revision: number } | null;
  runtime_profiles?: { baseline?: { class_names?: string[]; normal_classes?: string[] }; candidate?: { class_names?: string[]; normal_classes?: string[] } };
  evaluation_profile_defaults?: { baseline: { id: string; revision: number }; candidate: { id: string; revision: number } };
  effort_minutes: number;
  reply_revisions?: Array<{ text: string; evidence_ids: string[]; image_ids: string[]; relations: Record<string, "support" | "opposition" | "pending">; reply_status?: "draft" | "replied"; created_at: string; reply_snapshot?: { sha256: string } }>;
  effort_log?: Array<{ at: string; minutes: number; mode: "add" | "set"; note: string }>;
  effort_measurements?: Array<Partial<FalsePositiveEffortMeasurement> & { at?: string; withdrawn?: boolean; corrections?: Array<{ at: string; action: string; reason: string }> }>;
  external: {
    model_id: string;
    threshold: string;
    raw_output: string;
    replay_status: "not_replayed";
  };
  evidence: Array<Record<string, unknown>>;
  attributions?: Array<Record<string, unknown>>;
};

export type FalsePositiveCasesResponse = { items: FalsePositiveCase[]; total: number };

export type FalsePositiveSourceInput = {
  source_kind: "original" | "screenshot";
} & (
  | { source_name: string; source_base64: string }
  | { local_image_path: string; source_folder?: string; source_folder_grant_id?: string }
);

const localErrorZh: Record<string, string> = {
  CLEANLAB_STALE_SOURCE: "來源或分析已變更，請重新分析後再覆核。",
  CLEANLAB_STALE_RANKING: "排名已變更，請返回清單重新載入，若使用本機模型請重新訓練。",
  NATIVEAPP_HOST_UNAVAILABLE: "無法連線到 NativeApp 的資料夾授權服務。請重新開啟 LV 並選取資料夾。",
  FOLDER_GRANT_REJECTED: "NativeApp 無法驗證此資料夾的授權。請用「從裝置選擇資料夾」重新選取。",
  FOLDER_GRANT_REQUIRED: "請使用 NativeApp 的資料夾選擇器，為每個資料夾授權。",
  FOLDER_GRANT_MISMATCH: "此資料夾與 NativeApp 的授權不符，請重新選取。",
};

type LocalApiFailure = {
  code?: unknown;
  message?: unknown;
  error?: unknown;
  detail?: string | { code?: unknown; message?: unknown };
};

function localApiError(payload: LocalApiFailure | null, fallback: string): Error {
  const detail = payload?.detail;
  const code = payload?.code ?? (typeof detail === "object" ? detail?.code : undefined);
  if (document.documentElement.lang !== "en" && typeof code === "string" && localErrorZh[code]) {
    return new Error(localErrorZh[code]);
  }
  const message = [payload?.message, typeof detail === "string" ? detail : detail?.message, payload?.error]
    .find((value): value is string => typeof value === "string" && Boolean(value.trim()));
  return new Error(message ?? fallback);
}

function detectorAttributionPath(caseId: string, itemId: string, jobId?: string) {
  const region = `/api/v1/fp-cases/${encodeURIComponent(caseId)}/regions/${encodeURIComponent(itemId)}/detector-attribution`;
  return jobId ? `${region}/jobs/${encodeURIComponent(jobId)}` : region;
}

const investigationApi = /^\/api\/v1\/(?:fp-cases|fp-case-work-log|fp-reference-datasets|external-model-assets|external-model-profiles|external-model-runtimes|investigation)(?:\/|[?]|$)/;
export type FalsePositiveWorkLogItem = {
  id: string; case_id: string | null; item_id: string | null; created_at: string; progress: number;
  source_id: string | null; profile_id: string | null; legacy: boolean; can_change: boolean; requires_folders: boolean; required_folder_kinds?: Array<"normal" | "defect">; error: string | null;
  task: "inference" | "trial" | "inspection" | "comparison" | "evaluation" | "experiment" | "batch" | "attribution";
  state: "queued" | "running" | "succeeded" | "failed" | "cancelled" | "interrupted";
  publication: "not_published" | "published" | "conflict";
};
export type FalsePositiveWorkLogDetail = {
  item: FalsePositiveWorkLogItem; result: Record<string, unknown>; artifacts: Array<{ id: string; label: string }>;
};
export function investigationWorkspaceId() {
  return new URLSearchParams(window.location.search).get("inv_workspace");
}
export function guardInvestigationWorkspace() {
  const startingWorkspace = investigationWorkspaceId();
  return () => {
    if (startingWorkspace !== investigationWorkspaceId()) throw new Error("已切換工作區。請回原工作區重新送出這項操作。");
  };
}
export function localApiUrl(path: string) {
  const base = window.NATIVEAPP_LOCAL_API || "";
  const workspace = investigationWorkspaceId();
  return base + path + (investigationApi.test(path) && workspace
    ? `${path.includes("?") ? "&" : "?"}inv_workspace=${encodeURIComponent(workspace)}` : "");
}
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(localApiUrl(path), {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const action = document.documentElement.lang === "en" ? "Local request failed" : "本機請求失敗";
    const error = localApiError(body, `${action}（${response.status}）`);
    Object.assign(error, { status: response.status, payload: body });
    throw error;
  }
  return body as T;
}

export async function requestLabelingHandoff<T extends { handoff_id: string }>(path: string, input: object): Promise<T> {
  const result = await request<T>(path, { method: "POST", body: JSON.stringify(input) });
  window.dispatchEvent(new CustomEvent("lv-labeling-sent", { detail: result.handoff_id }));
  // The portal handles this existing command when LV is hosted inside it.
  if (window.top && window.top !== window) {
    window.top.postMessage({ source: "cim-platform", type: "OPEN_TOOL",
      payload: { toolId: "sheet-annotation", handoffId: result.handoff_id }, timestamp: new Date().toISOString() }, "*");
  }
  return result;
}

async function uploadFile<T>(path: string, file: File): Promise<T> {
  const response = await fetch(localApiUrl(path), {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: file,
  });
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const action = document.documentElement.lang === "en" ? "Could not import the ONNX model" : "ONNX 模型匯入失敗";
    throw localApiError(body, `${action}（${response.status}）`);
  }
  return body as T;
}

function externalModelTrialPath(profileId: string, trialId?: string) {
  const profile = "/api/v1/external-model-profiles/" + encodeURIComponent(profileId) + "/trials";
  return trialId ? profile + "/" + encodeURIComponent(trialId) : profile;
}

export const api = {
  health: (signal?: AbortSignal) => request<{
    ok: boolean; api_version: string; worker_instance_id: string; models_available: number; release_commit?: string;
  }>("/api/v1/health", { signal }),
  visualizeSetup: (signal?: AbortSignal) => request<{ managed: boolean; setup: VisualizeSetupPreferences | null }>("/api/v1/visualize/setup", { signal }),
  saveVisualizeSetup: (input: VisualizeSetupPreferences) => request<{ saved: boolean }>("/api/v1/visualize/setup", {
    method: "PUT", body: JSON.stringify(input),
  }),
  restoreVisualizeFolder: ({ selection, name, grant_id }: VisualizeSetupFolder) => {
    if (!selection) return "";
    if (grant_id) nativeFolderGrants.set(selection, { grantId: grant_id, displayName: name });
    return selection;
  },
  models: (signal?: AbortSignal) => request<{ items: ModelOption[] }>("/api/v1/models", { signal }),
  createLabelQualityResult: (runId: string, input: { model_id: string; k: number }) =>
    request<LabelQualityResult>(
      "/api/v1/runs/" + encodeURIComponent(runId) + "/label-quality",
      { method: "POST", body: JSON.stringify(input) },
    ),
  cleanlabExportPreview: (runId: string, view: CleanLabExport["view"], offset: number, version: string | undefined, signal: AbortSignal) => {
    const params = new URLSearchParams({view, offset: String(offset)});
    if (version) params.set("export_version", version);
    return request<CleanLabExport>(`/api/v1/runs/${encodeURIComponent(runId)}/cleanlab/exports/preview?${params}`, {signal});
  },
  cleanlabDownload: (runId: string, plan: CleanLabExport, format: CleanLabExportFormat, signal: AbortSignal) =>
    requestBlob(`/api/v1/runs/${encodeURIComponent(runId)}/cleanlab/exports/download`, {
      snapshot_id: plan.snapshot_id, export_version: plan.export_version, format,
    }, signal),
  startCleanlabTraining: (runId: string, modelId: string, snapshotId: string, scope: TrainingScope, useReviews = false) =>
    request<{job_id: string}>(`/api/v1/runs/${encodeURIComponent(runId)}/cleanlab/model-jobs`, {
      method: "POST", body: JSON.stringify({ model_id: modelId, snapshot_id: snapshotId, scope, ...(useReviews ? {use_reviews: true} : {}) }),
    }),
  cleanlabTraining: (runId: string, jobId: string, signal: AbortSignal, cancel = false) =>
    request<CleanLabJob>(`/api/v1/runs/${encodeURIComponent(runId)}/cleanlab/model-jobs/${encodeURIComponent(jobId)}`,
      { method: cancel ? "DELETE" : "GET", signal }),
  cleanlabCandidates: (runId: string, modelId: string, offset = 0, limit = 30, filters: {
    status?: CleanLabStatus | ""; own?: string; suggested?: string; q?: string;
    after_rank?: number; anchor_rank?: number; ranking_id?: string; ranking_source?: CleanLabRankingSource;
  } = {}, signal?: AbortSignal) => {
    const params = new URLSearchParams({ model_id: modelId, offset: String(offset), limit: String(limit) });
    if (filters.status) params.set("status", filters.status);
    if (filters.own) params.set("own", filters.own);
    if (filters.suggested) params.set("suggested", filters.suggested);
    if (filters.q) params.set("q", filters.q);
    if (filters.anchor_rank !== undefined) params.set("anchor_rank", String(filters.anchor_rank));
    if (filters.after_rank !== undefined) params.set("after_rank", String(filters.after_rank));
    if (filters.ranking_source) params.set("ranking_source", filters.ranking_source);
    if (filters.ranking_id) params.set("ranking_id", filters.ranking_id);
    return request<CleanLabCandidatePage>(
      "/api/v1/runs/" + encodeURIComponent(runId) + "/cleanlab/candidates?" + params,
      { signal },
    );
  },
  cleanlabEvidence: (runId: string, recordId: string, modelId: string, snapshotId: string, rankingId: string, signal?: AbortSignal, source = "knn") =>
    request<CleanLabEvidence>("/api/v1/runs/" + encodeURIComponent(runId) + "/cleanlab/evidence/"
      + encodeURIComponent(recordId) + "?" + new URLSearchParams({ model_id: modelId, snapshot_id: snapshotId, ranking_id: rankingId, ranking_source: source }), { signal }),
  cleanlabReviews: (runId: string, snapshotId: string, offset = 0, limit = 30, signal?: AbortSignal) =>
    request<{ snapshot_id: string; offset: number; limit: number; total: number; items: CleanLabReviewListItem[] }>(
      "/api/v1/runs/" + encodeURIComponent(runId) + "/cleanlab/reviews?" + new URLSearchParams({ snapshot_id: snapshotId, offset: String(offset), limit: String(limit) }), { signal }),
  cleanlabBatchPreview: (runId: string, input: {
    snapshot_id: string; model_id: string; ranking_source: CleanLabRankingSource; ranking_id: string;
    decision: CleanLabDecision; label?: string;
    items: Array<{ record_id: string; expected_revision: number; suggested_label: string }>;
  }) => request<CleanLabBatchPlan>(
    "/api/v1/runs/" + encodeURIComponent(runId) + "/cleanlab/batch/preview",
    { method: "POST", body: JSON.stringify(input) },
  ),
  cleanlabBatchCommit: (runId: string, input: {
    snapshot_id: string; model_id: string; ranking_source: CleanLabRankingSource; ranking_id: string;
    decision: CleanLabDecision; label?: string; preview_id: string; operation_id: string;
    items: Array<{ record_id: string; expected_revision: number; suggested_label: string }>;
  }) => request<{ batch_id: string; snapshot_id: string; items: Array<{ record_id: string; review: CleanLabSavedReview }> }>(
    "/api/v1/runs/" + encodeURIComponent(runId) + "/cleanlab/batch/commit",
    { method: "POST", body: JSON.stringify(input) },
  ),
  cleanlabReviewHistory: (runId: string, recordId: string, snapshotId: string, signal?: AbortSignal) =>
    request<{ snapshot_id: string; record_id: string; record_revision: number; history: CleanLabHistoryItem[] }>(
      "/api/v1/runs/" + encodeURIComponent(runId) + "/cleanlab/reviews/" + encodeURIComponent(recordId)
        + "/history?" + new URLSearchParams({ snapshot_id: snapshotId }), { signal }),
  restoreCleanlabReview: (runId: string, recordId: string, input: {
    snapshot_id: string; expected_revision: number; target_revision: number; operation_id: string;
  }) => request<{ review: CleanLabSavedReview | null; record_revision: number }>(
    "/api/v1/runs/" + encodeURIComponent(runId) + "/cleanlab/reviews/" + encodeURIComponent(recordId) + "/restore",
    { method: "POST", body: JSON.stringify(input) },
  ),
  saveCleanlabReview: (runId: string, recordId: string, input: {
    model_id: string;
    snapshot_id: string;
    expected_revision: number;
    operation_id: string;
    decision: CleanLabDecision;
    suggested_label: string;
    label?: string;
    ranking_source?: CleanLabRankingSource;
    ranking_id?: string;
  }) => request<{ review: CleanLabSavedReview }>(
    "/api/v1/runs/" + encodeURIComponent(runId) + "/cleanlab/reviews/" + encodeURIComponent(recordId),
    { method: "PUT", body: JSON.stringify(input) },
  ),
  runImageUrl: (runId: string, index: number) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/runs/" + encodeURIComponent(runId) + "/images/" + index,
  runObjectCropUrl: (runId: string, index: number) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/runs/" + encodeURIComponent(runId) + "/images/" + index + "/crop",
  createClassSimilarityJob: (runId: string, input: { model_id: string; k: number; analysis_split: string }) =>
    request<{ job_id: string; run_id: string; state: string }>(
      "/api/v1/runs/" + encodeURIComponent(runId) + "/class-similarity/jobs",
      { method: "POST", body: JSON.stringify(input) },
    ),
  classSimilarityJob: (jobId: string) => request<ClassSimilarityJob>(
    "/api/v1/class-similarity/jobs/" + encodeURIComponent(jobId),
  ),
  cancelClassSimilarityJob: (jobId: string) => request<{ job_id: string; state: string }>(
    "/api/v1/class-similarity/jobs/" + encodeURIComponent(jobId), { method: "DELETE" },
  ),
  classSimilarityEvaluationTemplate: (jobId: string, input: { scope: "all" | "selected"; purpose: "tuning" | "heldout"; selected_ids: string[] }) =>
    requestBlob("/api/v1/class-similarity/jobs/" + encodeURIComponent(jobId) + "/evaluation/template", input),
  importClassSimilarityEvaluation: (jobId: string, manifest: Record<string, unknown>, policy: ClassSimilarityEvaluationPreview["policy"]) =>
    request<ClassSimilarityEvaluationPreview>("/api/v1/class-similarity/jobs/" + encodeURIComponent(jobId) + "/evaluation", {
      method: "PUT", body: JSON.stringify({ manifest, policy }),
    }),
  previewClassSimilarityEvaluation: (jobId: string, policy: ClassSimilarityEvaluationPreview["policy"]) =>
    request<ClassSimilarityEvaluationPreview>("/api/v1/class-similarity/jobs/" + encodeURIComponent(jobId) + "/evaluation/preview", {
      method: "POST", body: JSON.stringify({ policy }),
    }),
  saveClassSimilarityOperatingPoint: (jobId: string, policy: ClassSimilarityPolicy) =>
    request<ClassSimilarityEvaluationPreview>("/api/v1/class-similarity/jobs/" + encodeURIComponent(jobId) + "/operating-point", {
      method: "POST", body: JSON.stringify({ policy }),
    }),
  classSimilarityReport: (jobId: string, input: { scope: "all" | "candidates" | "selected"; selected_ids: string[]; policy: ClassSimilarityEvaluationPreview["policy"]; format: "csv" | "json" }) =>
    requestBlob("/api/v1/class-similarity/jobs/" + encodeURIComponent(jobId) + "/report", input),
  createAnomalyModelJob: (input: {
    train_folders: string[];
    folder_grant_ids?: Array<string | null>;
    model_id: string;
    score_mode: "patch" | "object";
    mode?: "one_stage" | "two_stage";
    target_res: number;
    sample_n: number;
    label_semantic: "object" | "defect";
    n_min: number;
    object_source: "yolo" | "whole_image";
    class_names?: string[];
    training_model_id?: string;
    confirmed?: Record<string, "good" | "bad">;
  }) => request<{ job_id: string; state: string }>("/api/v1/anomaly/models/jobs", {
    method: "POST",
    body: JSON.stringify(input),
  }),
  createFewshotSampleBankJob: (input: {
    sample_folders: string[];
    folder_grant_ids?: Array<string | null>;
    model_id: string;
    object_source: "yolo" | "whole_image";
    class_names?: string[];
  }) => request<{ job_id: string; state: string }>("/api/v1/fewshot/sample-banks/jobs", {
    method: "POST",
    body: JSON.stringify(input),
  }),
  fewshotSampleBankJob: (jobId: string) => request<FewshotSampleBankJob>(
    "/api/v1/fewshot/jobs/" + encodeURIComponent(jobId),
  ),
  getFewshotSampleBank: (sampleBankId: string) => request<{ sample_bank: FewshotSampleBank }>(
    "/api/v1/fewshot/sample-banks/" + encodeURIComponent(sampleBankId),
  ),
  importFewshotSampleBank: (folder: string, folderGrantId?: string) => request<{ sample_bank: FewshotSampleBank }>(
    "/api/v1/fewshot/sample-banks/import",
    { method: "POST", body: JSON.stringify({ folder, folder_grant_id: folderGrantId }) },
  ),
  createFewshotScanJob: (input: {
    sample_bank_id: string;
    target_folders: string[];
    folder_grant_ids?: Array<string | null>;
    k: number;
    min_proposal_conf: number;
  }) => request<{ job_id: string; state: string }>("/api/v1/fewshot/scans/jobs", {
    method: "POST",
    body: JSON.stringify(input),
  }),
  fewshotScanJob: (jobId: string) => request<FewshotScanJob>(
    "/api/v1/fewshot/jobs/" + encodeURIComponent(jobId),
  ),
  fewshotCandidatePreviewUrl: (scanId: string, index: number) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/fewshot/scans/" + encodeURIComponent(scanId)
      + "/records/" + index + "/preview.jpg",
  addFewshotCandidates: (input: {
    sample_bank_id: string;
    scan_id: string;
    item_ids: string[];
    theta: number;
    class_overrides: Record<string, string>;
  }) => request<{ added: number; skipped: number; sample_bank: FewshotSampleBank }>(
    "/api/v1/fewshot/sample-banks/add-candidates",
    { method: "POST", body: JSON.stringify(input) },
  ),
  exportFewshotCandidates: (input: {
    sample_bank_id: string;
    scan_id: string;
    accepted_item_ids: string[];
    theta: number;
    class_overrides: Record<string, string>;
    output_dir?: string;
    output_folder_grant_id?: string | null;
    copy_images: boolean;
  }) => request<{
    written: number;
    objects: number;
    csv_rows: number;
    out_dir: string;
    images_copied: number;
  }>("/api/v1/fewshot/scans/exports", {
    method: "POST",
    body: JSON.stringify(input),
  }),
  createFewshotMonitorWorkspace: (input: FewshotMonitorLocation & { k: number }) => request<FewshotMonitorStatus>("/api/v1/fewshot/monitors/workspaces", {
    method: "POST",
    body: JSON.stringify(input),
  }),
  openFewshotMonitorWorkspace: (input: FewshotMonitorLocation) => request<{ monitor: FewshotMonitorStatus | null; workspace_dir: string }>(
    "/api/v1/fewshot/monitors/workspaces/open", { method: "POST", body: JSON.stringify(input) },
  ),
  createFewshotMonitorScanJob: (monitorWorkspaceId: string) => request<{ job_id: string; state: string }>(
    "/api/v1/fewshot/monitors/scans/jobs",
    { method: "POST", body: JSON.stringify({ monitor_workspace_id: monitorWorkspaceId }) },
  ),
  fewshotMonitorScanJob: (jobId: string) => request<FewshotMonitorJob>(
    "/api/v1/fewshot/jobs/" + encodeURIComponent(jobId),
  ),
  fewshotMonitorStatus: (monitorWorkspaceId: string) => request<FewshotMonitorStatus>(
    "/api/v1/fewshot/monitors/workspaces/" + encodeURIComponent(monitorWorkspaceId),
  ),
  fewshotMonitorPreviewUrl: (monitorWorkspaceId: string, index: number) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/fewshot/monitors/workspaces/"
      + encodeURIComponent(monitorWorkspaceId) + "/queue/" + index + "/preview.jpg",
  labelFewshotMonitorItem: (monitorWorkspaceId: string, input: {
    item_id: string;
    decision: "defect" | "skip";
    label: string;
  }) => request<{ decision: "defect" | "skip"; item_id: string }>(
    "/api/v1/fewshot/monitors/workspaces/" + encodeURIComponent(monitorWorkspaceId) + "/labels",
    { method: "POST", body: JSON.stringify(input) },
  ),
  fewshotMonitorProfileUrl: (monitorWorkspaceId: string) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/fewshot/monitors/workspaces/"
      + encodeURIComponent(monitorWorkspaceId) + "/profile.yaml",
  anomalyJob: (jobId: string) => request<AnomalyModelJob>(
    "/api/v1/anomaly/jobs/" + encodeURIComponent(jobId),
  ),
  anomalyModels: () => request<{ items: AnomalyModel[] }>("/api/v1/anomaly/models"),
  saveAnomalyModel: (modelId: string) => request<{ model: AnomalyModel }>(
    "/api/v1/anomaly/models/" + encodeURIComponent(modelId) + "/save",
    { method: "POST" },
  ),
  exportAnomalyModel: (modelId: string, folder: string, folderGrantId?: string | null) => request<{ folder_name: string }>(
    "/api/v1/anomaly/models/" + encodeURIComponent(modelId) + "/export",
    { method: "POST", body: JSON.stringify({ folder, folder_grant_id: folderGrantId }) },
  ),
  loadAnomalyModel: (modelId: string) => request<{ model: AnomalyModel }>(
    "/api/v1/anomaly/models/load",
    { method: "POST", body: JSON.stringify({ model_id: modelId }) },
  ),
  loadDatasetAnomalyModel: (folder: string, folderGrantId?: string | null) => request<{ model: AnomalyModel }>(
    "/api/v1/anomaly/models/load",
    { method: "POST", body: JSON.stringify({ training_folder: folder, folder_grant_id: folderGrantId }) },
  ),
  importAnomalyModel: (folder: string, folderGrantId?: string) => request<{ model: AnomalyModel }>(
    "/api/v1/anomaly/models/import",
    { method: "POST", body: JSON.stringify({ folder, folder_grant_id: folderGrantId }) },
  ),
  createAnomalyScoreJob: (input: {
    model_id: string;
    target_folders: string[];
    folder_grant_ids?: Array<string | null>;
    contamination: number;
    class_names?: string[];
    previous_run_id?: string;
    confirmed?: Record<string, "good" | "bad" | "">;
  }) =>
    request<{ job_id: string; state: string }>("/api/v1/anomaly/score-jobs", {
      method: "POST",
      body: JSON.stringify(input),
    }),
  anomalyScoreJob: (jobId: string) => request<AnomalyScoreJob>(
    "/api/v1/anomaly/score-jobs/" + encodeURIComponent(jobId),
  ),
  anomalyRunObjects: (runId: string, input: AnomalyObjectFilters & { offset?: number; limit?: number }) => {
    const query = new URLSearchParams();
    for (const [key, value] of Object.entries(input)) {
      if (key === "class_labels" && Array.isArray(value)) {
        value.forEach((label) => query.append(key, label));
      } else if (value !== undefined && value !== "") query.set(key, String(value));
    }
    return request<AnomalyObjectPage>(
      "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/objects?" + query.toString(),
    );
  },
  anomalyRunProjection: (runId: string, revision: number, filters: AnomalyObjectFilters, signal?: AbortSignal) => {
    const query = new URLSearchParams({ expected_revision: String(revision) });
    for (const [key, value] of Object.entries(filters)) {
      if (key === "class_labels" && Array.isArray(value)) {
        value.forEach((label) => query.append(key, label));
      } else if (value !== undefined && value !== "") query.set(key, String(value));
    }
    return request<AnomalyProjection>(
      "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/projection?" + query.toString(), { signal },
    );
  },
  anomalyTrainingProjection: (modelId: string, signal?: AbortSignal) => request<AnomalyProjection>(
    "/api/v1/anomaly/models/" + encodeURIComponent(modelId) + "/training/projection", { signal },
  ),
  addAnomalyTrainingCuration: (modelId: string, indices: number[]) => request<{ added: number; total: number; anomaly_originals: number }>(
    "/api/v1/anomaly/models/" + encodeURIComponent(modelId) + "/training/curation/items",
    { method: "POST", body: JSON.stringify({ expected_revision: 1, indices }) },
  ),
  anomalyReviewSeeds: (runId: string, revision: number) => request<{ lowest: number[]; confirmed: number[] }>(
    "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/review-seeds?expected_revision=" + revision,
  ),
  anomalyTrainingObjectImageUrl: (modelId: string, index: number) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/anomaly/models/" + encodeURIComponent(modelId)
      + "/training/objects/" + index + "/preview.jpg",
  anomalyHeatmapDownload: (runId: string, index: number, format: "png" | "json") => requestGetBlob(
    "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/objects/" + index + "/heatmap." + format,
  ),
  anomalyPatchPredictionsDownload: (predictionFolder: string) => requestGetBlob(
    "/api/v1/anomaly/predictions/" + encodeURIComponent(predictionFolder.replace("lv-anomaly-predictions:", "")) + "/export.zip",
  ),
  anomalyRunCostCurve: (runId: string, revision: number, costRatio: number, signal?: AbortSignal) => {
    const query = new URLSearchParams({ expected_revision: String(revision), cost_ratio: String(costRatio) });
    return request<AnomalyCostCurve>(
      "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/cost-curve?" + query.toString(), { signal },
    );
  },
  anomalyDraftCostCurve: (runId: string, revision: number, costRatio: number, confirmed: Record<string, "good" | "bad" | "">, signal?: AbortSignal) =>
    request<AnomalyCostCurve>("/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/cost-curve", {
      method: "POST", body: JSON.stringify({ expected_revision: revision, cost_ratio: costRatio, confirmed }), signal,
    }),
  preserveAnomalyReviewDraft: (runId: string, revision: number, confirmed: Record<string, "good" | "bad" | "">) =>
    request<{ saved: number }>("/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/review-draft", {
      method: "PUT", body: JSON.stringify({ expected_revision: revision, confirmed }),
    }),
  anomalyMethodSlots: (signal?: AbortSignal) => request<{ slots: AnomalyMethodSlots }>("/api/v1/anomaly/method-comparison", { signal }),
  pinAnomalyMethod: (slot: AnomalyMethodSlot, runId: string, revision: number) => request<{ slots: AnomalyMethodSlots }>(
    "/api/v1/anomaly/method-comparison/" + slot,
    { method: "PUT", body: JSON.stringify({ run_id: runId, expected_revision: revision }) },
  ),
  compareAnomalyMethods: (runId: string, revision: number, groupByFolder: boolean, metadataField?: string, confirmed?: Record<string, "good" | "bad" | "">) => request<AnomalyMethodComparison>(
    "/api/v1/anomaly/method-comparison",
    { method: "POST", body: JSON.stringify({ run_id: runId, expected_revision: revision, group_by_folder: groupByFolder, metadata_field: metadataField, confirmed }) },
  ),
  anomalyMethodMetadata: (runId: string, revision: number, signal?: AbortSignal) => request<{ metadata: AnomalyMethodMetadata | null }>(
    "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/method-comparison/metadata?expected_revision=" + revision, { signal },
  ),
  joinAnomalyMethodMetadata: (runId: string, revision: number, text: string) => request<{ metadata: AnomalyMethodMetadata }>(
    "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/method-comparison/metadata",
    { method: "POST", body: JSON.stringify({ expected_revision: revision, csv_text: text }) },
  ),
  anomalyReferenceOptions: (sourceId: string, query: string, offset: number, signal?: AbortSignal) =>
    request<{ items: AnomalyReferenceObject[]; total: number }>(
      "/api/v1/anomaly/references/" + encodeURIComponent(sourceId) + "?" + new URLSearchParams({ query, offset: String(offset) }), { signal },
    ),
  anomalySampling: (runId: string, revision: number, k: number, perCluster: number, signal?: AbortSignal) =>
    request<{ revision: number; options: Record<AnomalySamplingMode, AnomalySamplingItem[] | null> }>(
      "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/sampling?" + new URLSearchParams({
        expected_revision: String(revision), k: String(k), per_cluster: String(perCluster),
      }), { signal },
    ),
  anomalySimilar: (runId: string, input: AnomalyReferenceInput & { expected_revision: number; k: number }) =>
    request<{ revision: number; items: AnomalySamplingItem[] }>(
      "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/similar", { method: "POST", body: JSON.stringify(input) },
    ),
  queueAnomalySampling: (runId: string, input: { expected_revision: number; indices: number[]; strategy: AnomalySamplingMode | "similar" }) =>
    request<{ added: number; skipped: number; total: number }>(
      "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/sampling/curation", { method: "POST", body: JSON.stringify(input) },
    ),
  sendAnomalySampling: (runId: string, input: { expected_revision: number; indices: number[]; strategy: AnomalySamplingMode; include_handled: boolean; new_round: boolean }) =>
    requestLabelingHandoff<{ handoff_id: string; sent: number; round_id: string; skipped_handled: number }>(
      "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/sampling/labeling", input),
  createAnomalyBatch: (input: AnomalySelectionOptions & { resume: boolean }) => request<{ job_id: string }>(
    "/api/v1/anomaly/batch/jobs", { method: "POST", body: JSON.stringify(input) },
  ),
  createAnomalyPatchPredictions: (runId: string, input: { expected_revision: number; quantile: number; min_area_frac: number }) =>
    request<{ job_id: string }>(
      "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/patch-predictions/jobs",
      { method: "POST", body: JSON.stringify(input) },
    ),
  anomalySelectionJob: (jobId: string) => request<Omit<FewshotSampleBankJob, "result"> & { result: AnomalyBatch | AnomalyMonitor | AnomalyPatchPredictions | null }>(
    "/api/v1/anomaly/selection/jobs/" + encodeURIComponent(jobId),
  ),
  anomalyBatchPreviewUrl: (batchId: string, index: number) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/anomaly/batch/" + encodeURIComponent(batchId) + "/items/" + index + "/preview.jpg",
  queueAnomalyBatch: (batchId: string, indices: number[]) => request<{ added: number; skipped: number; total: number }>(
    "/api/v1/anomaly/batch/" + encodeURIComponent(batchId) + "/curation",
    { method: "POST", body: JSON.stringify({ indices }) },
  ),
  initializeAnomalyMonitor: (input: AnomalySelectionOptions & AnomalyMonitorLocation) => request<AnomalyMonitor>(
    "/api/v1/anomaly/monitors", { method: "POST", body: JSON.stringify(input) },
  ),
  openAnomalyMonitor: (input: AnomalyMonitorLocation, signal?: AbortSignal) => request<{ monitor: AnomalyMonitor | null }>(
    "/api/v1/anomaly/monitors/open", { method: "POST", body: JSON.stringify(input), signal },
  ),
  scanAnomalyMonitor: (workspaceId: string) => request<{ job_id: string }>(
    "/api/v1/anomaly/monitors/" + encodeURIComponent(workspaceId) + "/scan", { method: "POST" },
  ),
  labelAnomalyMonitor: (workspaceId: string, itemId: string, decision: AnomalyMonitorDecision) => request<AnomalyMonitor>(
    "/api/v1/anomaly/monitors/" + encodeURIComponent(workspaceId) + "/labels",
    { method: "POST", body: JSON.stringify({ item_id: itemId, decision }) },
  ),
  anomalyMonitorPreviewUrl: (workspaceId: string, index: number) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/anomaly/monitors/" + encodeURIComponent(workspaceId) + "/items/" + index + "/preview.jpg",
  anomalyMonitorProfileUrl: (workspaceId: string) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/anomaly/monitors/" + encodeURIComponent(workspaceId) + "/profile.yaml",
  previewAnomalyPrelabels: (runId: string, input: AnomalyPrelabelOptions & { offset?: number; limit?: number }) =>
    request<AnomalyPrelabelPreview>(
      "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/prelabel/preview",
      { method: "POST", body: JSON.stringify(input) },
    ),
  exportAnomalyPrelabels: (runId: string, input: AnomalyPrelabelOptions & {
    output_dir?: string;
    output_folder_grant_id?: string | null;
  }) =>
    request<AnomalyPrelabelExport>(
      "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/prelabel/export",
      { method: "POST", body: JSON.stringify(input) },
    ),
  reapplyAnomalyRun: (runId: string, input: {
    expected_revision: number;
    contamination: number;
    confirmed: Record<string, "good" | "bad" | "">;
  }) => request<AnomalyRun>(
    "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/reapply",
    { method: "POST", body: JSON.stringify(input) },
  ),
  addAnomalyCuration: (runId: string, input: { expected_revision: number; indices: number[] | "all_bad" }) =>
    request<AddCurationResponse & { anomaly_originals: number }>(
      "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/curation/items",
      { method: "POST", body: JSON.stringify(input) },
    ),
  anomalyObjectImageUrl: (runId: string, index: number, kind: "preview" | "heatmap") => {
    const suffix = kind === "heatmap" ? "heatmap.png" : "preview.jpg";
    return (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/anomaly/runs/" + encodeURIComponent(runId)
      + "/objects/" + index + "/" + suffix;
  },
  anomalyObjectExplanation: (runId: string, index: number, input: AnomalyExplanationInput) => request<AnomalyExplanation>(
    "/api/v1/anomaly/runs/" + encodeURIComponent(runId) + "/objects/" + index + "/explanation",
    { method: "POST", body: JSON.stringify(input) },
  ),
  createVisualizeDemo: () => request<{ job_id: string; state: string }>("/api/v1/visualize/demo", { method: "POST" }),
  visualizeSampling: (runId: string, input: VisualizeSamplingInput) => request<VisualizeSamplingResult>(
    "/api/v1/runs/" + encodeURIComponent(runId) + "/sampling",
    { method: "POST", body: JSON.stringify(input) },
  ),
  visualizeSampleCsv: (runId: string, indices: number[]) =>
    requestBlob("/api/v1/runs/" + encodeURIComponent(runId) + "/sampling.csv", { indices }),
  visualizeHealthCard: (runId: string, index: number, modelId: string, consistency: number) =>
    request<VisualizeHealthCard>("/api/v1/runs/" + encodeURIComponent(runId) + "/health-card/" + index
      + "?" + new URLSearchParams({ model_id: modelId, consistency: String(consistency) })),
  visualizeHealthHtml: (runId: string, index: number, modelId: string, consistency: number, radius: number) =>
    requestGetBlob("/api/v1/runs/" + encodeURIComponent(runId) + "/health-card/" + index + ".html?"
      + new URLSearchParams({ model_id: modelId, consistency: String(consistency), radius: String(radius) })),
  visualizeBucketOne: (runId: string) =>
    request<VisualizeBucketOne>("/api/v1/runs/" + encodeURIComponent(runId) + "/bucket-one"),
  visualizeCalibrateBucketOne: (runId: string) => request<{ n: number; snr_none: number; snr_obvious: number; type_count: number }>(
    "/api/v1/runs/" + encodeURIComponent(runId) + "/bucket-one/calibration", { method: "POST" },
  ),
  visualizePredictionMining: (runId: string, folder: string, iou: number, lowConf: number) => request<VisualizePredictionMining>(
    "/api/v1/runs/" + encodeURIComponent(runId) + "/prediction-mining",
    { method: "POST", body: JSON.stringify({ prediction_folder: folder, prediction_folder_grant_id: nativeFolderGrants.get(folder)?.grantId, iou, low_conf: lowConf }) },
  ),
  visualizePredictionOverlay: (runId: string, index: number, folder: string) =>
    requestBlob("/api/v1/runs/" + encodeURIComponent(runId) + "/prediction-mining/" + index + "/overlay",
      { prediction_folder: folder, prediction_folder_grant_id: nativeFolderGrants.get(folder)?.grantId }),
  visualizeViewsHtml: (runId: string) =>
    requestGetBlob("/api/v1/runs/" + encodeURIComponent(runId) + "/views.html"),
  visualizeReviewHandoffPreview: (runId: string, indices: number[], includeHandled: boolean) => request<{
    selected: number; unique: number; new: number; handled: number; sendable: number;
  }>("/api/v1/runs/" + encodeURIComponent(runId) + "/review-handoff/preview", {
    method: "POST", body: JSON.stringify({ indices, include_handled: includeHandled }),
  }),
  visualizeReviewHandoff: (runId: string, input: ({
    kind: "sampling"; indices: number[]; sampling_strategy: VisualizeSamplingInput["strategy"];
    uncertainty: VisualizeSamplingInput["uncertainty"]; oversample: number; count: number;
    seed_source?: "gt" | "pred"; prediction_folder?: string; prediction_folder_grant_id?: string | null;
  } | {
    kind: "prediction"; indices: number[]; queue: VisualizePredictionQueue; prediction_folder: string;
    prediction_folder_grant_id?: string | null; iou: number; low_conf: number;
    seed_source?: "gt" | "pred";
  } | {
    kind: "selection"; indices: number[]; selection_source?: "selection" | "viewer";
    selection_task?: "fresh" | "verify" | "relabel" | "adjudicate"; model_id?: string;
    seed_source?: "gt" | "pred"; prediction_folder?: string; prediction_folder_grant_id?: string | null;
  }) & { include_handled: boolean; new_round?: boolean; round_id?: string | null }) => requestLabelingHandoff<{
    handoff_id: string; round_id: string; sent: number; skipped_handled: number;
  }>(
    "/api/v1/runs/" + encodeURIComponent(runId) + "/review-handoff", input,
  ),
  createJob: (
    folders: string[],
    modelIds: string[],
    methods: ProjectionMethod[],
    options: {
      mode?: "classifier" | "detector";
      unit?: VisualizeUnit;
      classNames?: string[];
      preferClassNames?: boolean;
      objectPolicy?: ComparisonObjectPolicy;
      umapReference?: boolean;
      umapRebuild?: boolean;
      folderGrantIds?: Array<string | null>;
    } = {},
  ) =>
    request<{ job_id: string; state: string }>("/api/v1/visualize/jobs", {
      method: "POST",
      body: JSON.stringify({
        folders,
        folder_grant_ids: options.folderGrantIds,
        model_ids: modelIds,
        methods,
        mode: options.mode || "classifier",
        unit: options.unit || "image",
        class_names: options.classNames || [],
        prefer_class_names: options.preferClassNames || false,
        object_policy: options.objectPolicy,
        umap_reference: options.umapReference || false,
        umap_rebuild: options.umapRebuild || false,
      }),
    }),
  createObjectPolicyAutotuneJob: (input: {
    folders: string[];
    folderGrantIds: Array<string | null>;
    classNames: string[];
    preferClassNames?: boolean;
    modelId: string;
  }) => request<{ job_id: string; state: string }>("/api/v1/object-policy/autotune/jobs", {
    method: "POST",
    body: JSON.stringify({
      folders: input.folders,
      folder_grant_ids: input.folderGrantIds,
      class_names: input.classNames,
      prefer_class_names: input.preferClassNames || false,
      model_id: input.modelId,
    }),
  }),
  saveObjectPolicyProfile: (jobId: string, name: string) =>
    request<{ name: string; policy: ComparisonObjectPolicy }>(
      "/api/v1/object-policy/autotune/jobs/" + encodeURIComponent(jobId) + "/profile",
      { method: "POST", body: JSON.stringify({ name }) },
    ),
  matchObjectPolicyProfile: (input: {
    folders: string[];
    folderGrantIds: Array<string | null>;
    classNames: string[];
    preferClassNames?: boolean;
  }) => request<ObjectPolicyProfileMatch>("/api/v1/object-policy/profile-match", {
    method: "POST",
    body: JSON.stringify({
      folders: input.folders,
      folder_grant_ids: input.folderGrantIds,
      class_names: input.classNames,
      prefer_class_names: input.preferClassNames || false,
    }),
  }),
  rememberFolderGrant: (path: string, grantId: string) => {
    nativeFolderGrants.set(path, { grantId });
  },
  chooseNativeFolders: async (): Promise<string[]> => {
    const english = document.documentElement.lang === "en";
    const guidance = english
      ? "NativeApp could not authorize the folder. Try selecting it again."
      : "NativeApp 無法授權這個資料夾，請重新選取。";
    const host = window.cimHost;
    if (!host?.chooseFile) throw new Error(guidance);
    let selected: HostFolderResult;
    try {
      selected = await host.chooseFile();
    } catch {
      throw new Error(guidance);
    }
    if (!selected || typeof selected !== "object") throw new Error(guidance);
    if (selected.error) {
      const original = typeof selected.error === "string" && english ? selected.error : undefined;
      throw localApiError({ code: selected.code, message: original }, guidance);
    }
    if (selected.canceled) return [];
    const paths = Array.isArray(selected.paths) && selected.paths.length
      ? selected.paths.filter((path) => typeof path === "string" && Boolean(path.trim()))
      : typeof selected.path === "string" && selected.path.trim() ? [selected.path] : [];
    if (typeof selected.grant_id === "string" && selected.grant_id.trim()) {
      if (paths.length > 1) throw new Error(english ? "Choose one folder at a time." : "請一次選擇一個資料夾。");
      const value = paths[0] ?? `@nativeapp-folder:${selected.grant_id}`;
      nativeFolderGrants.set(value, {
        grantId: selected.grant_id,
        displayName: paths.length ? undefined : (typeof selected.display_name === "string" && selected.display_name.trim()) || (english ? "Selected folder" : "已選資料夾"),
      });
      return [value];
    }
    if (!paths.length) throw new Error(english ? "No folder was returned by NativeApp." : "NativeApp 沒有傳回資料夾。");
    return paths;
  },
  folderName: (path: string) => nativeFolderGrants.get(path)?.displayName || path.split(/[\\/]/).filter(Boolean).at(-1) || path,
  folderTitle: (path: string) => nativeFolderGrants.get(path)?.displayName || path,
  folderGrantIds: (paths: string[]) => paths.map((path) => nativeFolderGrants.get(path)?.grantId || null),
  evaluateDetections: (input: {
    folders: string[];
    folderGrantIds: Array<string | null>;
    predictionCsv: string;
    consensusCsv?: string | null;
    iouThresh: number;
    confThresh: number;
    classAware: boolean;
  }) => request<DetectionEvaluation>("/api/v1/evaluations", {
    method: "POST",
    body: JSON.stringify({
      folders: input.folders,
      folder_grant_ids: input.folderGrantIds,
      prediction_csv: input.predictionCsv,
      consensus_csv: input.consensusCsv,
      iou_thresh: input.iouThresh,
      conf_thresh: input.confThresh,
      class_aware: input.classAware,
    }),
  }),
  demoDetectionEvaluation: () => request<DetectionEvaluation>("/api/v1/evaluations/demo", {
    method: "POST",
  }),
  evaluationEscapesCsvUrl: (evaluationId: string) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/evaluations/" + encodeURIComponent(evaluationId) + "/escapes.csv",
  evaluationEscapeThumbnailUrl: (evaluationId: string, index: number) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/evaluations/" + encodeURIComponent(evaluationId)
      + "/escapes/" + index + "/thumbnail.jpg",
  job: (jobId: string) => request<JobStatus>("/api/v1/jobs/" + encodeURIComponent(jobId)),
  cancel: (jobId: string) => request<{ job_id: string; state: string }>(
    "/api/v1/jobs/" + encodeURIComponent(jobId),
    { method: "DELETE" },
  ),
  run: (runId: string) => request<VisualizationRun>(
    "/api/v1/runs/" + encodeURIComponent(runId),
  ),
  createDiagnosticReference: (runId: string, recordIndex: number, modelId: string) =>
    request<DiagnosticReference>("/api/v1/diagnostic-references", {
      method: "POST",
      body: JSON.stringify({ run_id: runId, record_index: recordIndex, model_id: modelId }),
    }),
  diagnosticReference: (contextId: string, currentRunId: string | null) => {
    const current = currentRunId === null ? "" : currentRunId;
    return request<DiagnosticReference>(
      "/api/v1/diagnostic-references/" + encodeURIComponent(contextId) +
        "?current_run_id=" + encodeURIComponent(current),
    );
  },
  diagnosticHeadStatus: (contextId: string, resolution: DiagnosticResolution, currentRunId: string | null) => {
    const current = currentRunId === null ? "" : currentRunId;
    return request<DiagnosticHeadStatus>(
      "/api/v1/diagnostic-references/" + encodeURIComponent(contextId) +
        "/heads/" + resolution + "?current_run_id=" + encodeURIComponent(current),
    );
  },
  buildDiagnosticHead: (contextId: string, resolution: DiagnosticResolution, currentRunId: string) =>
    request<DiagnosticHeadStatus>(
      "/api/v1/diagnostic-references/" + encodeURIComponent(contextId) + "/heads",
      {
        method: "POST",
        body: JSON.stringify({ current_run_id: currentRunId, resolution }),
      },
    ),
  createDiagnosticExplanation: (
    contextId: string,
    input: DiagnosticExplanationInput,
  ) => request<DiagnosticExplanationResult>(
    "/api/v1/diagnostic-references/" + encodeURIComponent(contextId) + "/explanations",
    { method: "POST", body: JSON.stringify(input) },
  ),
  createCoverageJob: (
    folders: string[],
    modelId: string,
    unit: CoverageUnit,
    method: ProjectionMethod,
    dimension: 2 | 3,
    k: number,
    options: { folderGrantIds?: Array<string | null>; objectPolicy?: ComparisonObjectPolicy; classNames?: string[] } = {},
  ) => request<{ job_id: string; state: string }>("/api/v1/coverage/jobs", {
    method: "POST",
    body: JSON.stringify({
      folders,
      folder_grant_ids: options.folderGrantIds,
      model_id: modelId,
      unit,
      method,
      dimension,
      k,
      object_policy: options.objectPolicy,
      class_names: options.classNames,
    }),
  }),
  createCoverageDemoJob: (model_id: string, method: ProjectionMethod, dimension: 2 | 3, k: number) =>
    request<{ job_id: string; state: string }>("/api/v1/coverage/demo/jobs", {
      method: "POST", body: JSON.stringify({ model_id, method, dimension, k }),
    }),
  coverageJob: (jobId: string) =>
    request<JobStatus>("/api/v1/coverage/jobs/" + encodeURIComponent(jobId)),
  cancelCoverage: (jobId: string) => request<{ job_id: string; state: string }>(
    "/api/v1/coverage/jobs/" + encodeURIComponent(jobId), { method: "DELETE" },
  ),
  createCoverageCandidateJob: (
    runId: string,
    folders: string[],
    folderGrantIds: Array<string | null>,
  ) =>
    request<{ job_id: string; state: string }>(
      "/api/v1/coverage/runs/" + encodeURIComponent(runId) + "/candidates/jobs",
      { method: "POST", body: JSON.stringify({ folders, folder_grant_ids: folderGrantIds }) },
    ),
  coverageCandidateJob: (jobId: string) =>
    request<JobStatus>("/api/v1/coverage/candidate-jobs/" + encodeURIComponent(jobId)),
  cancelCoverageCandidateJob: (jobId: string) =>
    request<{ job_id: string; state: string }>(
      "/api/v1/coverage/candidate-jobs/" + encodeURIComponent(jobId), { method: "DELETE" },
    ),
  coverageCandidateView: (runId: string, input: CoverageCandidateViewInput) =>
    request<CoverageCandidateView>(
      "/api/v1/coverage/runs/" + encodeURIComponent(runId) + "/candidate-view",
      { method: "POST", body: JSON.stringify(input) },
    ),
  sendCoverageCandidatesToLabeling: (runId: string, input: {
    view_id: string; count: number; include_handled: boolean; new_round: boolean; round_id?: string;
  }) => requestLabelingHandoff<CoverageCandidateHandoff>(
    `/api/v1/coverage/runs/${encodeURIComponent(runId)}/candidates/labeling`, input,
  ),
  exportCoverageRankedCandidates: (runId: string, view_id: string, count: number) => requestBlob(
    `/api/v1/coverage/runs/${encodeURIComponent(runId)}/candidates/worklist.csv`, { view_id, count },
  ),
  addCoverageCandidatesToCuration: (
    runId: string,
    indices: number[],
    source: "reference" | "reference_class" | "gap_filler" | "objcov_backfill",
    scores: Record<number, number>,
    block_view_id?: string,
  ) => request<AddCoverageCandidateCurationResult>(
    "/api/v1/coverage/runs/" + encodeURIComponent(runId) + "/candidates/curation",
    { method: "POST", body: JSON.stringify({ indices, source, scores, block_view_id }) },
  ),
  addCoverageMainToCuration: (runId: string, indices: number[], scores: Record<number, number>) =>
    request<AddCurationResponse>(`/api/v1/coverage/runs/${encodeURIComponent(runId)}/curation/items`, {
      method: "POST",
      body: JSON.stringify({ indices, scores }),
    }),
  coverageRun: (runId: string) => request<CoverageRun>(
    "/api/v1/coverage/runs/" + encodeURIComponent(runId),
  ),
  projectCoverage: (runId: string, method: ProjectionMethod, dimension: 2 | 3) =>
    request<CoverageProjectionResult>(
      "/api/v1/coverage/runs/" + encodeURIComponent(runId) + "/projections",
      { method: "POST", body: JSON.stringify({ method, dimension }) },
    ),
  coverageSparsity: (runId: string, k: number) => request<CoverageSparsityResult>(
    "/api/v1/coverage/runs/" + encodeURIComponent(runId) + "/sparsity",
    { method: "POST", body: JSON.stringify({ k }) },
  ),
  createGroupDiffJob: (input: {
    good_dirs: string[]; bad_dirs: string[]; model_id: string;
    good_folder_grant_ids?: Array<string | null>; bad_folder_grant_ids?: Array<string | null>;
    n_perm: 100 | 200 | 500; alpha: 0.01 | 0.05 | 0.1; top_k: number; seed: number;
  }) => request<{ job_id: string; state: string }>("/api/v1/groupdiff/jobs", {
    method: "POST", body: JSON.stringify(input),
  }),
  groupDiffJob: (jobId: string) => request<JobStatus>(
    "/api/v1/groupdiff/jobs/" + encodeURIComponent(jobId),
  ),
  groupDiffRun: (runId: string) => request<GroupDiffRun>(
    "/api/v1/groupdiff/runs/" + encodeURIComponent(runId),
  ),
  groupDiffBaseUrl: (runId: string, side: "good" | "bad", index: number, overlay: boolean, alpha: number) => {
    const query = new URLSearchParams({ overlay: String(overlay), alpha: String(alpha) });
    return (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/groupdiff/runs/"
      + encodeURIComponent(runId) + "/bases/" + side + "/" + index + "?" + query.toString();
  },
  groupDiffRegionImageUrl: (runId: string, rank: number, side: "good" | "bad", index: number) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/groupdiff/runs/" + encodeURIComponent(runId)
      + "/regions/" + rank + "/images/" + side + "/" + index + ".jpg",
  groupDiffPca: (runId: string) => request<GroupDiffPca>(
    "/api/v1/groupdiff/runs/" + encodeURIComponent(runId) + "/pca",
  ),
  exportGroupDiff: (runId: string, outputDir: string, outputFolderGrantId?: string | null) => request<{ count: number; files: string[] }>(
    "/api/v1/groupdiff/runs/" + encodeURIComponent(runId) + "/exports",
    { method: "POST", body: JSON.stringify({ output_dir: outputDir, output_folder_grant_id: outputFolderGrantId }) },
  ),
  coverageCompleteness: (runId: string, input: CoverageCompletenessInput) =>
    request<CoverageCompletenessResult>(
      "/api/v1/coverage/runs/" + encodeURIComponent(runId) + "/completeness",
      { method: "POST", body: JSON.stringify(input) },
    ),
  mineCoverageCompletenessCandidates: (
    runId: string,
    input: {
      queryId: string;
      folders: string[];
      folderGrantIds: Array<string | null>;
      axis_x: CompletenessAxis;
      axis_y: CompletenessAxis;
      bins: number;
      x: number;
      y: number;
    },
  ) => request<CoverageCompletenessCandidateResult>(
    "/api/v1/coverage/runs/" + encodeURIComponent(runId) + "/completeness/candidates",
    {
      method: "POST",
      body: JSON.stringify({
        query_id: input.queryId,
        folders: input.folders,
        folder_grant_ids: input.folderGrantIds,
        axis_x: input.axis_x,
        axis_y: input.axis_y,
        bins: input.bins,
        x: input.x,
        y: input.y,
      }),
    },
  ),
  coverageCompletenessCandidateThumbnailUrl: (runId: string, queryId: string, index: number) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/coverage/runs/"
      + encodeURIComponent(runId) + "/completeness/candidates/" + encodeURIComponent(queryId) + "/" + index + "/thumbnail",
  coverageCompletenessCandidatesCsv: (runId: string, queryId: string) => requestGetBlob(
    "/api/v1/coverage/runs/" + encodeURIComponent(runId) + "/completeness/candidates/" + encodeURIComponent(queryId) + ".csv",
  ),
  coverageObjectView: (runId: string, input: CoverageObjectViewInput) =>
    request<CoverageObjectView>(
      "/api/v1/coverage/runs/" + encodeURIComponent(runId) + "/object-view",
      { method: "POST", body: JSON.stringify(input) },
    ),
  coverageRootCauses: (runId: string, input: CoverageObjectViewInput & { s1_consistency: number }, signal?: AbortSignal) =>
    request<CoverageRootCauses>(
      "/api/v1/coverage/runs/" + encodeURIComponent(runId) + "/root-causes",
      { method: "POST", body: JSON.stringify(input), signal },
    ),
  coverageCandidateThumbnailUrl: (runId: string, index: number, fullContext = false) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/coverage/runs/"
      + encodeURIComponent(runId) + "/candidates/" + index + "/thumbnail" + (fullContext ? "?full_context=true" : ""),
  coverageThumbnailUrl: (runId: string, index: number, fullContext = false) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/coverage/runs/"
      + encodeURIComponent(runId) + "/images/" + index + "/thumbnail" + (fullContext ? "?full_context=true" : ""),
  labelDisagreement: (runId: string, modelId: string, signal?: AbortSignal) =>
    request<LabelDisagreementView>(
      "/api/v1/runs/" + encodeURIComponent(runId) + "/label-disagreement?" + new URLSearchParams({ model_id: modelId }),
      { signal },
    ),
  rankings: (
    runId: string,
    input: { model_id: string; metric: RankingMetric; label_filter?: string; split_filter?: string },
  ) => {
    const query = new URLSearchParams({ model_id: input.model_id, metric: input.metric });
    if (input.label_filter) query.set("label_filter", input.label_filter);
    if (input.split_filter) query.set("split_filter", input.split_filter);
    return request<RankingResult>(
      "/api/v1/runs/" + encodeURIComponent(runId) + "/rankings?" + query.toString(),
    );
  },
  rankingsCsv: (
    runId: string,
    input: { model_id: string; metric: RankingMetric; label_filter?: string; split_filter?: string },
  ) => {
    const query = new URLSearchParams({ model_id: input.model_id, metric: input.metric });
    if (input.label_filter) query.set("label_filter", input.label_filter);
    if (input.split_filter) query.set("split_filter", input.split_filter);
    return requestGetBlob(
      "/api/v1/runs/" + encodeURIComponent(runId) + "/rankings.csv?" + query.toString(),
    );
  },
  kmeansBlocks: (runId: string, input: KMeansBlocksInput) => request<KMeansBlocks>(
    "/api/v1/runs/" + encodeURIComponent(runId) + "/blocks",
    { method: "POST", body: JSON.stringify(input) },
  ),
  similarImages: (runId: string, input: { model_id: string; query_index: number; k: number }) =>
    request<SimilarSearchResult>("/api/v1/runs/" + encodeURIComponent(runId) + "/similar", {
      method: "POST", body: JSON.stringify(input),
    }),
  similarImagesCsv: async (
    runId: string,
    input: { model_id: string; query_index: number; k: number },
  ): Promise<Blob> => {
    const response = await fetch((window.NATIVEAPP_LOCAL_API || "") +
      "/api/v1/runs/" + encodeURIComponent(runId) + "/similar.csv", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(input),
      });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw new Error(body?.message || body?.detail || "Could not export the similar-image results.");
    }
    return response.blob();
  },
  textSearch: (runId: string, input: { model_id: string; query: string; k: number }) =>
    request<TextSearchResult>("/api/v1/runs/" + encodeURIComponent(runId) + "/text-search", {
      method: "POST", body: JSON.stringify(input),
    }),
  textSearchCsv: (runId: string, input: { model_id: string; query: string; k: number }) =>
    requestBlob("/api/v1/runs/" + encodeURIComponent(runId) + "/text-search.csv", input),
  scanDuplicates: (runId: string, input: DuplicateScanInput) =>
    request<DuplicateScanResult>("/api/v1/runs/" + encodeURIComponent(runId) + "/duplicates", {
      method: "POST", body: JSON.stringify(input),
    }),
  sendDuplicatePairsToLabeling: (
    runId: string,
    input: DuplicateScanInput & { include_handled?: boolean; new_round?: boolean; round_id?: string | null },
  ) => requestLabelingHandoff<DuplicateLabelingHandoffResult>(
    "/api/v1/runs/" + encodeURIComponent(runId) + "/duplicates/labeling-handoff", input),
  duplicatePairsCsv: (runId: string, input: DuplicateScanInput) =>
    requestBlob("/api/v1/runs/" + encodeURIComponent(runId) + "/duplicates.csv", input),
  createComparisonJob: (input: ComparisonJobInput) =>
    request<{ job_id: string; state: string }>("/api/v1/compare/jobs", {
      method: "POST",
      body: JSON.stringify(input),
    }),
  comparisonJob: (jobId: string) => request<ComparisonJobStatus>("/api/v1/compare/jobs/" + encodeURIComponent(jobId)),
  cancelComparison: (jobId: string) => request<{ job_id: string; state: string }>(
    "/api/v1/compare/jobs/" + encodeURIComponent(jobId), { method: "DELETE" },
  ),
  comparison: (runId: string) => request<ComparisonRun>(
    "/api/v1/comparisons/" + encodeURIComponent(runId),
  ),
  addComparisonCuration: (runId: string, selections: ComparisonCurationSelection[], reason = "") =>
    request<AddCurationResponse>("/api/v1/comparisons/" + encodeURIComponent(runId) + "/curation/items", {
      method: "POST",
      body: JSON.stringify({ selections, reason }),
    }),
  projectComparison: (
    runId: string,
    label: string,
    method: ProjectionMethod,
    dimension: 2 | 3,
    filters?: { min_confidence?: number; max_confidence?: number; min_short_px?: number },
  ) => request<ComparisonProjection>(
    "/api/v1/comparisons/" + encodeURIComponent(runId) + "/projections",
    {
      method: "POST",
      body: JSON.stringify({ label, method, dimension, ...filters }),
    },
  ),
  comparisonBlocks: (runId: string, input: {
    label: string; method: ProjectionMethod; k: number; block_id?: number;
    min_confidence: number; max_confidence: number; min_short_px: number;
  }) => request<ComparisonBlocks>("/api/v1/comparisons/" + encodeURIComponent(runId) + "/blocks", {
    method: "POST",
    body: JSON.stringify(input),
  }),
  comparisonImageUrl: (runId: string, side: "a" | "b", index: number, crop = false) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/comparisons/" + encodeURIComponent(runId)
      + "/images/" + side + "/" + index + (crop ? "?crop=1" : ""),
  curationItems: (checkImages = false) => request<CurationItemsResponse>(`/api/v1/curation/items${checkImages ? "?check_images=true" : ""}`),
  snapshotAndClearCurationForModeSwitch: () => request<CurationModeSnapshotResponse>("/api/v1/curation/mode-snapshots", { method: "POST" }),
  restoreCurationModeSnapshot: (snapshotId: string) => request<CurationItemsResponse & { restored: number; skipped: number }>(
    "/api/v1/curation/mode-snapshots/" + encodeURIComponent(snapshotId) + "/restore", { method: "POST" }),
  discardCurationModeSnapshot: (snapshotId: string) => request<{ discarded: boolean }>(
    "/api/v1/curation/mode-snapshots/" + encodeURIComponent(snapshotId), { method: "DELETE" }),
  runImageDetails: (runId: string, index: number, signal?: AbortSignal) =>
    request<RunImageDetails>(`/api/v1/runs/${encodeURIComponent(runId)}/images/${index}/details`, { signal }),
  runCurationStatus: (runId: string, indices: number[], signal?: AbortSignal) =>
    request<{ in_curation: number[] }>(`/api/v1/runs/${encodeURIComponent(runId)}/curation/status`, {
      method: "POST", body: JSON.stringify({ indices }), signal,
    }),
  anomalyCurationItems: () => request<CurationItemsResponse>("/api/v1/curation/items?source=anomaly&original_images=true"),
  curationJournal: () => request<CurationJournal>("/api/v1/curation/journal"),
  saveCurationJournal: (runId: string, indices: number[], reason: string) =>
    request<CurationJournalEntry>(`/api/v1/runs/${encodeURIComponent(runId)}/curation/journal`, {
      method: "POST", body: JSON.stringify({ indices, reason }),
    }),
  curationJournalSelection: (runId: string, entryId: string) => request<{ indices: number[]; recorded: number }>(
    `/api/v1/runs/${encodeURIComponent(runId)}/curation/journal/${encodeURIComponent(entryId)}/selection`),
  curationJournalCsv: () => requestGetBlob("/api/v1/curation/journal/export.csv"),
  previewCurationHandoff: (itemIds: string[], includeHandled = false) =>
    request<CurationHandoffPreview>("/api/v1/curation/labeling-handoff/preview", {
      method: "POST",
      body: JSON.stringify({ item_ids: itemIds, include_handled: includeHandled }),
    }),
  sendCurationToLabeling: (input: {
    item_ids: string[]; include_handled?: boolean; new_round?: boolean; round_id?: string | null;
  }) => requestLabelingHandoff<CurationHandoffResult>("/api/v1/curation/labeling-handoff/send", input),
  activeLearningRounds: () => request<ActiveLearningRoundsResponse>("/api/v1/rounds"),
  attachEvaluationToRound: (roundId: string, evaluationId: string) =>
    request<{ round_id: string; attached: boolean; rounds: ActiveLearningRound[] }>(
      "/api/v1/rounds/" + encodeURIComponent(roundId) + "/evaluations", {
        method: "POST",
        body: JSON.stringify({ evaluation_id: evaluationId }),
      }),
  attachRoundMetric: (roundId: string, input: { name: string; value: number; source?: string; note?: string }) =>
    request<ActiveLearningRoundsResponse>("/api/v1/rounds/" + encodeURIComponent(roundId) + "/metrics", {
      method: "POST",
      body: JSON.stringify(input),
    }),
  runRoundProbe: (roundId: string, runId: string) =>
    request<ProbeEvaluationResult>("/api/v1/rounds/" + encodeURIComponent(roundId) + "/probe", {
      method: "POST",
      body: JSON.stringify({ run_id: runId }),
    }),
  activeLearningCurveAdvice: (metricName: string) =>
    request<LearningCurveAdvice>("/api/v1/rounds/learning-curve/advice?metric_name=" + encodeURIComponent(metricName)),
  labelingHandoffs: () => request<LabelingHandoffsResponse>("/api/v1/labeling/handoffs"),
  recoverLabelingRound: (handoffId: string) => request<{ round_id: string; created: boolean }>(
    `/api/v1/labeling/handoffs/${encodeURIComponent(handoffId)}/recover-round`, { method: "POST" }),
  applyLabelingReadback: (handoffId: string, runId: string) =>
    request<LabelingReadbackResult>("/api/v1/labeling/handoffs/" + encodeURIComponent(handoffId) + "/readback", {
      method: "POST",
      body: JSON.stringify({ run_id: runId }),
    }),
  readbackAudit: () => request<ReadbackAuditResponse>("/api/v1/readback/audit"),
  readbackAuditCsv: () => requestGetBlob("/api/v1/readback/audit.csv"),
  createReadbackVersion: () => requestBlob("/api/v1/readback/versions", {}),
  curationSubsetPreview: (input: CurationSubsetOptions, signal?: AbortSignal) =>
    request<CurationSubsetPreview>("/api/v1/curation/subset/preview", {
      method: "POST",
      body: JSON.stringify(input),
      signal,
    }),
  curationSubsetExport: (input: CurationSubsetOptions & { preview_token: string }) =>
    request<CurationSubsetExport>("/api/v1/curation/subset/export", {
      method: "POST",
      body: JSON.stringify(input),
    }),
  addCuration: (
    runId: string,
    indices: number[],
    source = "manual",
    reason = "",
    scores: Record<number, number> = {},
  ) =>
    request<AddCurationResponse>("/api/v1/runs/" + encodeURIComponent(runId) + "/curation/items", {
      method: "POST",
      body: JSON.stringify({ indices, source, reason, scores }),
    }),
  setCurationReason: (itemIds: string[], reason: string) =>
    request<CurationItemsResponse & { updated: number }>("/api/v1/curation/items/reason", {
      method: "PATCH",
      body: JSON.stringify({ item_ids: itemIds, reason }),
    }),
  removeCurationItem: (itemId: string) => request<CurationItemsResponse & { removed: boolean }>(
    "/api/v1/curation/items/" + encodeURIComponent(itemId), { method: "DELETE" },
  ),
  clearCuration: () => request<{ cleared: number; items: CurationItem[]; total: number }>(
    "/api/v1/curation/items", { method: "DELETE" },
  ),
  curationExport: (format: "csv" | "json" | "zip", source = "all") => {
    const filter = source === "all" ? "" : "?" + new URLSearchParams({ source });
    return requestGetBlob("/api/v1/curation." + format + filter);
  },
  exportAnomalyCuration: () => requestGetBlob("/api/v1/curation.zip?source=anomaly&original_images=true"),
  curationThumbnailUrl: (itemId: string) =>
    (window.NATIVEAPP_LOCAL_API || "") + "/api/v1/curation/items/" + encodeURIComponent(itemId) + "/thumbnail",
  falsePositiveCases: () => request<FalsePositiveCasesResponse>("/api/v1/fp-cases"),
  falsePositiveWorkLog: () => request<{ items: FalsePositiveWorkLogItem[] }>("/api/v1/fp-case-work-log"),
  falsePositiveWorkLogDetail: (jobId: string, signal?: AbortSignal) =>
    request<FalsePositiveWorkLogDetail>("/api/v1/fp-case-work-log/" + encodeURIComponent(jobId), { signal }),
  falsePositiveWorkLogArtifactUrl: (jobId: string, artifact: string) =>
    localApiUrl("/api/v1/fp-case-work-log/" + encodeURIComponent(jobId) + "/artifacts/" + encodeURIComponent(artifact)),
  falsePositiveEffort: (caseId: string) => request<FalsePositiveEffortComparison>("/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/effort"),
  recordFalsePositiveEffort: (caseId: string, input: { expected_revision: number; minutes: number; mode: "add" | "set"; note: string }) =>
    request<FalsePositiveCase>("/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/effort", { method: "POST", body: JSON.stringify(input) }),
  measureFalsePositiveEffort: (caseId: string, input: FalsePositiveEffortMeasurement & { expected_revision: number }) =>
    request<FalsePositiveCase>("/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/effort/measurements", { method: "POST", body: JSON.stringify(input) }),
  correctFalsePositiveMeasurement: (caseId: string, index: number, input: { expected_revision: number; withdrawn: boolean; reason: string }) =>
    request<FalsePositiveCase>("/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/effort/measurements/" + index, { method: "PATCH", body: JSON.stringify(input) }),
  externalModelProfiles: (includeArchived = false) =>
    request<{ items: FalsePositiveExternalProfile[] }>("/api/v1/external-model-profiles" + (includeArchived ? "?include_archived=true" : "")),
  updateExternalModelLibrary: (profileId: string, input: { expected_revision: number; archived: boolean; name: string }) =>
    request<FalsePositiveExternalProfile>("/api/v1/external-model-profiles/" + encodeURIComponent(profileId) + "/library", {
      method: "PATCH", body: JSON.stringify(input),
    }),

  externalModelProfile: (profileId: string, revision: number) => request<FalsePositiveExternalProfile>(
    "/api/v1/external-model-profiles/" + encodeURIComponent(profileId) + `?revision=${revision}`),
  externalModelRuntimes: () => request<{ items: Array<{
    id: ExternalYoloRuntimeId; release: string; installed: boolean; state: string;
  }> }>("/api/v1/external-model-runtimes"),
  uploadExternalModelAsset: (file: File) => uploadFile<FalsePositiveExternalAsset & { created_at: string }>(
    "/api/v1/external-model-assets?filename=" + encodeURIComponent(file.name), file),
  importExternalModelFromFolder: (folder: string, filename: string) => request<FalsePositiveExternalAsset & { created_at: string }>(
    "/api/v1/external-model-assets/from-folder", { method: "POST", body: JSON.stringify({ folder, filename, folder_grant_id: nativeFolderGrants.get(folder)?.grantId || null }) }),
  inspectExternalOnnx: (sha256: string, profile?: { id: string; revision: number }) => request<{ sha256: string; runtime_version: string; inputs: Array<{ name: string; shape: Array<string | number | null>; type: string }>; outputs: Array<{ name: string; shape: Array<string | number | null>; type: string }> }>(
    "/api/v1/external-model-assets/" + encodeURIComponent(sha256) + "/inspect-onnx" + (profile ? "?" + new URLSearchParams({ profile_id: profile.id, revision: String(profile.revision) }) : ""), { method: "POST" }),
  externalModelWeightStatus: (profileId: string, revision: number, signal?: AbortSignal) =>
    request<{ items: ExternalModelWeightAttachment[] }>("/api/v1/external-model-assets/reattach?" + new URLSearchParams({
      profile_id: profileId, revision: String(revision),
    }), { signal }),
  reattachExternalModelWeight: (profileId: string, revision: number, target: ExternalModelWeightAttachment, file: File) =>
    uploadFile<{ items: ExternalModelWeightAttachment[] }>("/api/v1/external-model-assets/reattach?" + new URLSearchParams({
      profile_id: profileId, revision: String(revision), role: target.role, sha256: target.asset.sha256, filename: file.name,
    }), file),
  inspectExternalModelAsset: (sha256: string, input: {
    runtime_id: ExternalYoloRuntimeId; trusted: boolean; head_path?: ExternalYoloHead;
  }) => request<{ inspection: ExternalYoloInspection }>(
    "/api/v1/external-model-assets/" + encodeURIComponent(sha256) + "/inspect", {
      method: "POST",
      body: JSON.stringify(input),
    },
  ),
  createExternalModelProfile: (input: {
    name: string; asset_sha256: string; config: Record<string, unknown>;
    metadata?: { station_name: string; machine_rules: string; based_on_revision?: number };
    gradient_asset_sha256?: string; gradient_config?: Record<string, unknown>;
  }) => request<FalsePositiveExternalProfile>("/api/v1/external-model-profiles", {
    method: "POST",
    body: JSON.stringify(input),
  }),
  reviseExternalModelProfile: (profileId: string, input: {
    expected_revision: number; name?: string; asset_sha256?: string; config?: Record<string, unknown>;
    metadata?: { station_name: string; machine_rules: string; based_on_revision?: number };
    gradient_asset_sha256?: string; gradient_config?: Record<string, unknown>;
  }) => request<FalsePositiveExternalProfile>(
    "/api/v1/external-model-profiles/" + encodeURIComponent(profileId), {
      method: "PATCH",
      body: JSON.stringify(input),
    },
  ),
  externalModelTrials: (profileId: string) =>
    request<{ items: ExternalModelTrial[] }>(externalModelTrialPath(profileId)),
  createExternalModelTrial: (profileId: string, input: { profile_revision: number } &
    ({ case_id: string; source_id: string } | { image: FalsePositiveSourceInput })) =>
    request<ExternalModelTrial>(externalModelTrialPath(profileId), { method: "POST", body: JSON.stringify(input) }),
  externalModelTrialResult: (profileId: string, trialId: string) =>
    request<ExternalModelTrialResult>(externalModelTrialPath(profileId, trialId) + "/result"),
  externalModelTrialPreviewUrl: (profileId: string, trialId: string, kind: "source" | "model_input") =>
    localApiUrl(externalModelTrialPath(profileId, trialId) + "/" + kind + ".png"),
  updateExternalModelTrial: (profileId: string, trialId: string, action: "cancel" | "retry") =>
    request<ExternalModelTrial>(externalModelTrialPath(profileId, trialId) + "/" + action, { method: "POST" }),
  publishExternalModelTrial: (profileId: string, trialId: string) =>
    request<ExternalModelTrialPublication>(externalModelTrialPath(profileId, trialId) + "/publish", { method: "POST" }),
  runExternalModel: (caseId: string, input: {
    expected_revision: number; source_id: string; profile_id: string; profile_revision: number;
    reference?: Record<string, unknown>; score_atol: number; box_atol: number;
  }) => request<{ case: FalsePositiveCase; run: FalsePositiveExternalRun }>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/external-runs", {
      method: "POST",
      body: JSON.stringify(input),
    },
  ),
  bindExternalDetectorTarget: (caseId: string, runId: string, input: {
    expected_revision: number; output_index: number; class_name: string;
  }) => request<{ case: FalsePositiveCase; item_id: string }>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/external-runs/" + encodeURIComponent(runId) + "/target", {
      method: "POST", body: JSON.stringify(input),
    },
  ),
  detectorAttributionContext: (caseId: string, itemId: string) =>
    request<DetectorAttributionContext>(detectorAttributionPath(caseId, itemId)),
  startDetectorAttribution: (caseId: string, itemId: string, input: DetectorAttributionRequest) =>
    request<DetectorAttributionJob>(detectorAttributionPath(caseId, itemId) + "/jobs", {
      method: "POST", body: JSON.stringify(input),
    }),
  detectorAttributionJob: (caseId: string, itemId: string, jobId: string) =>
    request<DetectorAttributionJob>(detectorAttributionPath(caseId, itemId, jobId)),
  cancelDetectorAttribution: (caseId: string, itemId: string, jobId: string) =>
    request<DetectorAttributionJob>(detectorAttributionPath(caseId, itemId, jobId) + "/cancel", { method: "POST" }),
  retryDetectorAttribution: (caseId: string, itemId: string, jobId: string) =>
    request<DetectorAttributionJob>(detectorAttributionPath(caseId, itemId, jobId) + "/retry", { method: "POST" }),
  publishDetectorAttribution: (caseId: string, itemId: string, jobId: string, expectedRevision: number) =>
    request<{ case: FalsePositiveCase; evidence_id: string }>(
      detectorAttributionPath(caseId, itemId, jobId) + "/evidence", {
        method: "POST", body: JSON.stringify({ expected_revision: expectedRevision }),
      },
    ),
  detectorAttributionArtifactUrl: (caseId: string, itemId: string, jobId: string, fileName: string, opacity?: number) =>
    localApiUrl(detectorAttributionPath(caseId, itemId, jobId)
      + "/artifacts/" + encodeURIComponent(fileName) + (opacity === undefined ? "" : `?opacity=${opacity}`)),
  detectorAttributionEvidenceZipUrl: (caseId: string, itemId: string, jobId: string) =>
    localApiUrl(detectorAttributionPath(caseId, itemId, jobId) + "/evidence.zip"),
  savedAttributionAssessment: (caseId: string, attributionId: string) =>
    request<DetectorAssessment & { available_variants: string[] }>(`/api/v1/fp-cases/${encodeURIComponent(caseId)}/attributions/${encodeURIComponent(attributionId)}/assessment`),
  savedAttributionVariantUrl: (caseId: string, attributionId: string, sha: string) =>
    localApiUrl(`/api/v1/fp-cases/${encodeURIComponent(caseId)}/attributions/${encodeURIComponent(attributionId)}/variants/${encodeURIComponent(sha)}`),
  setSavedAttributionQuestion: (caseId: string, attributionId: string, input: { expected_revision: number; question: DetectorQuestion }) =>
    request<DetectorAssessment>(`/api/v1/fp-cases/${encodeURIComponent(caseId)}/attributions/${encodeURIComponent(attributionId)}/assessment/question`, { method: "PATCH", body: JSON.stringify(input) }),
  reviewSavedAttribution: (caseId: string, attributionId: string, input: { expected_revision: number; verdict: DetectorPreservationVerdict; reviewer: string; reason: string; checked: boolean }) =>
    request<DetectorAssessment>(`/api/v1/fp-cases/${encodeURIComponent(caseId)}/attributions/${encodeURIComponent(attributionId)}/assessment/preservation`, { method: "POST", body: JSON.stringify(input) }),
  detectorAssessment: (caseId: string, itemId: string, jobId: string) =>
    request<DetectorAssessment>(detectorAttributionPath(caseId, itemId, jobId) + "/assessment"),
  setDetectorQuestion: (caseId: string, itemId: string, jobId: string, input: {
    expected_revision: number; question: DetectorQuestion;
  }) => request<DetectorAssessment>(detectorAttributionPath(caseId, itemId, jobId) + "/assessment/question", {
    method: "PATCH", body: JSON.stringify(input),
  }),
  reviewDetectorPerturbations: (caseId: string, itemId: string, jobId: string, input: {
    expected_revision: number; verdict: DetectorPreservationVerdict; reviewer: string; reason: string; checked: boolean;
  }) => request<DetectorAssessment>(detectorAttributionPath(caseId, itemId, jobId) + "/assessment/preservation", {
    method: "POST", body: JSON.stringify(input),
  }),
  prepareDetectorComparisonRegion: (caseId: string, itemId: string, jobId: string, input: {
    expected_revision: number; roi: [number, number, number, number] | null;
  }) => request<{ case: FalsePositiveCase; item_id: string; source_id: string;
                   attribution_evidence_id: string; region_evidence_id: string | null }>(
    detectorAttributionPath(caseId, itemId, jobId) + "/comparison-region", {
      method: "POST", body: JSON.stringify(input),
    }),
  externalModelInputPreviewUrl: (caseId: string, runId: string) =>
    localApiUrl("/api/v1/fp-cases/" + encodeURIComponent(caseId)
      + "/external-runs/" + encodeURIComponent(runId) + "/input-preview.png"),
  externalModelEvidence: (caseId: string, runId: string) => requestGetBlob(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/external-runs/"
      + encodeURIComponent(runId) + "/evidence.json",
  ),
  externalModelEvidenceZip: (caseId: string, runId: string) => requestGetBlob(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/external-runs/"
      + encodeURIComponent(runId) + "/evidence.zip",
  ),
  saveFalsePositiveEvaluationDefaults: (caseId: string, input: {
    expected_revision: number; baseline_profile_id: string; baseline_profile_revision: number;
    candidate_profile_id: string; candidate_profile_revision: number;
  }) => request<FalsePositiveCase>("/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/evaluation-defaults", {
    method: "PUT", body: JSON.stringify(input),
  }),
  saveFalsePositiveCaseModel: (caseId: string, input: {
    expected_revision: number; role: "baseline" | "candidate"; folder: string; filename: string; config: Record<string, unknown>;
  }) => request<FalsePositiveCase>("/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/evaluation-case-model", {
    method: "PUT", body: JSON.stringify({ ...input, folder_grant_id: nativeFolderGrants.get(input.folder)?.grantId || null }),
  }),
  startFalsePositiveEvaluation: (caseId: string, input: {
    expected_revision: number;
    model_source?: "library" | "case";
    baseline_profile_id: string;
    baseline_profile_revision: number;
    candidate_profile_id: string;
    candidate_profile_revision: number;
    manifest?: Record<string, unknown>;
    reference_dataset?: {
      dataset_id: string;
      dataset_fingerprint: string;
      purpose: "case_regression" | "independent";
      independent_declared: boolean;
      split_basis: string;
      confirmations: Record<string, unknown>;
    };
    base_dir?: string;
    min_support: number;
    max_miss_increase: number;
    min_fp_reduction: number;
  }) => request<{ job: FalsePositiveEvaluationJob }>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/evaluations", {
      method: "POST",
      body: JSON.stringify({ ...input, background: true }),
    },
  ),
  falsePositiveEvaluationJobs: (caseId: string) => request<{ items: FalsePositiveEvaluationJob[] }>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/evaluation-jobs",
  ),
  falsePositiveEvaluationJob: (caseId: string, jobId: string, action?: "cancel" | "retry") =>
    request<FalsePositiveEvaluationJob>(
      "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/evaluation-jobs/" + encodeURIComponent(jobId) + (action ? "/" + action : ""),
      action ? { method: "POST" } : undefined,
    ),
  saveFalsePositiveEvaluationResult: (caseId: string, jobId: string) =>
    request<{ case: FalsePositiveCase; evaluation: FalsePositiveEvaluation }>(
      "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/evaluation-jobs/" + encodeURIComponent(jobId) + "/result",
      { method: "POST" },
    ),
  exportFalsePositiveTraining: (caseId: string, input: {
    expected_revision: number;
    complete_images: string[];
    class_assignments: Record<string, string>;
    class_names: string[];
    reviewer: string;
    reason: string;
    confirmed_complete: boolean;
  }) => request<{ case: FalsePositiveCase; training_export: FalsePositiveTrainingExport }>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/training-exports", {
      method: "POST",
      body: JSON.stringify(input),
    },
  ),
  falsePositiveTrainingZip: (caseId: string, exportId: string) => requestGetBlob(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/training-exports/"
      + encodeURIComponent(exportId) + "/archive.zip",
  ),
  falsePositiveCase: (caseId: string) =>
    request<FalsePositiveCase>("/api/v1/fp-cases/" + encodeURIComponent(caseId)),
  legacyWorkAction: (jobId: string, action: "cancel" | "retry" | "publish", folders?: Record<string, string | null>) =>
    request<{ id: string; case?: FalsePositiveCase }>(`/api/v1/fp-case-work-log/${encodeURIComponent(jobId)}/legacy-${action}`, { method: "POST", body: JSON.stringify(folders ?? {}) }),
  falsePositiveSourceMatches: (input: FalsePositiveSourceInput) => request<{ items: Array<{ id: string; title: string }> }>(
    "/api/v1/fp-cases/source-matches", { method: "POST", body: JSON.stringify(input) },
  ),
  createFalsePositiveCase: (input: FalsePositiveSourceInput & {
    title: string;
    description: string;
    external_model_id: string;
    threshold: string;
    raw_output: string;
  }) => request<FalsePositiveCase>("/api/v1/fp-cases", {
    method: "POST",
    body: JSON.stringify(input),
  }),
  addFalsePositiveSource: (caseId: string, expectedRevision: number, input: FalsePositiveSourceInput) => request<FalsePositiveCase>("/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/sources", {
    method: "POST",
    body: JSON.stringify({ expected_revision: expectedRevision, ...input }),
  }),
  updateFalsePositiveReportContext: (caseId: string, expectedRevision: number, input: {
    description: string; external_model_id: string; threshold: string; raw_output: string;
  }) => request<FalsePositiveCase>(`/api/v1/fp-cases/${encodeURIComponent(caseId)}/reported-context`, {
    method: "PATCH", body: JSON.stringify({ expected_revision: expectedRevision, ...input }),
  }),
  restoreFalsePositiveSource: (caseId: string, sourceId: string, expectedRevision: number, source_base64: string) =>
    request<{ source_id: string; sha256: string }>(
      `/api/v1/fp-cases/${encodeURIComponent(caseId)}/sources/${encodeURIComponent(sourceId)}/restore`, {
        method: "POST", body: JSON.stringify({ expected_revision: expectedRevision, source_base64 }),
      },
    ),
  addFalsePositiveRegion: (caseId: string, expectedRevision: number, input: {
    source_id: string;
    roi: number[];
    label: string;
    score: number | null;
    prediction_id?: string;
  }) => request<{ case: FalsePositiveCase; item_id: string }>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/regions", {
      method: "POST",
      body: JSON.stringify({ expected_revision: expectedRevision, ...input }),
    },
  ),
  importFalsePositiveYolo: (caseId: string, expectedRevision: number, input: {
    source_id: string;
    filename: string;
    content: string;
  }) => request<{ case: FalsePositiveCase; imported: number }>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/predictions/yolo", {
      method: "POST",
      body: JSON.stringify({ expected_revision: expectedRevision, ...input }),
    },
  ),
  reviewFalsePositiveRegion: (caseId: string, itemId: string, expectedRevision: number, input: {
    verdict: FalsePositiveRegion["review"]["verdict"];
    reviewer: string;
    reason: string;
  }) => request<FalsePositiveCase>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/regions/" + encodeURIComponent(itemId) + "/review", {
      method: "PATCH",
      body: JSON.stringify({ expected_revision: expectedRevision, ...input }),
    },
  ),
  searchFalsePositiveCase: (caseId: string, input: FalsePositiveComparisonFolders & {
    expected_revision: number;
    item_id: string;
    normal_dataset_id?: string;
    defect_dataset_id?: string;
    candidate_scope: "whole_image" | "same_roi";
    limit: number;
    top_k: number;
    include_history: boolean;
    attribution_evidence_id?: string;
    background?: boolean;
  }) => request<{ case: FalsePositiveCase; search_id: string } | { job: FalsePositiveComparisonJob }>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/searches", {
      method: "POST",
      body: JSON.stringify(input),
    },
  ),
  falsePositiveComparisonJobs: (caseId: string) => request<{ items: FalsePositiveComparisonJob[] }>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/comparison-jobs",
  ),
  falsePositiveComparisonJob: (caseId: string, jobId: string, action?: "cancel" | "retry", folders?: FalsePositiveComparisonFolders) =>
    request<FalsePositiveComparisonJob>(
      "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/comparison-jobs/" + encodeURIComponent(jobId) + (action ? "/" + action : ""),
      action ? { method: "POST", ...(folders ? { body: JSON.stringify(folders) } : {}) } : undefined,
    ),
  saveFalsePositiveComparisonResult: (caseId: string, jobId: string) =>
    request<{ case: FalsePositiveCase; search_id: string }>(
      "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/comparison-jobs/" + encodeURIComponent(jobId) + "/result",
      { method: "POST" },
    ),
  addFalsePositiveSearchCandidate: (
    caseId: string,
    searchId: string,
    resultId: string,
    expectedRevision: number,
    category: FalsePositiveSearchRow["category"],
  ) => request<{ case: FalsePositiveCase; added: boolean }>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/searches/"
      + encodeURIComponent(searchId) + "/results/" + encodeURIComponent(resultId) + "/candidate", {
      method: "POST",
      body: JSON.stringify({ expected_revision: expectedRevision, category }),
    },
  ),
  upsertFalsePositiveClaim: (caseId: string, expectedRevision: number, input: {
    claim_id?: string;
    kind: FalsePositiveClaim["kind"];
    text: string;
    evidence_ids: string[];
  }) => request<{ case: FalsePositiveCase; claim_id: string }>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/claims", {
      method: "PUT",
      body: JSON.stringify({ expected_revision: expectedRevision, ...input }),
    },
  ),
  setFalsePositiveReplyStatus: (caseId: string, expectedRevision: number, status: "draft" | "replied") =>
    request<{ case: FalsePositiveCase; changed: boolean }>(
      "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/reply-status", {
        method: "PATCH",
        body: JSON.stringify({ expected_revision: expectedRevision, status }),
      },
    ),
  falsePositiveCaseReport: (caseId: string, format: "md" | "json") => requestGetBlob(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/report." + format,
  ),
  reviewFalsePositiveCandidate: (caseId: string, candidateId: string, expectedRevision: number, input: {
    verdict: FalsePositiveRegion["review"]["verdict"];
    reviewer: string;
    reason: string;
  }) => request<FalsePositiveCase>(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/candidates/"
      + encodeURIComponent(candidateId) + "/review", {
      method: "PATCH",
      body: JSON.stringify({ expected_revision: expectedRevision, ...input }),
    },
  ),
  prepareFalsePositiveReviewBatch: (caseId: string, expectedRevision: number) =>
    request<{ case: FalsePositiveCase; batch_id: string; round_id: string; counts: Record<string, number> }>(
      "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/batches", {
        method: "POST",
        body: JSON.stringify({ expected_revision: expectedRevision }),
      },
    ),
  falsePositiveReviewBatchManifest: (caseId: string, batchId: string) => requestGetBlob(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/batches/"
      + encodeURIComponent(batchId) + "/manifest",
  ),
  falsePositiveReviewBatchZip: (caseId: string, batchId: string) => requestGetBlob(
    "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/batches/"
      + encodeURIComponent(batchId) + "/archive.zip",
  ),
  applyFalsePositiveReviewReturn: (caseId: string, batchId: string, expectedRevision: number, manifest: unknown) =>
    request<{ case: FalsePositiveCase; applied: number; counts: Record<string, number>; training_ready_images: 0 }>(
      "/api/v1/fp-cases/" + encodeURIComponent(caseId) + "/batches/"
        + encodeURIComponent(batchId) + "/return", {
        method: "POST",
        body: JSON.stringify({ expected_revision: expectedRevision, manifest }),
      },
    ),
  falsePositiveCandidateImageUrl: (caseId: string, candidateId: string) =>
    localApiUrl("/api/v1/fp-cases/" + encodeURIComponent(caseId)
      + "/candidates/" + encodeURIComponent(candidateId) + "/image"),
  falsePositiveSourceImageUrl: (caseId: string, sourceId: string) =>
    localApiUrl("/api/v1/fp-cases/" + encodeURIComponent(caseId)
      + "/sources/" + encodeURIComponent(sourceId) + "/image"),
  falsePositiveSearchImageUrl: (caseId: string, searchId: string, resultId: string) =>
    localApiUrl("/api/v1/fp-cases/" + encodeURIComponent(caseId)
      + "/searches/" + encodeURIComponent(searchId) + "/results/" + encodeURIComponent(resultId) + "/image"),
};

async function requestBlob(path: string, body: unknown, signal?: AbortSignal): Promise<Blob> {
  const response = await fetch(localApiUrl(path), {
    method: "POST", signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    const error = localApiError(payload, document.documentElement.lang === "en" ? "Could not export the results." : "無法匯出結果。");
    throw Object.assign(error, { status: response.status, payload });
  }
  return response.blob();
}

async function requestGetBlob(path: string): Promise<Blob> {
  const response = await fetch(localApiUrl(path));
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw localApiError(payload, document.documentElement.lang === "en" ? "Could not export the results." : "無法匯出結果。");
  }
  return response.blob();
}

export type HostFolderResult = {
  canceled?: boolean;
  code?: string;
  error?: string;
  path?: string;
  paths?: string[];
  display_name?: string;
  grant_id?: string;
};

declare global {
  interface Window {
    NATIVEAPP_LOCAL_API?: string;
    cimHost?: {
      chooseFile?: () => Promise<HostFolderResult>;
    };
  }
}

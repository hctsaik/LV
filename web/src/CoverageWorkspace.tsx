import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import type {
  CoverageObjectView,
  CoverageObjectViewInput,
  CoverageCandidateRole,
  CoverageCandidateView,
  CoverageCandidateViewInput,
  CoverageCandidateWorkRecord,
  CoverageRootCauses,
  CoverageRun,
  CoverageUnit,
  ComparisonObjectPolicy,
  JobStatus,
  ModelOption,
  ProjectionMethod,
} from "./api";
import AttributeCompleteness from "./AttributeCompleteness";
import CoverageLabelingHandoff from "./CoverageLabelingHandoff";
import { api } from "./api";
import { useUiLanguage } from "./UiLanguage";
import ScatterPlot2D from "./ScatterPlot2D";
import ScatterPlot3D from "./ScatterPlot3D";
import { coverageCandidateLabel, coverageClassColors, coveragePlotPresentation, unknownCoverageClassColor } from "./coverageChartPresentation";
import { visualizeSceneTitles } from "./visualizeChartPresentation";
import "./coverageWorkspace.css";

const projectionOptions: Array<{ value: ProjectionMethod; label: string; zh: string }> = [
  { value: "pca", label: "PCA", zh: "PCA" },
  { value: "tsne", label: "t-SNE", zh: "t-SNE" },
  { value: "umap", label: "UMAP", zh: "UMAP" },
  { value: "lda", label: "LDA (supervised)", zh: "LDA（監督）" },
  { value: "sumap", label: "Supervised UMAP", zh: "監督 UMAP" },
];
const defaultObjectPolicy: ComparisonObjectPolicy = { pad: 0.12, target_res: 224, head: "cls" };
const objectPolicyResolutions: ComparisonObjectPolicy["target_res"][] = [168, 196, 224, 280, 336, 392, 448];

function pause(ms: number) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

function sparsestBlock(view: CoverageObjectView | null) {
  return view?.blocks.reduce<CoverageObjectView["blocks"][number] | null>((best, block) => (
    best === null || block.mean_sparsity > best.mean_sparsity ? block : best
  ), null)?.block_id ?? null;
}

function CoverageClassBadge({ label, colors }: { label: string; colors: ReadonlyMap<string, string> }) {
  const { t } = useUiLanguage();
  const background = colors.get(label) ?? unknownCoverageClassColor;
  const [r, g, b] = [1, 3, 5].map((start) => {
    const rgb = Number.parseInt(background.slice(start, start + 2), 16) / 255;
    return rgb <= 0.04045 ? rgb / 12.92 : ((rgb + 0.055) / 1.055) ** 2.4;
  });
  const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  return <span className="coverage-image-label" title={label || undefined}
    style={{ background, color: luminance < 0.179 ? "#fff" : "#000" }}>{label || t("(unlabeled)", "（未標註）")}</span>;
}

export default function CoverageWorkspace({
  objectFilters,
  active,
  models,
  connected,
  loadingModels,
  onCurationCountChange,
}: {
  objectFilters: import("./objectFilters").ObjectFilters;
  active: boolean;
  models: ModelOption[];
  connected: boolean;
  loadingModels: boolean;
  onCurationCountChange?: (count: number) => void;
}) {
  const { language, t } = useUiLanguage();
  const [setupOpen, setSetupOpen] = useState(true);
  const [folders, setFolders] = useState<string[]>([]);
  const [folderDraft, setFolderDraft] = useState("");
  const [candidateFolders, setCandidateFolders] = useState<string[]>([]);
  const [candidateFolderDraft, setCandidateFolderDraft] = useState("");
  const [candidateRole, setCandidateRole] = useState<CoverageCandidateRole>("pool");
  const [modelId, setModelId] = useState("");
  const [unit, setUnit] = useState<CoverageUnit>("auto");
  const [coverageObjectMode, setCoverageObjectMode] = useState<"scatter" | "blocks">("scatter");
  const [method, setMethod] = useState<ProjectionMethod>("sumap");
  const [dimension, setDimension] = useState<2 | 3>(2);
  const [k, setK] = useState(10);
  const [objectPolicy, setObjectPolicy] = useState<ComparisonObjectPolicy>(defaultObjectPolicy);
  const [objectPolicyDraft, setObjectPolicyDraft] = useState<ComparisonObjectPolicy>(defaultObjectPolicy);
  const [objectPolicySubmitting, setObjectPolicySubmitting] = useState(false);
  const [objectPolicyJob, setObjectPolicyJob] = useState<JobStatus | null>(null);
  const [blockK, setBlockK] = useState(8);
  const [activeBlockId, setActiveBlockId] = useState<number | null>(null);
  const [blockSort, setBlockSort] = useState<"sparse" | "small" | "id">("sparse");
  const [blockAddCount, setBlockAddCount] = useState(12);
  const [worklistCount, setWorklistCount] = useState(12);
  const [rankedExportBusy, setRankedExportBusy] = useState(false);
  const [addingMainToCuration, setAddingMainToCuration] = useState(false);
  const [classNamesDraft, setClassNamesDraft] = useState("");
  const [classFile, setClassFile] = useState<{ filename: string; names: string[] } | null>(null);
  const [fullContext, setFullContext] = useState(false);
  const [galleryLimit, setGalleryLimit] = useState(12);
  const [s1Consistency, setS1Consistency] = useState(0.9);
  const [s1Edited, setS1Edited] = useState(false);
  const [rootCauses, setRootCauses] = useState<CoverageRootCauses | null>(null);
  const [rootCauseBusy, setRootCauseBusy] = useState(false);
  const [rootCauseError, setRootCauseError] = useState("");
  const [rootCauseOpen, setRootCauseOpen] = useState(false);
  const [classFilter, setClassFilter] = useState("");
  const { minShortPx, confidenceMin, confidenceMax, setMinShortPx, setConfidenceMin, setConfidenceMax } = objectFilters;
  const [colorMode, setColorMode] = useState<"class" | "sparsity">("class");
  const [run, setRun] = useState<CoverageRun | null>(null);
  const [attributeRun, setAttributeRun] = useState<CoverageRun | null>(null);
  const objectRunId = useRef<string | null>(null);
  const activeSourceKey = useRef<string | null>(null);
  const [viewMode, setViewMode] = useState<"embedding" | "attribute">("embedding");
  const [objectView, setObjectView] = useState<CoverageObjectView | null>(null);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [candidateJob, setCandidateJob] = useState<JobStatus | null>(null);
  const [candidateView, setCandidateView] = useState<CoverageCandidateView | null>(null);
  const [candidatePreviewLimit, setCandidatePreviewLimit] = useState(60);
  const [candidateReady, setCandidateReady] = useState(false);
  const [selectedIndices, setSelectedIndices] = useState<number[]>([]);
  const [selectedCandidateIndices, setSelectedCandidateIndices] = useState<number[]>([]);
  const [busy, setBusy] = useState(false);
  const [candidateBusy, setCandidateBusy] = useState(false);
  const [candidateViewBusy, setCandidateViewBusy] = useState(false);
  const [projectionBusy, setProjectionBusy] = useState(false);
  const [sparsityBusy, setSparsityBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const setupToggle = useRef<HTMLButtonElement>(null);
  const folderInput = useRef<HTMLInputElement>(null);
  const candidateFolderInput = useRef<HTMLInputElement>(null);
  const modelInput = useRef<HTMLSelectElement>(null);
  const runButton = useRef<HTMLButtonElement>(null);
  const projectionRequest = useRef(0);
  const sparsityRequest = useRef(0);
  const objectViewRequest = useRef(0);
  const candidateViewRequest = useRef(0);
  const appliedObjectFilters = useRef("");
  const rootCauseRequest = useRef<AbortController | null>(null);

  useEffect(() => {
    if (active) setSetupOpen(true);
  }, [active]);

  useEffect(() => {
    if (models.some((model) => model.model_id === modelId && model.available)) return;
    const preferred = models.find((model) => model.model_id === "dinov2_vits14" && model.available)
      || models.find((model) => model.available);
    if (modelId !== (preferred?.model_id ?? "")) setModelId(preferred?.model_id ?? "");
  }, [models, modelId]);

  useEffect(() => {
    rootCauseRequest.current?.abort();
    setRootCauses(null);
    setRootCauseBusy(false);
    setRootCauseError("");
    if (!active || !rootCauseOpen || !run || busy || projectionBusy || sparsityBusy || coverageObjectMode === "blocks") return;
    const timer = window.setTimeout(() => void diagnoseCoverage(), 200);
    return () => {
      window.clearTimeout(timer);
      rootCauseRequest.current?.abort();
    };
  }, [active, rootCauseOpen, run?.run_id, objectView, k, s1Consistency, busy, projectionBusy, sparsityBusy, coverageObjectMode]);

  const classNames = classFile?.names || classNamesDraft.split(/[,，\r\n]+/).map((name) => name.trim()).filter(Boolean);

  const visiblePoints = run?.unit === "object" ? (objectView?.points || []) : (run?.points || []);
  const visibleScores = run?.unit === "object" ? (objectView?.sparsity || []) : (run?.sparsity || []);
  const plottedPoints = candidateView?.main_points || visiblePoints;
  const plottedScores = candidateView?.main_sparsity || visibleScores;
  const scoredPoints = useMemo(() => plottedPoints.map((record, position) => ({ record, score: plottedScores[position] })),
    [plottedPoints, plottedScores]);
  const pointsByIndex = useMemo(() => new Map(scoredPoints.map((entry) => [entry.record.index, entry])), [scoredPoints]);
  const selectedRecords = selectedIndices.flatMap((index) => pointsByIndex.get(index) ?? []);
  const hasSelectedRecords = selectedRecords.length > 0;
  const sparseExamples = useMemo(() => [...scoredPoints].sort((left, right) => right.score - left.score
    || right.record.index - left.record.index).slice(0, galleryLimit), [scoredPoints, galleryLimit]);
  const mainGalleryRecords = hasSelectedRecords ? selectedRecords.slice(0, galleryLimit) : sparseExamples;
  const plotSelectionCount = selectedIndices.length + selectedCandidateIndices.length;
  const labels = useMemo(() => [...new Set(plottedPoints.map((point) => point.label))].sort(), [plottedPoints]);
  const classColors = useMemo(() => coverageClassColors(run?.points ?? []), [run]);
  const effectiveColorMode = labels.length > 1 ? colorMode : "sparsity";
  const candidatePoints = candidateView?.candidate_points || [];
  const worklistLimit = candidateView?.work_indices.length ?? 0;
  const rankedCount = Math.min(worklistLimit, candidateView?.block_id == null ? worklistCount : blockAddCount);
  const candidatePointsByIndex = useMemo(() => new Map(candidatePoints.map((point) => [point.index, point])), [candidatePoints]);
  const rankedPreview = (candidateView?.work_indices.slice(0, Math.min(rankedCount, candidatePreviewLimit)) ?? [])
    .flatMap((index) => {
      const point = candidatePointsByIndex.get(index);
      return point ? [{ ...point, score: candidateView?.work_scores[index] ?? 0 }] : [];
    });
  const missingObjectClasses = run?.unit === "object" ? run.class_names.filter((name) => !run.records.some((record) => record.label === name)) : [];
  const displayedBlocks = [...(objectView?.blocks || [])].sort((left, right) => {
    if (blockSort === "id") return left.block_id - right.block_id;
    if (blockSort === "small" && left.count !== right.count) return left.count - right.count;
    return right.mean_sparsity - left.mean_sparsity || left.block_id - right.block_id;
  });
  const selectedCandidatePoints = useMemo(() => candidatePoints
    .filter((point) => selectedCandidateIndices.includes(point.index)),
  [candidatePoints, selectedCandidateIndices]);
  const objectPolicyTuning = objectPolicySubmitting || (objectPolicyJob !== null
    && ["queued", "running", "cancelling"].includes(objectPolicyJob.state));
  const canChooseFolder = typeof window.cimHost?.chooseFile === "function";
  const showsObjectSetup = viewMode === "embedding" && (coverageObjectMode === "blocks" || unit === "object" || run?.unit === "object");
  const hasFolder = folders.length > 0 || folderDraft.trim().length > 0;
  const canRun = !busy && !candidateBusy && !objectPolicyTuning && connected && !loadingModels && !!modelId;

  function jobMessage(status: JobStatus, candidate = false) {
    if (language === "en") return status.message;
    return {
      queued: "正在等候啟動",
      running: status.phase === "discovery" ? (candidate ? "正在掃描候選資料夾" : "正在掃描影像資料夾")
        : (candidate ? "正在擷取候選影像特徵" : status.message.toLowerCase().includes("object") ? "正在擷取物件特徵" : "正在擷取影像特徵"),
      cancelling: "正在取消分析",
      completed: "分析完成",
      failed: "分析失敗",
      cancelled: "分析已取消",
    }[status.state];
  }

  function warningMessage(warning: string) {
    if (language === "en") return warning;
    const projection = /^(\S+).*?PCA is shown instead\.$/.exec(warning);
    if (projection) {
      const methodName = projectionOptions.find((option) => option.value === projection[1])?.zh ?? projection[1];
      const minimum = /at least (\d+|four) images/.exec(warning);
      if (!minimum) return `${methodName} 投影無法使用，已改用 PCA。`;
      const count = minimum[1] === "four" ? 4 : minimum[1];
      const requirement = warning.includes("two classes") ? `至少兩類共 ${count} 張影像` : `至少 ${count} 張影像`;
      return `${methodName} 需要${requirement}，已改用 PCA。`;
    }
    const missingCandidate = /^No candidate objects match (.+)\. Check candidate class names or choose another class\.$/.exec(warning);
    if (missingCandidate) return `找不到「${missingCandidate[1]}」類別的候選物件。請檢查候選類別名稱或改選其他類別。`;
    return ({
      "No objects match the current class and filters.": "沒有符合目前類別與篩選條件的物件。",
      "No candidates match the current confidence and source-size filters.": "沒有符合目前信心值與來源尺寸條件的候選。",
      "No main records match the current class and object filters; coverage cannot be measured.": "主資料中沒有符合目前類別與篩選條件的物件，無法衡量覆蓋率。",
    } as Record<string, string>)[warning] ?? warning;
  }

  function objectViewInput(overrides: Partial<CoverageObjectViewInput> = {}): CoverageObjectViewInput {
    return {
      class_label: classFilter || null,
      min_short_px: minShortPx,
      confidence_min: confidenceMin,
      confidence_max: confidenceMax,
      method,
      dimension,
      k,
      block_k: blockK,
      ...overrides,
    };
  }

  function candidateViewInput(overrides: Partial<CoverageCandidateViewInput> = {}): CoverageCandidateViewInput {
    const role = overrides.role ?? candidateRole;
    const blockId = overrides.block_id === undefined ? activeBlockId : overrides.block_id;
    return {
      role: candidateRole,
      class_label: classFilter || null,
      min_short_px: minShortPx,
      confidence_min: confidenceMin,
      confidence_max: confidenceMax,
      method,
      dimension,
      k,
      ...overrides,
      block_id: role === "pool" ? blockId : null,
      block_k: blockK,
      limit: role === "pool" && blockId !== null ? 24 : 60,
    };
  }

  function invalidateCandidateView(clearSelection = false, resetBlock = false) {
    ++candidateViewRequest.current;
    setCandidateView(null);
    setCandidateViewBusy(false);
    if (clearSelection) setSelectedCandidateIndices([]);
    if (resetBlock) setActiveBlockId(null);
  }

  async function refreshObjectView(overrides: Partial<CoverageObjectViewInput> = {}) {
    if (!run || run.unit !== "object") return;
    const requestId = ++objectViewRequest.current;
    setProjectionBusy(true);
    setError("");
    try {
      const result = await api.coverageObjectView(run.run_id, objectViewInput(overrides));
      if (objectViewRequest.current !== requestId) return;
      setObjectView(result);
      setSelectedIndices((current) => current.filter((index) => result.points.some((point) => point.index === index)));
      return result;
    } catch (reason) {
      if (objectViewRequest.current === requestId) {
        setError(reason instanceof Error ? reason.message : t("Could not update the object coverage view.", "無法更新物件覆蓋圖。"));
      }
    } finally {
      if (objectViewRequest.current === requestId) setProjectionBusy(false);
    }
  }

  async function refreshCandidateView(
    overrides: Partial<CoverageCandidateViewInput> = {},
    allowNewCandidateSet = false,
  ) {
    if (!run || (!candidateReady && !allowNewCandidateSet)) return;
    const requestId = ++candidateViewRequest.current;
    const runId = run.run_id;
    setCandidateViewBusy(true);
    setError("");
    setCandidateView(null);
    try {
      const result = await api.coverageCandidateView(runId, candidateViewInput(overrides));
      if (candidateViewRequest.current !== requestId) return;
      setCandidateView(result);
      setCandidatePreviewLimit(60);
      setBlockAddCount((current) => Math.min(Math.max(1, current), result.work_indices.length));
      setSelectedCandidateIndices((current) => current.filter((index) =>
        result.candidate_points.some((point) => point.index === index),
      ));
    } catch (reason) {
      if (candidateViewRequest.current === requestId) {
        setError(reason instanceof Error ? reason.message : t("Could not update the candidate comparison.", "無法更新候選對照。"));
      }
    } finally {
      if (candidateViewRequest.current === requestId) setCandidateViewBusy(false);
    }
  }

  useEffect(() => {
    if (!active || !run || run.unit !== "object" || confidenceMin > confidenceMax) return;
    const key = JSON.stringify([run.run_id, minShortPx, confidenceMin, confidenceMax, classFilter, blockK]);
    if (key === appliedObjectFilters.current) return;
    appliedObjectFilters.current = key;
    let completed = false;
    const timer = window.setTimeout(() => {
      setActiveBlockId(null);
      setSelectedCandidateIndices([]);
      void (async () => {
        const updated = await refreshObjectView();
        if (appliedObjectFilters.current !== key || !updated) return;
        const block = coverageObjectMode === "blocks" ? sparsestBlock(updated) : null;
        setActiveBlockId(block);
        if (block !== null) setSelectedIndices(updated.points.filter((point) => point.block_id === block).map((point) => point.index));
        await refreshCandidateView({ block_id: block });
        completed = true;
      })();
    }, 200);
    return () => {
      window.clearTimeout(timer);
      if (!completed) {
        if (appliedObjectFilters.current === key) appliedObjectFilters.current = "";
        objectViewRequest.current += 1;
        candidateViewRequest.current += 1;
        setProjectionBusy(false);
        setCandidateViewBusy(false);
      }
    };
  }, [active, run?.run_id, minShortPx, confidenceMin, confidenceMax, classFilter, blockK]);

  function addFolder(value = folderDraft) {
    const path = value.trim();
    if (!path) return;
    setFolders((current) => current.includes(path) ? current : [...current, path]);
    setFolderDraft("");
    setNotice("");
  }

  async function chooseFolder() {
    setError("");
    if (!window.cimHost?.chooseFile) {
      folderInput.current?.focus();
      return;
    }
    try {
      const chosen = await api.chooseNativeFolders();
      chosen.forEach((path) => addFolder(path));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("The folder picker failed.", "無法開啟資料夾選擇器。"));
    }
  }

  function addCandidateFolder(value = candidateFolderDraft) {
    const path = value.trim();
    if (!path) return;
    const nextFolders = candidateFolders.includes(path) ? candidateFolders : [...candidateFolders, path];
    if (nextFolders.length === candidateFolders.length) return;
    setCandidateFolders(nextFolders);
    setCandidateFolderDraft("");
    invalidateCandidateView(true);
    setCandidateReady(false);
    setNotice("");
    if (run && coverageObjectMode === "scatter" && activeBlockId === null && !busy && !candidateBusy) {
      void startCandidateAnalysis(nextFolders);
    }
  }

  async function chooseCandidateFolder() {
    setError("");
    if (!window.cimHost?.chooseFile) {
      candidateFolderInput.current?.focus();
      return;
    }
    try {
      const chosen = await api.chooseNativeFolders();
      if (!chosen.length) return;
      const nextFolders = [...new Set([...candidateFolders, ...chosen])];
      if (nextFolders.length === candidateFolders.length) return;
      setCandidateFolders(nextFolders);
      invalidateCandidateView(true);
      setCandidateReady(false);
      setNotice("");
      if (coverageObjectMode === "scatter" && activeBlockId === null && run && !busy && !candidateBusy) {
        await startCandidateAnalysis(nextFolders);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("The candidate folder picker failed.", "無法開啟候選資料夾選擇器。"));
    }
  }

  async function runObjectPolicyAutotune() {
    if (!folders.length || !modelId) return;
    setError("");
    setNotice("");
    setObjectPolicyJob(null);
    setObjectPolicySubmitting(true);
    try {
      const created = await api.createObjectPolicyAutotuneJob({
        folders,
        folderGrantIds: api.folderGrantIds(folders),
        classNames,
        modelId,
      });
      setObjectPolicyJob({
        job_id: created.job_id,
        state: "queued",
        phase: "queued",
        done: 0,
        total: 0,
        percent: 0,
        message: t("Waiting to start", "等候啟動"),
        run_id: null,
        error: null,
        can_cancel: true,
      });
      let latest: JobStatus | null = null;
      const deadline = Date.now() + 10 * 60_000;
      while (Date.now() < deadline) {
        latest = await api.job(created.job_id);
        setObjectPolicyJob(latest);
        if (["completed", "failed", "cancelled"].includes(latest.state)) break;
        await pause(350);
      }
      if (!latest || !["completed", "failed", "cancelled"].includes(latest.state)) {
        throw new Error(t("Object policy tuning is taking too long. Retry with a smaller dataset.", "裁切調校耗時過長。請改用較小的資料集再試。"));
      }
      if (latest.state === "failed") throw new Error(latest.error?.message || t("Object policy tuning failed.", "裁切策略調校失敗。"));
      if (latest.state === "cancelled") {
        setNotice(t("Object policy tuning cancelled.", "已取消裁切策略調校。"));
        return;
      }
      if (!latest.result) throw new Error(t("The worker completed without returning tuning results.", "本機服務已完成，但未回傳調校結果。"));
      setObjectPolicy(latest.result.best_policy);
      setObjectPolicyDraft(latest.result.best_policy);
      setNotice(t("Applied the best object crop policy. Run coverage analysis to use it.", "已套用建議的物件裁切策略。重新分析即可使用。"));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Object policy tuning failed.", "裁切策略調校失敗。"));
    } finally {
      setObjectPolicySubmitting(false);
    }
  }

  function applyManualObjectPolicy() {
    const policy = {
      ...objectPolicyDraft,
      pad: Math.max(0, Math.min(0.5, Number(objectPolicyDraft.pad))),
    };
    setObjectPolicy(policy);
    setObjectPolicyDraft(policy);
    setNotice(t("Applied the manual object crop policy. Run coverage analysis to use it.", "已套用手動裁切策略。重新分析即可使用。"));
  }

  async function installCoverageRun(
    coverageRun: CoverageRun,
    requestedView: "embedding" | "attribute",
    requestedObjectMode: "scatter" | "blocks",
    demo = false,
    overrides: { method?: ProjectionMethod; k?: number } = {},
    reusedRun = false,
  ) {
    const requestedMethod = overrides.method ?? coverageRun.requested_method;
    const requestedK = overrides.k ?? coverageRun.k;
    let initialObjectView: CoverageObjectView | null = null;
    let initialClass = "";
    if (coverageRun.unit === "object") {
      initialObjectView = await api.coverageObjectView(coverageRun.run_id, {
        class_label: null,
        min_short_px: minShortPx,
        confidence_min: confidenceMin,
        confidence_max: confidenceMax,
        method: requestedMethod,
        dimension: coverageRun.dimension,
        k: requestedK,
        block_k: blockK,
      });
      if (requestedObjectMode === "blocks") {
        const preferred = initialObjectView.class_summary.find((row) => row.analyzable) ?? initialObjectView.class_summary[0];
        if (preferred) {
          initialClass = preferred.label;
          initialObjectView = await api.coverageObjectView(coverageRun.run_id, {
            class_label: initialClass,
            min_short_px: minShortPx,
            confidence_min: confidenceMin,
            confidence_max: confidenceMax,
            method: requestedMethod,
            dimension: coverageRun.dimension,
            k: requestedK,
            block_k: blockK,
          });
        }
      }
    }
    setObjectView(null);
    setCandidateView(null);
    setActiveBlockId(null);
    setCandidateReady(false);
    setCandidateJob(null);
    setSelectedCandidateIndices([]);
    setSelectedIndices([]);
    appliedObjectFilters.current = coverageRun.unit === "object"
      ? JSON.stringify([coverageRun.run_id, minShortPx, confidenceMin, confidenceMax, initialClass, blockK]) : "";
    setRun(coverageRun);
    if (coverageRun.object_policy) {
      setObjectPolicy(coverageRun.object_policy);
      setObjectPolicyDraft(coverageRun.object_policy);
    }
    setViewMode(requestedView);
    setObjectView(initialObjectView);
    if (requestedView === "embedding") setUnit(coverageRun.unit);
    if (demo) {
      setUnit("auto");
      setCoverageObjectMode("scatter");
    } else {
      setCoverageObjectMode(requestedObjectMode);
    }
    setMethod(requestedMethod);
    setDimension(coverageRun.dimension);
    setK(requestedK);
    setClassFilter(initialClass);
    if (initialClass) {
      const firstBlock = sparsestBlock(initialObjectView);
      setActiveBlockId(firstBlock);
      if (firstBlock !== null) setSelectedIndices(initialObjectView?.points.filter((point) => point.block_id === firstBlock).map((point) => point.index) ?? []);
    }
    setColorMode(coverageRun.unit === "object" ? "sparsity" : coverageRun.records.some((record) => record.label !== coverageRun.records[0]?.label)
      ? "class" : "sparsity");
    if (!reusedRun) {
      setNotice(t(`${coverageRun.records.length} ${coverageRun.unit === "object" ? "objects" : "images"} analyzed with ${coverageRun.model_id}.`,
        `已用 ${coverageRun.model_id} 分析 ${coverageRun.records.length} ${coverageRun.unit === "object" ? "個物件" : "張影像"}。`));
    }
  }

  async function startAnalysis(
    event?: FormEvent,
    demo = false,
    options: { view?: "embedding" | "attribute"; unit?: CoverageUnit; objectMode?: "scatter" | "blocks"; method?: ProjectionMethod; k?: number; preserveAttributeRun?: boolean } = {},
  ) {
    event?.preventDefault();
    setError("");
    setNotice("");
    if (objectPolicyTuning) {
      setError(t("Wait for object policy tuning to finish before starting coverage analysis.", "請等裁切策略調校結束後再分析。"));
      return;
    }
    if (candidateBusy) {
      setError(t("Wait for candidate analysis to finish before starting another coverage run.", "請等候選分析結束後再啟動新分析。"));
      return;
    }
    if (!connected) {
      setError(t("Connect to the local worker before starting coverage analysis.", "請先連線至本機服務。"));
      return;
    }
    const pendingFolder = folderDraft.trim();
    const analysisFolders = pendingFolder && !folders.includes(pendingFolder) ? [...folders, pendingFolder] : folders;
    if (!demo && !analysisFolders.length) {
      setError(t("Choose at least one image folder.", "請選擇至少一個影像資料夾。"));
      folderInput.current?.focus();
      return;
    }
    if (!modelId) {
      setError(t("Choose an installed feature model.", "請選擇已安裝的特徵模型。"));
      modelInput.current?.focus();
      return;
    }
    const requestedView = demo ? "embedding" : options.view ?? viewMode;
    const requestedUnit = options.unit ?? (requestedView === "attribute" ? "image" : unit);
    const requestedObjectMode = options.objectMode ?? coverageObjectMode;
    const requestedMethod = options.method ?? method;
    const requestedK = options.k ?? k;
    const sourceKey = JSON.stringify([analysisFolders, modelId, classNames]);
    const preserveAttributeRun = options.preserveAttributeRun && activeSourceKey.current === sourceKey;
    setSetupOpen(false);
    setBusy(true);
    ++candidateViewRequest.current;
    setCandidateViewBusy(false);
    setJob(null);
    try {
      const created = demo ? await api.createCoverageDemoJob(modelId, "sumap", 2, 10)
        : await api.createCoverageJob(analysisFolders, modelId, requestedUnit, requestedMethod, dimension, requestedK, {
          folderGrantIds: api.folderGrantIds(analysisFolders),
          classNames,
          ...(requestedUnit !== "image" ? { objectPolicy } : {}),
        });
      if (pendingFolder && !demo) {
        setFolders(analysisFolders);
        setFolderDraft("");
      }
      let status: JobStatus | null = null;
      const deadline = Date.now() + 10 * 60_000;
      while (Date.now() < deadline) {
        status = await api.coverageJob(created.job_id);
        setJob(status);
        if (["completed", "failed", "cancelled"].includes(status.state)) break;
        await pause(250);
      }
      if (!status || status.state !== "completed" || !status.run_id) {
        if (status?.error?.message) throw new Error(status.error.message);
        if (status?.state === "cancelled") {
          setSetupOpen(true);
          return;
        }
        throw new Error(t("Coverage analysis did not finish. Retry after checking the local worker.", "覆蓋分析未完成。請檢查本機服務後再試。"));
      }
      const coverageRun = await api.coverageRun(status.run_id);
      const imageRunId = coverageRun.unit === "image" ? coverageRun.run_id : coverageRun.unit_run_ids?.image;
      const nextAttributeRun = !preserveAttributeRun && imageRunId ? await api.coverageRun(imageRunId) : null;
      await installCoverageRun(coverageRun, requestedView, requestedObjectMode, demo, { method: requestedMethod, k: requestedK });
      objectRunId.current = coverageRun.unit === "object" ? coverageRun.run_id : null;
      if (!preserveAttributeRun) setAttributeRun(nextAttributeRun);
      activeSourceKey.current = sourceKey;
    } catch (reason) {
      setSetupOpen(true);
      setError(reason instanceof Error ? reason.message : t("Coverage analysis failed.", "覆蓋分析失敗。"));
    } finally {
      setBusy(false);
    }
  }

  async function startCandidateAnalysis(foldersToAnalyze = candidateFolders) {
    if (!run || !foldersToAnalyze.length || !connected) return;
    if (objectPolicyTuning) {
      setError(t("Wait for object policy tuning to finish before projecting candidates.", "請等裁切策略調校結束後再投影候選。"));
      return;
    }
    setError("");
    setNotice("");
    invalidateCandidateView(true);
    setCandidateReady(false);
    setCandidateJob(null);
    setCandidateBusy(true);
    try {
      const created = await api.createCoverageCandidateJob(
        run.run_id,
        foldersToAnalyze,
        api.folderGrantIds(foldersToAnalyze),
      );
      let status: JobStatus | null = null;
      const deadline = Date.now() + 10 * 60_000;
      while (Date.now() < deadline) {
        status = await api.coverageCandidateJob(created.job_id);
        setCandidateJob(status);
        if (["completed", "failed", "cancelled"].includes(status.state)) break;
        await pause(250);
      }
      if (!status || status.state !== "completed") {
        if (status?.error?.message) throw new Error(status.error.message);
        if (status?.state === "cancelled") return;
        throw new Error(t("Candidate analysis did not finish. Retry after checking the local worker.", "候選分析未完成。請檢查本機服務後再試。"));
      }
      setCandidateReady(true);
      setNotice(t(`Projected ${status.done} candidate ${run.unit === "object" ? "objects" : "images"} with ${run.model_id}.`,
        `已用 ${run.model_id} 投影 ${status.done} ${run.unit === "object" ? "個候選物件" : "張候選影像"}。`));
      await refreshCandidateView({}, true);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Candidate analysis failed.", "候選分析失敗。"));
    } finally {
      setCandidateBusy(false);
    }
  }

  async function changeProjection(nextMethod: ProjectionMethod, nextDimension = dimension) {
    setMethod(nextMethod);
    setDimension(nextDimension);
    if (!run || projectionBusy) return;
    if (run.unit === "object") {
      await Promise.all([
        refreshObjectView({ method: nextMethod, dimension: nextDimension }),
        refreshCandidateView({ method: nextMethod, dimension: nextDimension }),
      ]);
      return;
    }
    const requestId = ++projectionRequest.current;
    setProjectionBusy(true);
    setError("");
    try {
      const result = await api.projectCoverage(run.run_id, nextMethod, nextDimension);
      if (projectionRequest.current !== requestId) return;
      setRun((current) => current ? {
        ...current,
        method: result.method,
        requested_method: result.requested_method,
        dimension: result.dimension,
        points: result.points,
        warnings: result.warnings,
      } : current);
      await refreshCandidateView({ method: nextMethod, dimension: nextDimension });
    } catch (reason) {
      if (projectionRequest.current === requestId) {
        setError(reason instanceof Error ? reason.message : t("Could not switch the coverage projection.", "無法切換覆蓋圖投影。"));
      }
    } finally {
      if (projectionRequest.current === requestId) setProjectionBusy(false);
    }
  }

  async function changeObjectMode(nextMode: "scatter" | "blocks") {
    setCoverageObjectMode(nextMode);
    const modeMethod = nextMode === "blocks" ? "pca" : "sumap";
    const modeK = nextMode === "blocks" ? 8 : 10;
    setMethod(modeMethod);
    setK(modeK);
    setSelectedIndices([]);
    setCandidateRole("pool");
    invalidateCandidateView(true, true);
    if (run?.unit !== "object" && nextMode === "blocks" && run?.available_units?.includes("object")) {
      await activateCoverageUnit("object", "embedding", { objectMode: "blocks", method: modeMethod, k: modeK });
      return;
    }
    if (run?.unit !== "object" || !objectView) return;

    const preferred = objectView.class_summary.find((row) => row.analyzable) ?? objectView.class_summary[0];
    const modeClass = nextMode === "blocks" ? preferred?.label ?? null : null;
    setClassFilter(modeClass ?? "");
    const view = await refreshObjectView({ class_label: modeClass, method: modeMethod, k: modeK });
    const firstBlock = nextMode === "blocks" ? sparsestBlock(view ?? null) : null;
    setActiveBlockId(firstBlock);
    if (firstBlock !== null && view) setSelectedIndices(view.points.filter((point) => point.block_id === firstBlock).map((point) => point.index));
    await refreshCandidateView({ class_label: modeClass, method: modeMethod, k: modeK, role: "pool", block_id: firstBlock });
  }

  async function prepareImageEmbeddingRun(coverageRun: CoverageRun) {
    if (coverageRun.unit !== "image") return coverageRun;
    const requestedMethod = method;
    const requestedK = k;
    if (coverageRun.points.length !== coverageRun.records.length
      || coverageRun.requested_method !== requestedMethod || coverageRun.dimension !== dimension) {
      await api.projectCoverage(coverageRun.run_id, requestedMethod, dimension);
    }
    if (coverageRun.sparsity.length !== coverageRun.records.length || coverageRun.k !== requestedK) {
      await api.coverageSparsity(coverageRun.run_id, requestedK);
    }
    return api.coverageRun(coverageRun.run_id);
  }

  async function activateCoverageUnit(
    nextUnit: "image" | "object",
    nextView: "embedding" | "attribute",
    overrides: { objectMode?: "scatter" | "blocks"; method?: ProjectionMethod; k?: number } = {},
  ) {
    if (!run) return;
    const pendingFolder = folderDraft.trim();
    const analysisFolders = pendingFolder && !folders.includes(pendingFolder) ? [...folders, pendingFolder] : folders;
    const sourceChanged = activeSourceKey.current !== JSON.stringify([analysisFolders, modelId, classNames]);
    if (sourceChanged) {
      await startAnalysis(undefined, false, { view: nextView, unit: nextUnit, ...overrides });
      return;
    }
    if (run.unit === nextUnit) {
      if (nextView === "embedding" && run.unit === "image"
        && (run.points.length !== run.records.length || run.sparsity.length !== run.records.length)) {
        setBusy(true);
        setError("");
        setNotice("");
        setJob(null);
        try {
          const preparedRun = await prepareImageEmbeddingRun(run);
          setRun(preparedRun);
          setMethod(preparedRun.requested_method);
          setDimension(preparedRun.dimension);
          setK(preparedRun.k);
        } catch (reason) {
          setError(reason instanceof Error ? reason.message : t("Could not prepare the image coverage map.", "無法準備整圖覆蓋圖。"));
          return;
        } finally {
          setBusy(false);
        }
      }
      setViewMode(nextView);
      if (nextView === "embedding") setUnit(nextUnit);
      return;
    }
    const cachedRunId = folderDraft.trim() && !folders.includes(folderDraft.trim())
      ? undefined
      : nextUnit === "image" && attributeRun ? attributeRun.run_id
        : nextUnit === "object" && objectRunId.current ? objectRunId.current : run.unit_run_ids?.[nextUnit];
    if (!cachedRunId) {
      await startAnalysis(undefined, false, {
        view: nextView,
        unit: nextUnit,
        preserveAttributeRun: true,
        ...(overrides.objectMode ? { objectMode: overrides.objectMode } : {}),
        ...(overrides.method ? { method: overrides.method } : {}),
        ...(overrides.k !== undefined ? { k: overrides.k } : {}),
      });
      return;
    }
    setBusy(true);
    setError("");
    setNotice("");
    setJob(null);
    try {
      let cachedRun = await api.coverageRun(cachedRunId);
      const requestedMethod = overrides.method ?? method;
      const requestedK = overrides.k ?? k;
      if (cachedRun.unit === "image") {
        if (nextView === "embedding") {
          if (cachedRun.points.length !== cachedRun.records.length
            || cachedRun.requested_method !== requestedMethod || cachedRun.dimension !== dimension) {
            await api.projectCoverage(cachedRun.run_id, requestedMethod, dimension);
          }
          if (cachedRun.sparsity.length !== cachedRun.records.length || cachedRun.k !== requestedK) {
            await api.coverageSparsity(cachedRun.run_id, requestedK);
          }
          cachedRun = await api.coverageRun(cachedRun.run_id);
        }
      }
      await installCoverageRun(cachedRun, nextView, overrides.objectMode ?? coverageObjectMode, false, {
        ...overrides,
        method: requestedMethod,
        k: requestedK,
      }, true);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not switch the coverage analysis unit.", "無法切換覆蓋分析單位。"));
    } finally {
      setBusy(false);
    }
  }

  function changeCoverageView(nextView: "embedding" | "attribute") {
    if (!run) {
      setViewMode(nextView);
      return;
    }
    const availableUnits = run.available_units ?? [run.unit];
    const requestedUnit = nextView === "attribute"
      ? "image"
      : unit === "auto" ? (availableUnits.includes("object") ? "object" : "image") : unit;
    if (availableUnits.includes(requestedUnit)) {
      void activateCoverageUnit(requestedUnit, nextView);
      return;
    }
    setViewMode(nextView);
  }

  async function changeK(nextK: number) {
    setK(nextK);
    if (!run || !Number.isFinite(nextK) || nextK < 1 || sparsityBusy) return;
    if (run.unit === "object") {
      await Promise.all([refreshObjectView({ k: nextK }), refreshCandidateView({ k: nextK })]);
      return;
    }
    const requestId = ++sparsityRequest.current;
    setSparsityBusy(true);
    setError("");
    try {
      const result = await api.coverageSparsity(run.run_id, nextK);
      if (sparsityRequest.current !== requestId) return;
      setRun((current) => current ? {
        ...current,
        k: result.k,
        sparsity: result.scores,
        sparse_threshold: result.threshold,
        sparse_count: result.sparse_count,
        sparse_percentile: result.sparse_percentile,
      } : current);
      setK(result.k);
      await refreshCandidateView({ k: result.k });
    } catch (reason) {
      if (sparsityRequest.current === requestId) {
        setError(reason instanceof Error ? reason.message : t("Could not update the sparsity values.", "無法更新稀疏度。"));
      }
    } finally {
      if (sparsityRequest.current === requestId) setSparsityBusy(false);
    }
  }

  function toggleSelection(index: number) {
    setSelectedIndices((current) => current.includes(index)
      ? current.filter((item) => item !== index)
      : [...current, index]);
  }

  function replaceAreaSelection(mainIndices: number[], candidateIndices: number[]) {
    const visibleCandidates = new Set(candidatePoints.map((point) => point.index));
    const main = [...new Set(mainIndices.filter((index) => pointsByIndex.has(index)))];
    const candidates = [...new Set(candidateIndices.filter((index) => visibleCandidates.has(index)))];
    if (!main.length && !candidates.length) return;
    setSelectedIndices(main.sort((left, right) => left - right));
    setSelectedCandidateIndices(candidates.sort((left, right) => left - right));
  }

  function clearSelection() {
    setSelectedIndices([]);
    setSelectedCandidateIndices([]);
  }

  function toggleCandidateSelection(index: number) {
    setSelectedCandidateIndices((current) => current.includes(index)
      ? current.filter((item) => item !== index)
      : [...current, index]);
  }

  async function curateMainGallery() {
    if (!run || !mainGalleryRecords.length || addingMainToCuration) return;
    const indices = mainGalleryRecords.map(({ record }) => record.index);
    const scores = Object.fromEntries(mainGalleryRecords.map(({ record, score }) => [record.index, score]));
    setAddingMainToCuration(true);
    setError("");
    try {
      const result = await api.addCoverageMainToCuration(run.run_id, indices, scores);
      onCurationCountChange?.(result.total);
      setNotice(t(`Added ${result.added} main dataset record(s) to curation; skipped ${result.skipped} duplicate(s).`,
        `清單已加入 ${result.added} 筆主資料，略過 ${result.skipped} 筆重複。`));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not add main dataset records to curation.", "無法將主資料加入清單。"));
    } finally {
      setAddingMainToCuration(false);
    }
  }

  async function addCandidatesToCuration(records: Array<Pick<CoverageCandidateWorkRecord, "index">>, blockViewId?: string, sourceOverride?: "reference_class") {
    if (!run || !candidateView || !records.length) return;
    const indices = [...new Set(records.map((record) => record.index))];
    const source = sourceOverride ?? (blockViewId ? "objcov_backfill" : candidateRole === "pool"
      ? "gap_filler" : classFilter ? "reference_class" : "reference");
    const scores = Object.fromEntries(indices.flatMap((index) => {
      const score = candidateView.work_scores[index];
      return score === undefined ? [] : [[index, score]];
    }));
    setError("");
    try {
      let added = 0;
      let skipped = 0;
      for (let offset = 0; offset < indices.length; offset += 10000) {
        const batch = indices.slice(offset, offset + 10000);
        const batchScores = Object.fromEntries(batch.flatMap((index) => scores[index] === undefined ? [] : [[index, scores[index]]]));
        const result = await api.addCoverageCandidatesToCuration(run.run_id, batch, source, batchScores, blockViewId);
        added += result.added;
        skipped += result.skipped;
        onCurationCountChange?.(result.total);
        if (result.journal_recorded === false) setError(t("The items were added, but the curation journal could not be saved.", "已加入清單，但未能寫入策展日誌。"));
      }
      setNotice(t(`Added ${added} candidate(s) to curation; skipped ${skipped} duplicate(s).`,
        `清單已加入 ${added} 筆候選，略過 ${skipped} 筆重複。`));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not add candidates to curation.", "無法加入候選到清單。"));
    }
  }

  async function exportRankedCandidates() {
    if (!run || !candidateView?.labeling_view_id || !rankedCount) return;
    setRankedExportBusy(true);
    setError("");
    try {
      const blob = await api.exportCoverageRankedCandidates(run.run_id, candidateView.labeling_view_id, rankedCount);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = candidateView.role === "pool" ? "gap_fillers.csv" : "reference_gaps.csv";
      link.click();
      URL.revokeObjectURL(url);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not export ranked candidates.", "無法匯出排序候選。"));
    } finally {
      setRankedExportBusy(false);
    }
  }

  function selectBlock(blockId: number) {
    if (!objectView) return;
    const indices = objectView.points
      .filter((point) => point.block_id === blockId)
      .map((point) => point.index);
    if (!indices.length) return;
    setSelectedIndices(indices);
    setActiveBlockId(blockId);
    setBlockAddCount(12);
    if (candidateRole === "pool") {
      setSelectedCandidateIndices([]);
      void refreshCandidateView({ block_id: blockId });
    }
  }

  async function diagnoseCoverage() {
    if (!run) return;
    rootCauseRequest.current?.abort();
    const controller = new AbortController();
    rootCauseRequest.current = controller;
    setRootCauseBusy(true);
    setRootCauseError("");
    try {
      const result = await api.coverageRootCauses(run.run_id, {
        ...objectViewInput({ class_label: objectView?.class_label ?? null }),
        s1_consistency: s1Consistency,
      }, controller.signal);
      if (!controller.signal.aborted) setRootCauses(result);
    } catch (reason) {
      if (!controller.signal.aborted) setRootCauseError(reason instanceof Error ? reason.message
        : t("Could not analyze sparse-region causes.", "無法判讀稀疏區根因。"));
    } finally {
      if (!controller.signal.aborted) setRootCauseBusy(false);
    }
  }

  const colorValues = effectiveColorMode === "sparsity" ? plottedScores : undefined;
  const coveragePresentation = useMemo(() => coveragePlotPresentation({
    points: plottedPoints,
    scores: plottedScores,
    candidates: candidatePoints,
    colors: classColors,
    colorMode: effectiveColorMode,
    dimension,
    objectMode: run?.unit === "object",
    objectView,
  }), [plottedPoints, plottedScores, candidatePoints, classColors, effectiveColorMode, dimension, run?.unit, objectView]);

  const projectionMethodControl = (
    <div className="coverage-method-control">
      <label className="field-label field-label-spaced" htmlFor="coverage-method">{t("Projection method", "投影方法")}</label>
      <select
        id="coverage-method"
        data-testid="coverage-method"
        value={method}
        onChange={(event) => void changeProjection(event.target.value as ProjectionMethod)}
        disabled={projectionBusy || busy}
      >
        {projectionOptions.map((option) => <option value={option.value} key={option.value}>{t(option.label, option.zh)}</option>)}
      </select>
    </div>
  );
  const projectionControls = (
    <div className="coverage-projection-controls" data-testid="coverage-projection-controls">
      <div className="coverage-inline-controls">
        <div>
          <span className="field-label">{t("Projection dimension", "投影維度")}</span>
          <div className="dimension-toggle" role="group" aria-label={t("Coverage projection dimension", "投影維度")}>
            <button type="button" data-testid="coverage-dimension-2d" aria-pressed={dimension === 2} onClick={() => void changeProjection(method, 2)} disabled={projectionBusy || busy}>2D</button>
            <button type="button" data-testid="coverage-dimension-3d" aria-pressed={dimension === 3} onClick={() => void changeProjection(method, 3)} disabled={projectionBusy || busy}>3D</button>
          </div>
        </div>
        <div>
          <label className="field-label" htmlFor="coverage-k">{t("Sparsity k", "稀疏度 k")}</label>
          <input
            id="coverage-k"
            data-testid="coverage-k"
            type="number"
            min={1}
            max={run ? Math.max(1, run.records.length - 1) : undefined}
            value={k}
            onChange={(event) => void changeK(event.target.valueAsNumber)}
            disabled={sparsityBusy || projectionBusy || busy}
          />
        </div>
      </div>
      {run && labels.length > 1 && (
        <fieldset className="coverage-color-mode">
          <legend className="field-label">{t("Point color", "散點顏色")}</legend>
          <label><input type="radio" name="coverage-color-mode" value="class" checked={colorMode === "class"} onChange={() => setColorMode("class")} /> {t("Class", "類別")}</label>
          <label><input type="radio" name="coverage-color-mode" value="sparsity" checked={colorMode === "sparsity"} onChange={() => setColorMode("sparsity")} /> {t("Sparsity", "稀疏度")}</label>
        </fieldset>
      )}
    </div>
  );
  const coverageViewControls = (
    <section className="coverage-view-controls" aria-label={t("Coverage view", "檢視方式")}>
      <div className="section-heading"><h3>{t("Coverage view", "檢視方式")}</h3></div>
      <div className="coverage-view-switch" role="group" aria-label={t("Coverage view", "檢視方式")}>
        <button type="button" data-testid="coverage-view-embedding" aria-pressed={viewMode === "embedding"}
          onClick={() => changeCoverageView("embedding")} disabled={busy || candidateBusy || objectPolicyTuning}>{t("Embedding map", "嵌入覆蓋圖")}</button>
        <button type="button" data-testid="coverage-view-attributes" aria-pressed={viewMode === "attribute"}
          onClick={() => changeCoverageView("attribute")} disabled={busy || candidateBusy || objectPolicyTuning}>{t("Attribute grid", "屬性棋盤")}</button>
      </div>
      {viewMode === "attribute" && <div className="field-note">{t("The attribute grid analyzes whole images.", "屬性棋盤使用整張影像分析。")}</div>}
    </section>
  );
  const candidateControlsContent = (
    <section className="control-section coverage-candidate-controls" aria-label={t("Candidate and reference folders", "候選與參照資料夾")}
      data-testid="coverage-candidate-controls">
      <div className="section-heading"><h3>{t("Candidate or reference folders", "候選或參照資料夾")}</h3></div>
      {canChooseFolder && <button className="host-picker" type="button" onClick={() => void chooseCandidateFolder()} disabled={candidateBusy || objectPolicyTuning}>
        <span className="folder-icon" aria-hidden="true">▱</span>
        {t("Choose candidate folder", "選擇候選資料夾")}
      </button>}
      <label className="field-label" htmlFor="coverage-candidate-folder-path">{t("Candidate or reference folder", "候選或參照資料夾")}</label>
      <div className="folder-input-row">
        <input
          id="coverage-candidate-folder-path"
          ref={candidateFolderInput}
          data-testid="coverage-candidate-folder-path"
          value={candidateFolderDraft}
          onChange={(event) => setCandidateFolderDraft(event.target.value)}
          onKeyDown={(event) => event.key === "Enter" && (event.preventDefault(), addCandidateFolder())}
          placeholder={t("Paste a local folder path", "貼上本機資料夾路徑")}
          autoComplete="off"
          disabled={candidateBusy || objectPolicyTuning}
        />
        <button type="button" className="add-folder" onClick={() => addCandidateFolder()} aria-label={t("Add candidate folder", "加入候選資料夾")} disabled={candidateBusy || objectPolicyTuning}>+</button>
      </div>
      {candidateFolders.length > 0 && (
        <ul className="folder-list" aria-label={t("Candidate folders", "候選資料夾")}>
          {candidateFolders.map((folder) => (
            <li key={folder} title={api.folderTitle(folder)}>
              <span className="folder-chip-dot" />
              <span className="folder-chip-name">{api.folderName(folder)}</span>
              <button type="button" aria-label={t(`Remove candidate folder ${api.folderTitle(folder)}`, `移除候選資料夾 ${api.folderName(folder)}`)} onClick={() => {
                const nextFolders = candidateFolders.filter((item) => item !== folder);
                setCandidateFolders(nextFolders);
                invalidateCandidateView(true);
                setCandidateReady(false);
                if (coverageObjectMode === "scatter" && activeBlockId === null && nextFolders.length && run && !busy && !candidateBusy) {
                  void startCandidateAnalysis(nextFolders);
                }
              }} disabled={candidateBusy || objectPolicyTuning}>×</button>
            </li>
          ))}
        </ul>
      )}
      <div className="field-note">{run ? t("These folders use the same local model and crop policy as the main dataset.", "候選與主資料使用相同的本機模型及裁切策略。")
        : t("After analyzing the main dataset, add candidates to fill gaps or a reference to measure recall.", "先分析主資料，再加入補洞候選或以外部參照衡量覆蓋。")}
        {coverageObjectMode === "scatter" && t("Adding a folder starts projection automatically.", "加入資料夾後會自動開始投影。")}</div>
      {coverageObjectMode === "scatter" && candidateReady && <fieldset className="coverage-candidate-role" data-testid="coverage-candidate-role">
        <legend className="field-label">{t("Candidate folder role", "B 的角色")}</legend>
        <label>
          <input type="radio" name="coverage-candidate-role" value="pool" checked={candidateRole === "pool"} disabled={candidateBusy || candidateViewBusy}
            onChange={() => { setCandidateRole("pool"); invalidateCandidateView(true); void refreshCandidateView({ role: "pool" }); }} />
          <span>{t("Mining pool", "採礦池")}</span>
          <small>{t("Find candidates that fill sparse areas.", "挑選可補足稀疏區的候選資料。")}</small>
        </label>
        <label>
          <input type="radio" name="coverage-candidate-role" value="reference" checked={candidateRole === "reference"} disabled={candidateBusy || candidateViewBusy}
            onChange={() => { setCandidateRole("reference"); invalidateCandidateView(true, true); void refreshCandidateView({ role: "reference", block_id: null }); }} />
          <span>{t("External reference", "外部參照")}</span>
          <small>{t("Measure coverage and recall against another dataset.", "衡量相對另一份資料的覆蓋率與召回率。")}</small>
        </label>
      </fieldset>}
      {coverageObjectMode === "blocks" && <button
        type="button"
        data-testid="coverage-project-candidates"
        className="run-button"
        onClick={() => void startCandidateAnalysis()}
        disabled={!run || !candidateFolders.length || !connected || busy || candidateBusy || objectPolicyTuning}
      >
        {candidateBusy ? t("Projecting candidates…", "正在投影候選…") : t("Project candidate folders", "投影候選進此空間")}
      </button>}
      {candidateReady && !candidateBusy && (
        <button
          type="button"
          data-testid="coverage-refresh-candidate-view"
          className="apply-object-filters"
          onClick={() => void refreshCandidateView()}
          disabled={candidateViewBusy || confidenceMin > confidenceMax}
        >{t("Refresh comparison", "更新對照結果")}</button>
      )}
    </section>
  );
  const candidateControls = coverageObjectMode === "blocks"
    ? <details className="coverage-details coverage-block-candidates"><summary>{t("Candidate folders", "候選資料夾")}</summary>{candidateControlsContent}</details>
    : candidateControlsContent;

  return (
    <div className={`workspace coverage-workspace${setupOpen ? " coverage-setup-open" : ""}`}>
      <div className="coverage-setup-toolbar">
        <button className="workspace-secondary" type="button" ref={setupToggle}
          data-testid="coverage-toggle-setup" aria-expanded={setupOpen} aria-controls="coverage-setup"
          onClick={() => setSetupOpen((open) => !open)}>
          {setupOpen ? t("Hide coverage setup", "收合覆蓋分析設定") : t("Show coverage setup", "展開覆蓋分析設定")}
        </button>
      </div>
      <aside className="control-panel" id="coverage-setup" hidden={!setupOpen} aria-labelledby="coverage-setup-title">
        <h2 className="coverage-setup-title" id="coverage-setup-title">{t("Coverage setup", "覆蓋分析設定")}</h2>
        <p className="coverage-setup-intro">{t("Find uncommon examples and missing combinations in one image dataset.", "找出同一份影像資料裡樣本稀少的區域與缺少的組合。")}</p>

        <form onSubmit={(event) => void startAnalysis(event)}>
          <section className="control-section">
            <div className="section-heading"><h3>{t("Image folders", "資料夾")}</h3></div>
            {canChooseFolder && <button className="host-picker" type="button" onClick={() => void chooseFolder()} disabled={busy || objectPolicyTuning}>
              <span className="folder-icon" aria-hidden="true">▱</span>
              {t("Choose folder from device", "從裝置選擇資料夾")}
            </button>}
            <label className="field-label" htmlFor="coverage-folder-path">{t("Coverage image folder", "主要影像資料夾")}</label>
            <div className="folder-input-row">
              <input
                id="coverage-folder-path"
                ref={folderInput}
                data-testid="coverage-folder-path"
                aria-describedby="coverage-folder-help"
                value={folderDraft}
                onChange={(event) => setFolderDraft(event.target.value)}
                onKeyDown={(event) => event.key === "Enter" && (event.preventDefault(), addFolder())}
                placeholder={t("Paste a local folder path", "貼上本機資料夾路徑")}
                autoComplete="off"
                disabled={busy || objectPolicyTuning}
              />
              <button type="button" className="add-folder" onClick={() => addFolder()} aria-label={t("Add coverage folder", "加入主要資料夾")} disabled={busy || objectPolicyTuning}>+</button>
            </div>
            {folders.length > 0 && (
              <ul className="folder-list" aria-label={t("Coverage folders", "主要資料夾")}>
                {folders.map((folder) => (
                  <li key={folder} title={api.folderTitle(folder)}>
                    <span className="folder-chip-dot" />
                    <span className="folder-chip-name">{api.folderName(folder)}</span>
                    <button type="button" aria-label={t(`Remove coverage folder ${api.folderTitle(folder)}`, `移除主要資料夾 ${api.folderName(folder)}`)} onClick={() => setFolders((current) => current.filter((item) => item !== folder))} disabled={busy || objectPolicyTuning}>×</button>
                  </li>
                ))}
              </ul>
            )}
            <div className="field-note" id="coverage-folder-help">{t("Use a flat image folder or a folder grouped by class. Press Enter to add another folder.", "可選平鋪影像或依類別分層的資料夾。按 Enter 加入。")}</div>
          </section>

          <section className="control-section">
            <div className="section-heading"><h3>{t("Analysis settings", "分析設定")}</h3></div>
            <label className="field-label" htmlFor="coverage-model">{t("Feature model", "特徵模型")}</label>
            <select
              id="coverage-model"
              ref={modelInput}
              data-testid="coverage-model"
              value={modelId}
              onChange={(event) => setModelId(event.target.value)}
              disabled={loadingModels || busy || objectPolicyTuning}
            >
              <option value="">{t("Choose a model", "選擇模型")}</option>
              {models.filter((model) => model.available).map((model) => (
                <option value={model.model_id} key={model.model_id}>{model.name}</option>
              ))}
            </select>
            <details className="coverage-details coverage-class-source">
              <summary>{t("Class source (auto-detect classes.txt by default)", "類別來源（預設自動偵測 classes.txt）")}</summary>
              <label className="field-label" htmlFor="coverage-class-names-file">classes.txt</label>
              <input type="file" id="coverage-class-names-file" data-testid="coverage-class-names-file" accept=".txt,text/plain"
                disabled={busy || objectPolicyTuning} onChange={async (event) => {
                  const file = event.currentTarget.files?.[0];
                  event.currentTarget.value = "";
                  if (!file) return;
                  try {
                    const names = (await file.text()).split(/\r?\n/).map((name) => name.trim()).filter(Boolean);
                    if (!names.length) {
                      setError(t("Provide at least one class name.", "請提供至少一個類別名稱。"));
                      return;
                    }
                    setClassFile({ filename: file.name, names });
                    setError("");
                  } catch {
                    setError(t("Could not read the class list.", "無法讀取類別清單。"));
                  }
                }} />
              {classFile && <div className="field-note">{classFile.filename} · {classFile.names.length} {t("classes", "類")}
                <button type="button" className="workspace-secondary" onClick={() => setClassFile(null)}>{t("Clear file", "清除類別檔")}</button></div>}
              <label className="field-label" htmlFor="coverage-class-names-input">{t("Manual class names", "手動輸入類別名稱")}</label>
              <input id="coverage-class-names-input" data-testid="coverage-class-names-input" value={classNamesDraft}
                placeholder={t("Comma-separated, e.g. apple,banana", "逗號分隔，例如：蘋果,香蕉")}
                disabled={Boolean(classFile) || busy || objectPolicyTuning} onChange={(event) => setClassNamesDraft(event.target.value)} />
            </details>
            {coverageViewControls}
            {viewMode === "embedding" && <div className="field-label-spaced">
              <label className="field-label" htmlFor="coverage-object-mode">{t("Object coverage mode", "物件級覆蓋模式")}</label>
              <select id="coverage-object-mode" data-testid="coverage-object-mode" value={coverageObjectMode}
                disabled={busy || candidateBusy || projectionBusy || objectPolicyTuning}
                onChange={(event) => void changeObjectMode(event.target.value as typeof coverageObjectMode)}>
                <option value="scatter">{t("Coverage scatter", "覆蓋散點")}</option>
                <option value="blocks">{t("Gap filling by class and block", "逐類別・區塊補洞")}</option>
              </select>
            </div>}
            {showsObjectSetup && (
              <div className="object-policy-fields" aria-label={t("Coverage object crop policy", "物件裁切策略")} data-testid="coverage-object-policy">
                <div className="field-note">{t("YOLO boxes use this crop policy. Automatic tuning ranks six policies by macro kNN class purity.", "YOLO 物件框會使用這個裁切策略。自動調校依各類別等權重的 k 最近鄰純度比較六種策略。")}</div>
                <label className="field-label" htmlFor="coverage-object-pad">{t("Crop padding", "裁切外擴")}</label>
                <input
                  id="coverage-object-pad"
                  data-testid="coverage-object-pad"
                  type="number"
                  min="0"
                  max="0.5"
                  step="0.02"
                  value={objectPolicyDraft.pad}
                  onChange={(event) => setObjectPolicyDraft((current) => ({
                    ...current,
                    pad: event.target.value === "" ? 0 : Number(event.target.value),
                  }))}
                  disabled={busy || candidateBusy || objectPolicyTuning}
                />
                <label className="field-label" htmlFor="coverage-object-resolution">{t("Crop resolution", "裁切解析度")}</label>
                <select
                  id="coverage-object-resolution"
                  data-testid="coverage-object-resolution"
                  value={objectPolicyDraft.target_res}
                  onChange={(event) => setObjectPolicyDraft((current) => ({
                    ...current,
                    target_res: Number(event.target.value) as ComparisonObjectPolicy["target_res"],
                  }))}
                  disabled={busy || candidateBusy || objectPolicyTuning}
                >
                  {objectPolicyResolutions.map((resolution) => <option key={resolution} value={resolution}>{resolution}px</option>)}
                </select>
                <label className="field-label" htmlFor="coverage-object-head">{t("Embedding head", "特徵彙整方式")}</label>
                <select
                  id="coverage-object-head"
                  data-testid="coverage-object-head"
                  value={objectPolicyDraft.head}
                  onChange={(event) => setObjectPolicyDraft((current) => ({
                    ...current,
                    head: event.target.value as ComparisonObjectPolicy["head"],
                  }))}
                  disabled={busy || candidateBusy || objectPolicyTuning}
                >
                  <option value="cls">{t("CLS token", "CLS 特徵")}</option>
                  <option value="meanpool">{t("Mean pool", "平均池化")}</option>
                </select>
                <button
                  type="button"
                  className="secondary-action"
                  data-testid="coverage-object-policy-autotune"
                  onClick={() => void runObjectPolicyAutotune()}
                  disabled={busy || candidateBusy || objectPolicyTuning || !connected || !folders.length || !modelId}
                >
                  {objectPolicyTuning ? t("Tuning object policy…", "正在調校裁切策略…") : t("Find best object policy", "自動調校裁切策略")}
                </button>
                {objectPolicyTuning && (
                  <div className="progress-card" data-testid="coverage-object-policy-progress" role="status">
                    <div className="progress-row">
                      <span>{language === "zh-Hant" ? "正在比較裁切策略…" : objectPolicyJob?.message || "Preparing object policy search"}</span>
                      <strong>{Math.round(objectPolicyJob?.percent || 0)}%</strong>
                    </div>
                    <div className="progress-track">
                      <div className="progress-fill" style={{ width: Math.max(0, Math.min(100, objectPolicyJob?.percent || 0)) + "%" }} />
                    </div>
                  </div>
                )}
                <button
                  type="button"
                  className="apply-object-filters"
                  data-testid="coverage-object-policy-apply"
                  onClick={applyManualObjectPolicy}
                  disabled={busy || candidateBusy || objectPolicyTuning}
                >{t("Apply manual policy", "套用手動設定")}</button>
                <div className="field-note" data-testid="coverage-object-policy-active">
                  {t(`Active policy: pad ${objectPolicy.pad.toFixed(2)} · ${objectPolicy.target_res}px · ${objectPolicy.head}.`,
                    `現行裁切：外擴 ${objectPolicy.pad.toFixed(2)} · ${objectPolicy.target_res}px · ${objectPolicy.head}。`)}
                  {run?.unit === "object" && run.object_policy
                    && (run.object_policy.pad !== objectPolicy.pad
                      || run.object_policy.target_res !== objectPolicy.target_res
                      || run.object_policy.head !== objectPolicy.head)
                    ? t(" The current result uses its saved policy; rerun coverage to use this setting.", "目前結果仍用舊策略。重新分析即可套用。")
                    : ""}
                </div>
              </div>
            )}
            {viewMode === "embedding" && projectionMethodControl}
            <button className="run-button" type="submit" ref={runButton} disabled={!canRun} aria-describedby="coverage-run-help">
              {busy ? t("Analyzing…", "分析中…") : t("Run coverage analysis", "開始分析")}
            </button>
            <div className="field-note" id="coverage-run-help">{loadingModels
              ? t("Checking for local models…", "正在檢查本機模型…")
              : !connected ? t("Start the local worker, then retry the connection from the top bar.", "啟動本機服務後，從頂端重試連線。")
                : !modelId ? t("Install or choose a supported local feature model.", "安裝或選擇可用的本機特徵模型。")
                  : !hasFolder ? t("Add an image folder to run coverage.", "加入影像資料夾以啟動分析。")
                    : t("Analysis and image previews stay on this device.", "分析與影像預覽都留在此裝置。")}</div>
          </section>
        </form>

      </aside>

      <main className="results-area coverage-results" aria-labelledby="coverage-title">
        <div className="coverage-heading">
          <div>
            <h1 id="coverage-title">{viewMode === "attribute" ? t("Attribute completeness", "屬性完整度") : run ? t("Embedding coverage map", "嵌入覆蓋圖") : t("Dataset coverage", "資料覆蓋度")}</h1>
            <p>{viewMode === "attribute" ? t("Compare sample counts, targets and diversity across attributes.", "比較不同屬性組合的樣本量、目標量與多樣性。")
              : run ? t("Sparsity is measured in the original feature space. The projection shows where to inspect.", "稀疏度在原始特徵空間計算。投影用來定位需檢查的樣本。")
                : t("Find parts of an image dataset that need more examples.", "查看一份影像資料中哪些樣態需要更多樣本。")}</p>
          </div>
        </div>
        {error && <div className="error-banner" role="alert">{error}</div>}
        {notice && <div className="notice-banner" role="status">{notice}</div>}
        {job && <div className="job-status" data-testid="coverage-job-status" role="status">
          <span>{jobMessage(job)}</span>
          {job.total > 0 && <span>{job.done}/{job.total} · {Math.round(job.percent)}%</span>}
        </div>}
        {candidateJob && <div className="job-status" data-testid="coverage-candidate-job-status" role="status">
          <span>{jobMessage(candidateJob, true)}</span>
          {candidateJob.total > 0 && <span>{candidateJob.done}/{candidateJob.total} · {Math.round(candidateJob.percent)}%</span>}
        </div>}
        {run && <div className="coverage-result-controls">
          {viewMode === "embedding" && coverageObjectMode === "scatter"
            && (run.available_units ?? [run.unit]).includes("object") && <fieldset className="coverage-unit-controls" data-testid="coverage-unit-controls">
              <legend className="field-label">{t("Analysis unit", "分析單位")}</legend>
              <label><input type="radio" name="coverage-unit" value="object" checked={run.unit === "object"}
                onChange={() => { void activateCoverageUnit("object", "embedding"); }} disabled={busy || candidateBusy || objectPolicyTuning} />
                {t("Object level (YOLO)", "物件級（YOLO）")}</label>
              <label><input type="radio" name="coverage-unit" value="image" checked={run.unit === "image"}
                onChange={() => { void activateCoverageUnit("image", "embedding"); }} disabled={busy || candidateBusy || objectPolicyTuning} />
                {t("Whole image", "整張影像")}</label>
              <div className="field-note">{t("Object level analyzes each labeled YOLO box; whole image uses one point per image.", "物件級會分析每個 YOLO 標註框；整張影像則每張圖算一點。")}</div>
            </fieldset>}
          {viewMode === "embedding" && projectionControls}
        </div>}
        {run?.dataset_summary && <section className="coverage-dataset-summary" aria-label={t("Dataset overview", "資料集摘要")} data-testid="coverage-dataset-summary">
          <h3>{t("Dataset overview", "資料集摘要")}</h3>
          {run.dataset_summary.class_source && <p>類別來源：{run.dataset_summary.class_source}</p>}
          <div className="coverage-dataset-metrics">
            <article><strong>{run.dataset_summary.image_count.toLocaleString()}</strong><span>{t("Images", "影像")}</span></article>
            {run.dataset_summary.kind === "detection"
              ? <>
                <article><strong>{(run.dataset_summary.object_count ?? 0).toLocaleString()}</strong><span>{t("Objects", "物件")}</span></article>
                <article><strong>{run.dataset_summary.classes.filter((row) => row.count > 0).length}/{run.dataset_summary.class_count}</strong><span>{t("Classes present / total", "類別出現／全集")}</span></article>
                <article><strong>{run.dataset_summary.imbalance_ratio === null ? "—" : `${run.dataset_summary.imbalance_ratio.toFixed(0)}:1`}</strong><span>{t("Class imbalance", "最不均衡")}</span></article>
              </>
              : <article><strong>{run.dataset_summary.class_count}</strong><span>{t("Classes", "類別")}</span></article>}
          </div>
          <details className="coverage-dataset-class-counts">
            <summary>{run.dataset_summary.kind === "detection"
              ? t(`Object counts by class (${run.dataset_summary.class_count})`, `每類物件數（${run.dataset_summary.class_count} 類）`)
              : t(`Image counts by class (${run.dataset_summary.class_count})`, `每類影像數（${run.dataset_summary.class_count} 類）`)}</summary>
            <div className="coverage-dataset-class-bars">
              {run.dataset_summary.classes.map((row) => <div className="coverage-dataset-class-row" key={row.label}>
                <span>{row.label}</span>
                <meter min={0} max={Math.max(1, ...run.dataset_summary!.classes.map((item) => item.count))} value={row.count} />
                <strong>{row.count.toLocaleString()}</strong>
              </div>)}
            </div>
          </details>
          {run.unit === "image" && run.dataset_summary.missing_classes.length > 0 && <div className="coverage-warning">
            <p>{t("Classes with zero objects in the main dataset", "整類缺失")}：{run.dataset_summary.missing_classes.join("、")}</p>
            {run.available_units?.includes("object") && <button type="button" className="workspace-secondary" onClick={() => {
              setCoverageObjectMode("scatter");
              setCandidateRole("reference");
              setClassFilter("");
              setViewMode("embedding");
              void activateCoverageUnit("object", "embedding").then(() => candidateFolderInput.current?.focus());
            }}>{t("Measure these gaps with an external reference", "用候選資料夾量這些缺口（切到外部參照）")}</button>}
          </div>}
        </section>}
        {attributeRun && <div hidden={viewMode !== "attribute"}><AttributeCompleteness key={attributeRun.run_id} run={attributeRun} /></div>}
        {viewMode === "attribute" ? (
          !attributeRun && !busy && <p className="field-note">
            {t("Choose image folders and run coverage to build the attribute grid.", "選擇影像資料夾並開始分析，即可建立屬性棋盤。")}
          </p>
        ) : run ? (
          <>
            {run.warnings.map((warning, index) => <div className="coverage-warning" role="status" key={`${warning}-${index}`}>{warningMessage(warning)}</div>)}
            {objectView?.warnings.map((warning, index) => <div className="coverage-warning" role="status" key={`object-${warning}-${index}`}>{warningMessage(warning)}</div>)}
            {candidateView?.warnings.map((warning, index) => <div className="coverage-warning" role="status" key={`candidate-${warning}-${index}`}>{warningMessage(warning)}</div>)}
            {run.unit === "object" && objectView && (
              <section className="coverage-object-panel" aria-label={t("Object coverage filters and blocks", "物件篩選與區塊")}>
                <div className="coverage-object-panel-heading">
                  <div><h3>{t("Object coverage by class", "逐類別物件覆蓋")}</h3><p>{t("Class, confidence and source-pixel filters are applied together to records, labels, embeddings and boxes.", "依類別、信心值和來源像素尺寸同步篩選物件及標註。")}</p></div>
                </div>
                <div className="coverage-object-filters">
                  <div className="coverage-object-field">
                    <label className="field-label" htmlFor="coverage-object-class">{t("Object class", "物件類別")}</label>
                    <select
                      id="coverage-object-class"
                      data-testid="coverage-object-class"
                      value={classFilter}
                      onChange={(event) => {
                        setClassFilter(event.target.value);
                        invalidateCandidateView(true, true);
                      }}
                    >
                      <option value="">{t("All classes", "全部類別")}</option>
                      {[...new Set([
                        ...run.records.map((record) => record.label),
                        ...(candidateView?.candidate_points.map((point) => point.label) || []),
                        ...(candidateView?.class_gaps.map((gap) => gap.label) || []),
                      ])].sort().map((label) => (
                        <option key={label} value={label}>{label}</option>
                      ))}
                    </select>
                  </div>
                  <div className="coverage-object-field">
                    <label className="field-label" htmlFor="coverage-min-short-px">{t("Hide objects smaller than (px)", "來源最短邊至少（像素）")}</label>
                    <input
                      id="coverage-min-short-px"
                      data-testid="coverage-min-short-px"
                      type="number"
                      min={0}
                      max={4096}
                      value={minShortPx}
                      onChange={(event) => {
                        setMinShortPx(Math.max(0, Math.min(4096, event.target.valueAsNumber || 0)));
                        invalidateCandidateView(true, true);
                      }}
                    />
                  </div>
                  {objectView.has_confidence && (
                    <>
                      <div className="coverage-object-field">
                        <label className="field-label" htmlFor="coverage-confidence-min">{t("Confidence minimum", "最低信心值")}</label>
                        <input
                          id="coverage-confidence-min"
                          data-testid="coverage-confidence-min"
                          type="number"
                          min={0}
                          max={1}
                          step={0.05}
                          value={confidenceMin}
                          onChange={(event) => {
                            setConfidenceMin(Math.max(0, Math.min(1, event.target.valueAsNumber || 0)));
                            invalidateCandidateView(true, true);
                          }}
                        />
                      </div>
                      <div className="coverage-object-field">
                        <label className="field-label" htmlFor="coverage-confidence-max">{t("Confidence maximum", "最高信心值")}</label>
                        <input
                          id="coverage-confidence-max"
                          data-testid="coverage-confidence-max"
                          type="number"
                          min={0}
                          max={1}
                          step={0.05}
                          value={confidenceMax}
                          onChange={(event) => {
                            setConfidenceMax(Number.isNaN(event.target.valueAsNumber)
                              ? 1 : Math.max(0, Math.min(1, event.target.valueAsNumber)));
                            invalidateCandidateView(true, true);
                          }}
                        />
                      </div>
                    </>
                  )}
                  <div className="coverage-object-field">
                    <label className="field-label" htmlFor="coverage-block-k">{t("Object block count K", "區塊數 K")}</label>
                    <input
                      id="coverage-block-k"
                      data-testid="coverage-block-k"
                      type="number"
                      min={3}
                      max={20}
                      value={blockK}
                      onChange={(event) => {
                        setBlockK(Math.max(3, Math.min(20, event.target.valueAsNumber || 3)));
                        invalidateCandidateView(true, true);
                      }}
                    />
                  </div>
                  <button
                    type="button"
                    data-testid="coverage-apply-object-filters"
                    className="apply-object-filters"
                    onClick={() => {
                      void refreshObjectView();
                      void refreshCandidateView();
                    }}
                    disabled={projectionBusy || confidenceMin > confidenceMax}
                  >{t("Apply object filters", "套用物件篩選")}</button>
                </div>
                {confidenceMin > confidenceMax && <p className="coverage-warning" role="alert">{t("Confidence minimum must not exceed its maximum.", "最低信心值不可高於最高值。")}</p>}
                <div className="coverage-object-summary">
                  <h4>{t("Class counts and sparse samples", "類別數量與稀疏樣本")}</h4>
                  <div className="coverage-object-table-wrap">
                    <table data-testid="coverage-class-summary">
                      <thead><tr><th>{t("Class", "類別")}</th><th>{t("Objects", "物件數")}</th><th>{t("Block analysis", "分塊分析")}</th><th>{t("Top 20% sparse", "前 20% 稀疏點")}</th><th>{t("Max sparsity", "最稀疏")}</th></tr></thead>
                      <tbody>
                        {objectView.class_summary.map((summary) => (
                          <tr key={summary.label} data-testid="coverage-class-summary-row" data-label={summary.label}>
                            <td>{summary.label}</td><td>{summary.count}</td>
                          <td>{summary.analyzable ? t("Ready", "可分析") : t(`Small class (${summary.count})`, `類別樣本不足（${summary.count}）`)}</td>
                            <td>{summary.sparse_count}</td><td>{summary.max_sparsity.toFixed(3)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {missingObjectClasses.length > 0 && <div className="coverage-warning">
                    <p>{t("Classes with zero objects in the main dataset", "主資料完全沒有的類別")}：{missingObjectClasses.join("、")}</p>
                    <button type="button" className="workspace-secondary" onClick={() => {
                      setCoverageObjectMode("scatter");
                      setCandidateRole("reference");
                      setClassFilter("");
                      invalidateCandidateView(true, true);
                      void refreshObjectView({ class_label: null });
                      void refreshCandidateView({ role: "reference", class_label: null, block_id: null });
                      candidateFolderInput.current?.focus();
                    }}>{t("Measure these gaps with an external reference", "用外部參照衡量這些缺口")}</button>
                  </div>}
                  {objectView.class_label && displayedBlocks.length > 0 ? (
                    <div className="coverage-object-blocks" data-testid="coverage-object-blocks">
                      <h4>{t(`${objectView.class_label} blocks`, `逐類別・區塊補洞：${objectView.class_label}`)} · K={objectView.block_k}</h4>
                      <label className="field-label" htmlFor="coverage-block-sort">{t("Block sort", "排序")}</label>
                      <select id="coverage-block-sort" data-testid="coverage-block-sort" value={blockSort}
                        onChange={(event) => setBlockSort(event.target.value as typeof blockSort)}>
                        <option value="sparse">{t("Sparsest first", "最稀疏")}</option>
                        <option value="small">{t("Smallest first", "最薄（物件少）")}</option>
                        <option value="id">{t("Block number", "區塊號")}</option>
                      </select>
                      <div className="coverage-block-list">
                        {displayedBlocks.map((block) => (
                          <button
                            type="button"
                            key={block.block_id}
                            data-testid="coverage-object-block"
                            data-block-id={block.block_id}
                            aria-pressed={activeBlockId === block.block_id}
                            disabled={projectionBusy || classFilter !== objectView.class_label}
                            onClick={() => selectBlock(block.block_id)}
                          >
                            <strong>{t("Block", "區塊")} #{block.block_id}</strong>
                            <span>{t(`${block.count} objects`, `${block.count} 個物件`)}</span>
                            <small>{t("Mean sparsity", "平均稀疏度")} {block.mean_sparsity.toFixed(3)}</small>
                          </button>
                        ))}
                      </div>
                      {activeBlockId !== null && <button className="workspace-secondary" type="button" onClick={() => {
                        setActiveBlockId(null);
                        setSelectedIndices([]);
                        setSelectedCandidateIndices([]);
                        void refreshCandidateView({ block_id: null });
                      }}>{t("Return to class-wide mining", "回到全類別採礦")}</button>}
                    </div>
                  ) : classFilter ? (
                    <p data-testid="coverage-no-blocks">{t("This class has too few objects for block analysis.", "此類別物件太少，無法分析區塊。")}</p>
                  ) : (
                    <p>{t("Select a class to inspect its object blocks.", "選擇類別即可檢視物件區塊。")}</p>
                  )}
                </div>
              </section>
            )}
            {coverageObjectMode === "blocks" && candidateControls}
            <div className={`coverage-map-and-candidates${coverageObjectMode === "blocks" ? " coverage-map-block-mode" : ""}`}>
            <div className="coverage-map-main">
            <div className="coverage-metrics" aria-label={t("Coverage summary", "覆蓋摘要")}>
              <article><strong data-testid="coverage-image-count">{plottedPoints.length}</strong><span>{run.unit === "object" ? t("Objects", "物件數") : t("Images", "影像數")}</span></article>
              <article><strong data-testid="coverage-sparse-count">{candidateView?.main_sparse_count ?? (objectView?.sparse_count ?? run.sparse_count)}</strong>
                <span>{t(`Top ${100 - (candidateView?.main_sparse_percentile ?? objectView?.sparse_percentile ?? run.sparse_percentile)}% sparsity candidates`,
                  `稀疏點（前 ${100 - (candidateView?.main_sparse_percentile ?? objectView?.sparse_percentile ?? run.sparse_percentile)}%）`)}</span></article>
              <article><strong title={run.model_id}>{run.model_id}</strong><span>{t("Feature model", "特徵模型")}</span></article>
              <article><strong data-testid="coverage-k-summary">{run.unit === "object" ? objectView?.k || 1 : run.k}</strong><span>{t("Nearest neighbors (k)", "最近鄰（k）")}</span></article>
            </div>
            <p className="coverage-caveat">{t("Sparse means relatively few nearby examples in this dataset. It is a review clue, not a measured real-world coverage guarantee.", "稀疏表示附近樣本較少，只反映現有資料。整類缺失請用外部參照衡量。")}</p>
            <div className="coverage-plot-toolbar">
              <p>{dimension === 2
                ? t("Drag across the 2D map to select images. Empty plot events keep the current selection; use Clear selection to clear it.", "在 2D 圖上框選或套索以檢視一群點。用「取消框選」清除。")
                : t("The 3D plot does not support pointer selection. Use the keyboard point list to select individual records, or switch to 2D to box-select or lasso a group. Use Clear selection to clear the current selection.", "3D 圖不支援滑鼠選取。可用鍵盤點位清單選取單筆資料，或切回 2D 框選／套索選取一群點；按「取消框選」可清除既有選取。")}</p>
              <button type="button" data-testid="coverage-clear-selection" className="clear-selection" onClick={clearSelection} disabled={!plotSelectionCount}>
                {t(`Clear selection (${plotSelectionCount})`, `取消框選（${plotSelectionCount}）`)}
              </button>
            </div>
            <figure className="coverage-plot" data-testid="coverage-plot" aria-labelledby="coverage-plot-title">
              <figcaption className="coverage-chart-caption">
                <h3 id="coverage-plot-title" lang="zh-Hant">{coveragePresentation.title}</h3>
                <div className="coverage-legend" role="group" aria-label={t("Coverage map legend", "覆蓋圖圖例")}>
                  {candidatePoints.length > 0 && <span lang="zh-Hant"><i className="coverage-legend-swatch" aria-hidden="true" />資料集</span>}
                  {effectiveColorMode === "class" ? labels.map((label) => (
                    <span key={label} data-testid="coverage-class-legend-item" data-label={label}>
                      <i className="coverage-legend-swatch" aria-hidden="true" style={{ background: classColors.get(label) || unknownCoverageClassColor }} />{label || "(unlabeled)"}
                    </span>
                  )) : <span lang="zh-Hant"><i className="coverage-legend-gradient" aria-hidden="true" />稀疏度由低到高</span>}
                  {candidatePoints.length > 0 && <span lang="zh-Hant"><i className="coverage-legend-candidate" aria-hidden="true" />
                    {coverageCandidateLabel(candidateRole)}
                  </span>}
                  {coveragePresentation.blockLabels.length > 0 && <span lang="zh-Hant">圖中數字＝主資料區塊號</span>}
                </div>
              </figcaption>
              {dimension === 2 ? (
                <ScatterPlot2D
                  points={plottedPoints}
                  selectedIndices={selectedIndices}
                  onToggleSelection={toggleSelection}
                  onAddSelection={replaceAreaSelection}
                  candidatePoints={candidatePoints}
                  selectedCandidateIndices={selectedCandidateIndices}
                  onToggleCandidateSelection={toggleCandidateSelection}
                  viewKey={`${run.run_id}:${run.unit}:${objectView?.method || run.method}:2:${effectiveColorMode}:${classFilter}`}
                  testIdPrefix="coverage"
                  colorValues={colorValues}
                  coveragePresentation={coveragePresentation}
                />
              ) : (
                <ScatterPlot3D
                  points={plottedPoints}
                  selectedIndices={selectedIndices}
                  onToggleSelection={toggleSelection}
                  candidatePoints={candidatePoints}
                  selectedCandidateIndices={selectedCandidateIndices}
                  onToggleCandidateSelection={toggleCandidateSelection}
                  viewKey={`${run.run_id}:${run.unit}:${objectView?.method || run.method}:3:${effectiveColorMode}:${classFilter}`}
                  colorValues={colorValues}
                  axisTitles={visualizeSceneTitles}
                  coveragePresentation={coveragePresentation}
                  testIdPrefix="coverage"
                />
              )}
            </figure>
            </div>
            {coverageObjectMode === "scatter" && candidateControls}
            </div>
            <div className="coverage-review-grid">
            <section className="coverage-selection" aria-labelledby="coverage-main-gallery-title">
              <div className="coverage-selection-heading coverage-main-gallery-heading">
                <div>
                  <h3 id="coverage-main-gallery-title">{hasSelectedRecords
                    ? (run.unit === "object" ? t("Selected objects", "已選物件") : t("Selected images", "已選影像"))
                    : t("Main dataset: sparsest examples", "主資料 · 最稀疏盲區（由稀到密）")}</h3>
                  <span data-testid="coverage-selected-count">{t(`${selectedRecords.length} selected`, `已選 ${selectedRecords.length} 筆`)}</span>
                </div>
                <div className="coverage-main-gallery-actions">
                  <label className="coverage-block-add-count">{t("Thumbnail limit", "縮圖張數")}
                    <input type="number" min={3} max={60} value={galleryLimit}
                      onChange={(event) => setGalleryLimit(Math.max(3, Math.min(60, event.target.valueAsNumber || 3)))} />
                  </label>
                  {run.unit === "object" && <label className="coverage-context-toggle">
                    <input type="checkbox" data-testid="coverage-full-context" checked={fullContext} onChange={(event) => setFullContext(event.target.checked)} />
                    {t("Original image with boxes", "原圖（含框）")}
                  </label>}
                  {coverageObjectMode !== "blocks" && mainGalleryRecords.length > 0 && <button type="button" className="workspace-secondary"
                    data-testid="coverage-add-main-to-curation" onClick={() => void curateMainGallery()}
                    disabled={addingMainToCuration || projectionBusy || sparsityBusy || candidateBusy || candidateViewBusy}>
                    {addingMainToCuration ? t("Adding…", "正在加入…")
                      : t(`Add ${mainGalleryRecords.length} to curation`, `加入 ${mainGalleryRecords.length} 筆至清單`)}
                  </button>}
                </div>
              </div>
              {mainGalleryRecords.length > 0 ? (
                <div className="coverage-gallery">
                  {mainGalleryRecords.map(({ record, score }) => (
                    <article className="coverage-image-card" key={record.index} data-index={record.index}
                      data-testid={hasSelectedRecords ? "coverage-selected-image" : "coverage-sparse-image"}>
                      <img src={api.coverageThumbnailUrl(run.run_id, record.index, fullContext)} alt={record.filename} loading="lazy" />
                      <strong>{record.filename}</strong>
                      <CoverageClassBadge colors={classColors} label={record.label} />
                      {hasSelectedRecords && <small>{record.split}</small>}
                      {hasSelectedRecords && record.obj_index != null && <small>{t(`Object ${record.obj_index + 1} · short side ${record.short_px ?? "?"} px`,
                        `物件 ${record.obj_index + 1} · 短邊 ${record.short_px ?? "?"} px`)}</small>}
                      <small>{t("Sparsity", "稀疏度")} {score.toFixed(3)}</small>
                    </article>
                  ))}
                </div>
              ) : <p className="coverage-empty-selection">{t("There are no images to display.", "目前沒有可顯示的影像。")}</p>}
            </section>
            {coverageObjectMode !== "blocks" && <details className="coverage-details coverage-root-causes" data-testid="coverage-root-causes" onToggle={(event) => setRootCauseOpen(event.currentTarget.open)}>
              <summary>{t("Root causes: Would collecting more data help? (H1–H5)", "根因：這些稀疏區補資料有沒有用？（H1–H5 誠實閘）")}</summary>
              <label className="field-label" htmlFor="coverage-s1-consistency">{t("S1 human consistency (quiz or gauge study)", "S1 此概念的人類一致性（來自組考卷／gauge study）")}</label>
              <input id="coverage-s1-consistency" data-testid="coverage-s1-consistency" type="range" min={0} max={1} step={0.01} value={s1Consistency}
                onChange={(event) => {
                  if (!Number.isFinite(event.target.valueAsNumber)) return;
                  setS1Consistency(Math.min(1, Math.max(0, event.target.valueAsNumber)));
                  setS1Edited(true);
                }} /> <output htmlFor="coverage-s1-consistency">{s1Consistency.toFixed(2)}</output>
              <button type="button" className="workspace-secondary" data-testid="coverage-root-run" disabled={rootCauseBusy || projectionBusy || sparsityBusy}
                onClick={() => void diagnoseCoverage()}>{rootCauseBusy ? t("Analyzing…", "判讀中…") : t("Analyze root causes", "判讀稀疏區根因")}</button>
              {rootCauseError && <p role="alert">{rootCauseError}</p>}
              {rootCauses && <div data-testid="coverage-root-result" role="status">
                {!rootCauses.sparse_count ? <p>{t("There are no sparse points.", "目前沒有稀疏點。")}</p>
                  : rootCauses.sample_count < 30 ? <p>{t(`Only ${rootCauses.sample_count} samples. Collect at least 30 before relying on H1–H5 results.`,
                    `目前只有 ${rootCauses.sample_count} 個樣本，根因判讀不穩定。請先擴量到至少 30 個再看結論。`)}</p>
                    : <>
                      <p>{t(`Sparse points ${rootCauses.sparse_count}. More data likely helps ${rootCauses.add_data_count} (H1/H5). Physical limit ${rootCauses.physical_limit_count} (H0).`,
                        `稀疏點 ${rootCauses.sparse_count} 個。補資料有幫助 ${rootCauses.add_data_count} 個（H1／H5）。物理天花板 ${rootCauses.physical_limit_count} 個（H0）。`)}</p>
                      <ul>{rootCauses.causes.map(({ cause, count }) => <li key={cause}>{cause} · {t(`${count} points`, `${count} 點`)}</li>)}</ul>
                      {!s1Edited && <p>{t("S1 uses the unmeasured default of 0.9. S3 estimates uncertainty from neighbor-label entropy.",
                        "S1 使用預設 0.9，尚未代入實測人類一致性。S3 以鄰域標籤熵估計不確定度。")}</p>}
                    </>}
              </div>}
            </details>}
            {candidateReady && (
              <section className="coverage-candidate-panel" aria-label={t("Candidate and reference comparison", "候選與參照比較")} data-testid="coverage-candidate-panel">
                <div className="coverage-object-panel-heading">
                  <div>
                    <h3>{candidateRole === "pool" ? t("Candidate mining pool", "候選採礦池") : t("External reference coverage", "外部參照覆蓋")}</h3>
                    <p>{candidateRole === "pool"
                      ? t("Black diamonds are candidates ranked by distance from the main dataset. Select candidates to add to curation.", "黑菱形代表候選，可選取後加入清單。")
                      : t("Black diamonds are external reference records projected with the main set. Uncovered records indicate gaps in the main set.", "黑菱形代表與主資料共同投影的外部參照。未覆蓋的參照點表示主資料的缺口。")}</p>
                  </div>
                  {candidateView && (
                    <div className="coverage-candidate-counts" data-testid="coverage-candidate-counts">
                      <span>{t(`${candidateView.main_count} main`, `主資料 ${candidateView.main_count} 筆`)}</span>
                      <span>{t(`${candidateView.candidate_count} candidates`, `候選 ${candidateView.candidate_count} 筆`)}</span>
                    </div>
                  )}
                </div>
                {candidateViewBusy && <p className="field-note" role="status">{t("Updating the joint projection and candidate ranking…", "正在更新共同投影與候選排序…")}</p>}
                {candidateView && candidateRole === "reference" && (
                  <div className="coverage-reference-metrics" data-testid="coverage-reference-metrics">
                    <article><strong data-testid="coverage-reference-recall">{candidateView.recall == null ? t("Unavailable", "無法計算") : `${(candidateView.recall * 100).toFixed(1)}%`}</strong><span>{t("Reference recall", "覆蓋參照 B")}</span></article>
                    <article><strong data-testid="coverage-reference-uncovered">{candidateView.uncovered_count}</strong><span>{t("Uncovered reference records", "未覆蓋點")}</span></article>
                    <article><strong>{candidateView.radius == null ? "—" : candidateView.radius.toFixed(3)}</strong><span>{t("Main-neighborhood radius", "主資料鄰域半徑")}</span></article>
                  </div>
                )}
                {candidateView && candidateRole === "reference" && candidateView.recall != null && candidateView.recall < 0.5 &&
                  <p className="alert alert-warning" role="status">{t("Reference coverage is below 50%; this dataset may not represent the reference well enough for reliable comparisons.", "參照覆蓋率低於 50%，資料代表性可能不足，跨版本比較可能不可靠。")}</p>}
                {candidateView && candidateRole === "reference" && candidateView.class_gaps.length > 0 && (
                  <div className="coverage-class-gaps">
                    <h4>{t("Class alignment and reference gaps", "類別對齊與參照缺口")}</h4>
                    <div className="coverage-object-table-wrap">
                      <table data-testid="coverage-class-gaps">
                        <thead><tr><th>{t("Class", "類別")}</th><th>{t("Main", "主資料")}</th><th>{t("Reference", "參照")}</th><th>{t("Uncovered", "未覆蓋")}</th><th>{t("Status", "狀態")}</th><th>{t("Action", "操作")}</th></tr></thead>
                        <tbody>
                          {candidateView.class_gaps.map((gap) => (
                            <tr key={gap.label} data-testid="coverage-class-gap-row" data-label={gap.label}>
                              <td>{gap.main_count ? <button type="button" onClick={() => {
                                setClassFilter(gap.label);
                                invalidateCandidateView(true, true);
                                void refreshObjectView({ class_label: gap.label });
                                void refreshCandidateView({ class_label: gap.label, block_id: null });
                              }}>{gap.label}</button> : gap.label}</td>
                              <td>{gap.main_count}</td><td>{gap.candidate_count}</td><td>{gap.uncovered_count}</td>
                              <td>{t(gap.state, { missing: "整類缺失", sparse: "部分未覆蓋", covered: "已覆蓋" }[gap.state])}</td>
                              <td><button type="button" disabled={!gap.uncovered_count || candidateViewBusy} onClick={() => {
                                const matching = new Set(candidateView.candidate_points.filter((point) => point.label === gap.label).map((point) => point.index));
                                const items = candidateView.work_indices.filter((index) => matching.has(index)).map((index) => ({ index }));
                                void addCandidatesToCuration(items, undefined, "reference_class");
                              }}>{t(`Add ${gap.uncovered_count} uncovered`, `加入 ${gap.uncovered_count} 筆未覆蓋`)}</button></td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
                {candidateView && (
                  <div className="coverage-candidate-actions">
                    {candidateView.block_id != null && candidateView.work_indices.length > 0 && <label className="coverage-block-add-count">
                      {t("Add top N matches", "加入前 N 名")}
                      <input data-testid="coverage-block-add-count" type="number" min={1} max={candidateView.work_indices.length} value={blockAddCount}
                        onChange={(event) => setBlockAddCount(Math.max(1, Math.min(candidateView.work_indices.length, event.target.valueAsNumber || 1)))} />
                    </label>}
                    {candidateView.block_id == null && worklistLimit > 0 && <label className="coverage-block-add-count">
                      {t("Top N", "前 N 名")}
                      <input data-testid="coverage-top-n" type="number" min={1} max={worklistLimit} value={rankedCount}
                        onChange={(event) => setWorklistCount(Math.max(1, Math.min(worklistLimit, Math.trunc(event.target.valueAsNumber) || 1)))} />
                    </label>}
                    <button
                      type="button"
                      data-testid="coverage-add-selected-candidates"
                      onClick={() => void addCandidatesToCuration(selectedCandidatePoints)}
                      disabled={!selectedCandidatePoints.length || candidateViewBusy}
                    >{t(`Add selected candidates (${selectedCandidatePoints.length}) to curation`, `加入已選的 ${selectedCandidatePoints.length} 筆候選至清單`)}</button>
                    <button
                      type="button"
                      data-testid="coverage-add-top-candidates"
                      onClick={() => void addCandidatesToCuration(candidateView.work_indices.slice(0, rankedCount).map((index) => ({ index })),
                        candidateView.block_view_id ?? undefined)}
                      disabled={!rankedCount || candidateViewBusy}
                    >{t(`Add top ${rankedCount} to curation`, `加入前 ${rankedCount} 名至清單`)}</button>
                    <button
                      type="button"
                      data-testid="coverage-clear-candidate-selection"
                      onClick={() => setSelectedCandidateIndices([])}
                      disabled={!selectedCandidateIndices.length}
                    >{t(`Clear candidate selection (${selectedCandidateIndices.length})`, `取消候選選取（${selectedCandidateIndices.length}）`)}</button>
                    {coverageObjectMode !== "blocks" && candidateView.labeling_view_id && <button type="button"
                      data-testid="coverage-export-candidate-csv" disabled={rankedExportBusy || !rankedCount || candidateViewBusy}
                      onClick={() => void exportRankedCandidates()}>{rankedExportBusy ? t("Preparing CSV…", "正在準備 CSV…") : t("Export CSV", "匯出 CSV")}</button>}
                  </div>
                )}
                {coverageObjectMode !== "blocks" && candidateView?.labeling_view_id && <CoverageLabelingHandoff
                  runId={run.run_id} viewId={candidateView.labeling_view_id} count={rankedCount} disabled={candidateViewBusy} />}
                {candidateView && (
                  <div className="coverage-candidate-worklists">
                    <section aria-label={t("Candidate worklist", "候選清單")}>
                      <h4>{candidateView.block_id != null ? t(`Backfill ${candidateView.class_label} · Block #${candidateView.block_id}`,
                        `補「${candidateView.class_label} · 區塊 #${candidateView.block_id}」的候選`)
                        : candidateRole === "pool" ? t("Highest-ranked gap fillers", "優先補洞候選") : t("Uncovered reference worklist", "未覆蓋的參照點")}</h4>
                      {rankedPreview.length ? (
                        <div className="coverage-gallery">
                          {rankedPreview.map((record) => (
                            <article className="coverage-image-card" key={record.index} data-testid="coverage-candidate-work-item" data-index={record.index}>
                              <img src={api.coverageCandidateThumbnailUrl(run.run_id, record.index, fullContext)} alt={record.filename} loading="lazy" />
                              <strong>{record.filename}</strong>
                              <CoverageClassBadge colors={classColors} label={record.label} />
                              <small>{record.split} · {candidateView.block_id != null ? t("Distance to block center", "到區塊中心的距離")
                                : candidateRole === "pool" ? t("Gap score", "補洞分數") : t("Distance to main", "到主資料的距離")} {record.score.toFixed(3)}</small>
                              {record.provisional_label && <small>{t(`Nearest main class: ${record.provisional_label}`, `最近主資料類別：${record.provisional_label}`)}</small>}
                            </article>
                          ))}
                        </div>
                      ) : <p className="coverage-empty-selection">{t("No candidate records need review under these filters.", "目前的篩選條件沒有符合的候選。")}</p>}
                      {rankedCount > rankedPreview.length && <p className="field-note">{t(`Showing the first ${rankedPreview.length} of ${rankedCount} ranked candidates.`,
                        `顯示前 ${rankedPreview.length} 筆，共選定 ${rankedCount} 筆候選。`)}</p>}
                      {rankedCount > rankedPreview.length && <button type="button" className="secondary-action" onClick={() => setCandidatePreviewLimit((current) => current + 60)}>
                        {t("Show more candidates", "顯示更多候選")}
                      </button>}
                    </section>
                    <section aria-label={t("Selected candidate records", "已選候選")}>
                      <h4>{t("Selected candidate records", "已選候選")} <span data-testid="coverage-selected-candidate-count">{t(`${selectedCandidatePoints.length} selected`, `已選 ${selectedCandidatePoints.length} 筆`)}</span></h4>
                      {selectedCandidatePoints.length ? (
                        <div className="coverage-gallery">
                          {selectedCandidatePoints.map((record) => (
                            <article className="coverage-image-card" key={record.index} data-testid="coverage-selected-candidate" data-index={record.index}>
                              <img src={api.coverageCandidateThumbnailUrl(run.run_id, record.index, fullContext)} alt={record.filename} loading="lazy" />
                              <strong>{record.filename}</strong>
                              <CoverageClassBadge colors={classColors} label={record.label} />
                              <small>{record.split}{record.obj_index == null ? "" : t(` · Object ${record.obj_index + 1}`, ` · 物件 ${record.obj_index + 1}`)}</small>
                              {record.provisional_label && <small>{t(`Nearest main class: ${record.provisional_label}`, `最近主資料類別：${record.provisional_label}`)}</small>}
                            </article>
                          ))}
                        </div>
                      ) : <p className="coverage-empty-selection">{t("Select a candidate point on the joint map or from the accessible point list.", "在對照圖或鍵盤可操作的點位清單選取候選。")}</p>}
                    </section>
                  </div>
                )}
              </section>
            )}
            </div>
          </>
        ) : busy || job?.state === "cancelled" || job?.state === "failed" ? (
          <section className="coverage-pending">
            <h2>{busy ? t("Preparing your coverage map", "正在準備覆蓋圖") : job?.state === "cancelled" ? t("Analysis was cancelled", "分析已取消") : t("Analysis could not finish", "分析未完成")}</h2>
            <p>{busy ? t("Results will appear here when the worker finishes.", "本機服務完成後會在此顯示結果。") : t("Your folder and settings are still available in Coverage setup.", "資料夾與設定仍保留在側欄。")}</p>
          </section>
        ) : (
          <section className="coverage-start" aria-labelledby="coverage-start-title">
            <div>
              <h2 id="coverage-start-title">{t("See where your dataset is thin", "查看資料稀少的區域")}</h2>
              <p>{t("Start with one dataset. Use the map to inspect uncommon images or objects, then bring in candidate photos to fill the gaps.", "先分析一份資料，查看稀疏的影像或物件，再加入候選資料補洞。")}</p>
              <button className="workspace-primary" type="button" disabled={objectPolicyTuning} onClick={() => {
                if (!setupOpen) {
                  setSetupOpen(true);
                  setupToggle.current?.focus();
                } else if (!hasFolder) void chooseFolder();
                else if (canRun) runButton.current?.focus();
                else modelInput.current?.focus();
              }}>{hasFolder ? t("Review setup", "檢查設定") : t("Add image folder", "加入影像資料夾")}</button>
              <button className="workspace-secondary" type="button" data-testid="coverage-run-demo"
                disabled={!modelId || !connected || busy || objectPolicyTuning} onClick={() => void startAnalysis(undefined, true)}>
                {t("Run sample dataset (Imagenette)", "用範例資料試跑（Imagenette）")}
              </button>
            </div>
            <dl>
              <div><dt>{t("Embedding map", "嵌入覆蓋圖")}</dt><dd>{t("Choose points to inspect images or YOLO object crops with few close neighbors.", "選取散點，查看附近樣本較少的影像或 YOLO 物件。")}</dd></div>
              <div><dt>{t("Attribute grid", "屬性棋盤")}</dt><dd>{t("For whole images, find missing combinations of class, split, brightness or other properties.", "在整圖模式下，查看類別、切分、亮度等屬性組合的缺格。")}</dd></div>
            </dl>
          </section>
        )}
      </main>
    </div>
  );
}

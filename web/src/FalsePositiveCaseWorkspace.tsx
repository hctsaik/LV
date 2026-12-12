import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import "./falsePositiveCaseIntake.css";
import "./falsePositiveInvestigation.css";
import DetectorAttributionBatch from "./DetectorAttributionBatch";
import {
  api,
  type FalsePositiveCase,
  type FalsePositiveSearch,
  type FalsePositiveSearchRow,
  type FalsePositiveRegion,
  type FalsePositiveSource,
} from "./api";
import FalsePositiveCaseReport from "./FalsePositiveCaseReport";
import FalsePositiveCaseEffort from "./FalsePositiveCaseEffort";
import FalsePositiveWorkLog from "./FalsePositiveWorkLog";
import InvestigationWorkspaceBackup, { InvestigationWorkspaceBanner } from "./InvestigationWorkspaceBackup";
import { investigationBackupApi } from "./investigationBackupApi";
import { investigationWorkspaceId } from "./api";
import FalsePositiveReviewBatches from "./FalsePositiveReviewBatches";
import FalsePositiveExternalModels from "./FalsePositiveExternalModels";
import FalsePositiveExperiment from "./FalsePositiveExperiment";
import FalsePositiveReportedContext from "./FalsePositiveReportedContext";
import { CaseRegionRevisionEditor, WithdrawnCaseRegions, type CaseRegionChange } from "./CaseRegionRevision";
import FalsePositiveEvaluationTraining from "./FalsePositiveEvaluationTraining";
import { LocalFolderInput } from "./AnomalyFolderFields";
import { comparisonRunning, useFalsePositiveComparisonJob } from "./useFalsePositiveComparisonJob";
import ReferenceDatasetLibrary from "./ReferenceDatasetLibrary";
import { ReferenceDatasetIntake } from "./ReferenceDatasetIntake";
import { referenceDatasetApi, type ReferenceDatasetSummary } from "./referenceDatasetApi";
import { CaseImageFields, caseImageInput, emptyImagePath } from "./CaseImageFields";
import type { DetectorCaseSection } from "./DetectorDiagnosticsWorkspace";

const verdicts: Array<{ value: FalsePositiveRegion["review"]["verdict"]; label: string }> = [
  { value: "pending", label: "待覆核" },
  { value: "normal", label: "確認此區域正常" },
  { value: "defect", label: "確認此區域有瑕疵" },
  { value: "disputed", label: "規格有爭議" },
  { value: "insufficient", label: "資訊不足" },
];

const verdictLabels = new Map(verdicts.map((item) => [item.value, item.label]));

type ReviewDraft = {
  verdict: FalsePositiveRegion["review"]["verdict"];
  reviewer: string;
  reason: string;
};

type RegionDraft = {
  label: string;
  score: string;
  predictionId: string;
  coordinates: [string, string, string, string];
  drawn: [number, number, number, number] | null;
};

const emptyRegionDraft: RegionDraft = { label: "", score: "", predictionId: "", coordinates: ["0", "0", "1", "1"], drawn: null };

type RoiDrag = {
  draftKey: string;
  startX: number;
  startY: number;
  currentX: number;
  currentY: number;
};

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : "案件操作失敗。";
}

async function fileToBase64(file: File): Promise<string> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + chunkSize));
  }
  return window.btoa(binary);
}

function sourceKindLabel(kind: FalsePositiveSource["kind"]) {
  return kind === "screenshot" ? "截圖" : "原圖";
}

function searchCategoryLabel(category: "normal" | "defect" | "history") {
  return category === "normal" ? "正常對照"
    : category === "defect" ? "真瑕疵對照" : "歷史案件";
}

function searchStatusLabel(row: FalsePositiveSearchRow) {
  if (row.label_status === "reviewed_normal") return "歷史案件：已確認此區域正常";
  if (row.label_status === "reviewed_defect") return "歷史案件：已確認此區域有瑕疵";
  if (row.label_status === "supplied_dataset_label") return "資料集提供類別範圍（尚未人工覆核）";
  return "資料夾提供類別範圍（尚未人工覆核）";
}

function shortHash(value: string) {
  return value.slice(0, 12) + "…" + value.slice(-6);
}

function updateReviewDraft(
  drafts: Record<string, ReviewDraft>,
  item: FalsePositiveRegion,
): ReviewDraft {
  return drafts[item.id] || {
    verdict: item.review.verdict,
    reviewer: item.review.reviewer,
    reason: item.review.reason,
  };
}

export type FalsePositiveCaseLink = {
  caseId: string;
  sourceId?: string;
  regionId?: string;
  diagnostic?: boolean;
  caseSection?: DetectorCaseSection;
  attributionEvidenceId?: string;
};

export default function FalsePositiveCaseWorkspace({ initialLink, onSelectionChange, onOpenDetectorDiagnostics }: {
  initialLink: FalsePositiveCaseLink | null;
  onSelectionChange: (selection: FalsePositiveCaseLink | null) => void;
  onOpenDetectorDiagnostics: (target: FalsePositiveCaseLink) => void;
}) {
  const workspaceId = investigationWorkspaceId();
  const [workspaceStatus, setWorkspaceStatus] = useState<"checking" | "ready" | "invalid">("checking");
  useEffect(() => {
    if (!workspaceId) return;
    const controller = new AbortController();
    void investigationBackupApi.workspace(controller.signal).then((workspace) => {
      if (!controller.signal.aborted) setWorkspaceStatus(workspace.workspace_id === workspaceId ? "ready" : "invalid");
    }).catch(() => { if (!controller.signal.aborted) setWorkspaceStatus("invalid"); });
    return () => controller.abort();
  }, [workspaceId]);
  function switchWorkspace(nextWorkspace: string | null, caseId?: string | null) {
    const url = new URL(window.location.href);
    if (nextWorkspace) url.searchParams.set("inv_workspace", nextWorkspace);
    else url.searchParams.delete("inv_workspace");
    url.searchParams.set("inv_view", "cases");
    for (const key of ["inv_case", "inv_source", "inv_item", "diagnostic_case", "diagnostic_item"]) url.searchParams.delete(key);
    if (caseId) url.searchParams.set("inv_case", caseId);
    window.location.assign(url.href);
  }
  const [openBatchCase, setOpenBatchCase] = useState("");
  const [workLogOpen, setWorkLogOpen] = useState(false);
  const [modelLibraryOpen, setModelLibraryOpen] = useState(false);
  const [cases, setCases] = useState<FalsePositiveCase[]>([]);
  const [caseQuery, setCaseQuery] = useState("");
  const [replyFilter, setReplyFilter] = useState<"" | "draft" | "replied">("");
  const [selectedCase, setSelectedCase] = useState<FalsePositiveCase | null>(null);
  const [selectedSourceId, setSelectedSourceId] = useState("");
  const [selectedRegionId, setSelectedRegionId] = useState("");
  const [reviewDrafts, setReviewDrafts] = useState<Record<string, ReviewDraft>>({});
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [createSourceKind, setCreateSourceKind] = useState<"original" | "screenshot">("screenshot");
  const [newSourceKind, setNewSourceKind] = useState<"original" | "screenshot">("original");
  const [createLocal, setCreateLocal] = useState(emptyImagePath);
  const [addLocal, setAddLocal] = useState(emptyImagePath);
  const [visibleRunId, setVisibleRunId] = useState("");
  const [draftConflictIds, setDraftConflictIds] = useState<string[]>([]);
  const [newTitle, setNewTitle] = useState("");
  const [newDescription, setNewDescription] = useState("");
  const [newModel, setNewModel] = useState("");
  const [newThreshold, setNewThreshold] = useState("");
  const [newRawOutput, setNewRawOutput] = useState("");
  const [regionDrafts, setRegionDrafts] = useState<Record<string, RegionDraft>>({});
  const [roiDrawing, setRoiDrawing] = useState(false);
  const [roiDrag, setRoiDrag] = useState<RoiDrag | null>(null);
  const [normalFolder, setNormalFolder] = useState("");
  const [defectFolder, setDefectFolder] = useState("");
  const [choosingFolder, setChoosingFolder] = useState(false);
  const [referenceDatasets, setReferenceDatasets] = useState<ReferenceDatasetSummary[]>([]);
  const [normalDatasetId, setNormalDatasetId] = useState("");
  const [defectDatasetId, setDefectDatasetId] = useState("");
  const [searchSettingsOpen, setSearchSettingsOpen] = useState(true);
  const [candidateScope, setCandidateScope] = useState<"whole_image" | "same_roi">("whole_image");
  const [searchLimit, setSearchLimit] = useState(300);
  const [searchTopK, setSearchTopK] = useState(6);
  const [includeHistory, setIncludeHistory] = useState(true);
  const [activeSearchId, setActiveSearchId] = useState("");
  const [unavailableSources, setUnavailableSources] = useState<string[]>([]);
  const [imageVersion, setImageVersion] = useState(0);
  const createFileRef = useRef<HTMLInputElement>(null);
  const addSourceFileRef = useRef<HTMLInputElement>(null);
  const restoreSourceFileRef = useRef<HTMLInputElement>(null);
  const predictionFileRef = useRef<HTMLInputElement>(null);
  const comparisonRef = useRef<HTMLElement>(null);
  const modelsRef = useRef<HTMLDivElement>(null);
  const experimentRef = useRef<HTMLDivElement>(null);
  const canChooseFolder = Boolean(window.cimHost?.chooseFile);
  const selectedCaseId = selectedCase?.id;
  const visibleCases = useMemo(() => {
    const query = caseQuery.trim().toLocaleLowerCase();
    return cases.filter((item) => (!replyFilter || item.reply_status === replyFilter)
      && (!query || `${item.title} ${item.description}`.toLocaleLowerCase().includes(query)));
  }, [cases, caseQuery, replyFilter]);
  const activeCaseRef = useRef(selectedCaseId);
  activeCaseRef.current = selectedCaseId;

  const readComparison = useCallback((result: { case: FalsePositiveCase; search_id: string }) => {
    if (activeCaseRef.current !== result.case.id) return;
    setSelectedCase((current) => current?.id === result.case.id && current.revision <= result.case.revision ? result.case : current);
    setActiveSearchId(result.search_id);
    setNotice("對照搜尋已保存；相似度只代表 LV 特徵空間的外觀接近程度。");
    void api.falsePositiveCases().then(({ items }) => setCases(items)).catch(() => {});
  }, []);
  const comparison = useFalsePositiveComparisonJob(selectedCaseId, readComparison);
  const comparisonJob = comparison.job;
  const searchRunning = comparisonJob ? comparisonRunning(comparisonJob) : false;
  const retryNeedsFolders = canChooseFolder && comparisonJob?.required_folders.some((category) => (
    category === "normal" ? !normalFolder : !defectFolder
  ));
  const datasetsLoaded = useCallback((dataset: ReferenceDatasetSummary) => {
    setReferenceDatasets((current) => current.some((old) => old.id === dataset.id) ? current : [dataset, ...current]);
  }, []);

  const selectedSource = useMemo(
    () => selectedCase?.sources.find((source) => source.id === selectedSourceId) || selectedCase?.sources[0] || null,
    [selectedCase, selectedSourceId],
  );
  const searchRegions = selectedCase?.items.filter((item) => !item.withdrawn) ?? [];
  const selectedRegionIndex = searchRegions.findIndex((item) => item.id === selectedRegionId);
  const selectedRegion = searchRegions[selectedRegionIndex] ?? null;
  const sourceUnavailable = selectedSource ? unavailableSources.includes(selectedSource.id) : false;
  const searchRegion = searchRegions.find((item) => item.id === selectedRegionId);
  const searchAttribution = initialLink?.caseId === selectedCase?.id && initialLink?.regionId === searchRegion?.id
    ? initialLink?.attributionEvidenceId : undefined;
  const previewRegion = selectedRegion && selectedSource?.id === selectedRegion.source_id
    ? selectedRegion
    : null;
  const sourceRuns = (selectedCase?.external_runs ?? []).filter((run) => run.source_id === selectedSource?.id);
  const visibleRun = sourceRuns.find((run) => run.id === visibleRunId) ?? sourceRuns.at(-1);
  const selectedReviewDraft = selectedRegion
    ? updateReviewDraft(reviewDrafts, selectedRegion)
    : null;
  const regionDraftKey = selectedCase && selectedSource ? `${selectedCase.id}:${selectedSource.id}` : "";
  const regionDraft = regionDrafts[regionDraftKey] ?? emptyRegionDraft;
  const drawnRoi = roiDrag?.draftKey === regionDraftKey ? [
    Math.min(roiDrag.startX, roiDrag.currentX),
    Math.min(roiDrag.startY, roiDrag.currentY),
    Math.max(roiDrag.startX, roiDrag.currentX),
    Math.max(roiDrag.startY, roiDrag.currentY),
  ] as [number, number, number, number] : regionDraft.drawn;
  const activeSearch = useMemo<FalsePositiveSearch | null>(
    () => selectedCase?.searches.find((search) => search.id === activeSearchId)
      || selectedCase?.searches[selectedCase.searches.length - 1]
      || null,
    [selectedCase, activeSearchId],
  );
  const activeSearchRegion = activeSearch
    ? selectedCase?.items.find((item) => item.id === activeSearch.query_item_id) || null
    : null;
  const activeSearchSource = activeSearchRegion
    ? selectedCase?.sources.find((source) => source.id === activeSearchRegion.source_id) || null
    : null;

  function updateRegionDraft(changes: Partial<RegionDraft>) {
    if (!regionDraftKey) return;
    setRegionDrafts((current) => ({
      ...current,
      [regionDraftKey]: { ...(current[regionDraftKey] ?? emptyRegionDraft), ...changes },
    }));
  }

  function normalizedRoiPoint(event: React.PointerEvent<HTMLDivElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    if (bounds.width <= 0 || bounds.height <= 0) return null;
    return {
      x: Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)),
      y: Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)),
    };
  }

  function startRoiDrawing(event: React.PointerEvent<HTMLDivElement>) {
    if (!roiDrawing || !regionDraftKey || busy || event.button !== 0) return;
    const point = normalizedRoiPoint(event);
    if (!point) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    setRoiDrag({ draftKey: regionDraftKey, startX: point.x, startY: point.y, currentX: point.x, currentY: point.y });
  }

  function moveRoiDrawing(event: React.PointerEvent<HTMLDivElement>) {
    if (roiDrag?.draftKey !== regionDraftKey) return;
    const point = normalizedRoiPoint(event);
    if (!point) return;
    setRoiDrag((current) => current
      ? { ...current, currentX: point.x, currentY: point.y }
      : null);
  }

  function finishRoiDrawing(event: React.PointerEvent<HTMLDivElement>) {
    if (roiDrag?.draftKey !== regionDraftKey) return;
    const point = normalizedRoiPoint(event);
    if (!point) {
      setRoiDrag(null);
      return;
    }
    const x1 = Math.min(roiDrag.startX, point.x);
    const y1 = Math.min(roiDrag.startY, point.y);
    const x2 = Math.max(roiDrag.startX, point.x);
    const y2 = Math.max(roiDrag.startY, point.y);
    setRoiDrag(null);
    if (x2 - x1 < 0.005 || y2 - y1 < 0.005) {
      setError("框選範圍太小；請在影像上拖曳較大的區域，或直接編輯 ROI 數值。");
      return;
    }
    const selectedRoi: [number, number, number, number] = [x1, y1, x2, y2];
    updateRegionDraft({ drawn: selectedRoi, coordinates: [x1.toFixed(4), y1.toFixed(4), x2.toFixed(4), y2.toFixed(4)] });
    setError("");
    setNotice("ROI 已從影像框選；送出前仍可調整座標。");
  }

  async function refreshCases(selectId?: string) {
    const response = await api.falsePositiveCases();
    setCases(response.items);
    if (selectId) {
      const latest = await api.falsePositiveCase(selectId);
      setSelectedCase(latest);
      setSelectedSourceId(latest.sources[0]?.id || "");
      setSelectedRegionId(latest.items.find((item) => !item.withdrawn)?.id || "");
    }
    return response.items;
  }

  const selectOpenedCase = useCallback((opened: FalsePositiveCase, link?: FalsePositiveCaseLink) => {
    const linkedRegion = opened.items.find((item) => item.id === link?.regionId && !item.withdrawn);
    const linkedSource = opened.sources.find((source) => source.id === link?.sourceId);
    const regionSource = opened.sources.find((source) => source.id === linkedRegion?.source_id);
    const selectedSource = linkedSource ?? regionSource;
    setSelectedCase(opened);
    setSelectedSourceId(selectedSource?.id ?? opened.sources[0]?.id ?? "");
    setSelectedRegionId(linkedRegion?.id ?? opened.items.find((item) => !item.withdrawn && (!selectedSource || item.source_id === selectedSource.id))?.id ?? "");
    setRoiDrag(null);
    setRoiDrawing(false);
    setActiveSearchId(opened.searches[opened.searches.length - 1]?.id || "");
    setSearchSettingsOpen(!opened.searches.length || link?.caseSection === "comparison" || linkedRegion?.origin === "cam_region");
    setReviewDrafts(Object.fromEntries(opened.items.map((item) => [item.id, updateReviewDraft({}, item)])));
    setDraftConflictIds([]);
    setNotice(`已讀回案件版本 ${opened.revision}。`);
  }, []);

  function viewImportedCases(imported: FalsePositiveCase[], existingCaseId?: string) {
    if (!imported.length) return;
    const first = imported[0];
    if (existingCaseId) {
      setSelectedCase((current) => current?.id === first.id && current.revision <= first.revision ? first : current);
      if (activeCaseRef.current === existingCaseId) setNotice("資料集已補入目前案件。");
    } else if (!activeCaseRef.current) {
      selectOpenedCase(first);
      setNotice(`已匯入 ${imported.length} 個案件，已開啟第一件。`);
    }
    void refreshCases().catch((reason: unknown) => setError(errorMessage(reason)));
  }

  function acceptCaseUpdate(next: FalsePositiveCase) {
    setSelectedCase((current) => current?.id === next.id && current.revision <= next.revision ? next : current);
    void refreshCases().catch((reason: unknown) => setError(errorMessage(reason)));
  }

  function selectRegion(item: FalsePositiveRegion) {
    setSelectedRegionId(item.id);
    setSelectedSourceId(item.source_id);
    setRoiDrag(null);
  }

  function applyRegionChange(next: FalsePositiveCase, change: CaseRegionChange) {
    if (activeCaseRef.current !== next.id) return;
    if (change.kind === "region") {
      const item = next.items.find((region) => region.id === change.targetId);
      if (item) {
        setReviewDrafts((current) => ({ ...current, [item.id]: updateReviewDraft({}, item) }));
        if (!item.withdrawn) selectRegion(item);
        else if (selectedRegionId === item.id) setSelectedRegionId("");
      }
      setRoiDrag(null);
      setRoiDrawing(false);
    }
    acceptCaseUpdate(next);
  }

  useEffect(() => {
    let current = true;
    void api.falsePositiveCases()
      .then((response) => { if (current) setCases(response.items); })
      .catch((reason: unknown) => { if (current) setError(errorMessage(reason)); })
      .finally(() => { if (current) setLoading(false); });
    if (initialLink) {
      setBusy(true);
      void api.falsePositiveCase(initialLink.caseId)
        .then((opened) => { if (current) selectOpenedCase(opened, initialLink); })
        .catch(() => { if (current) setError("無法從連結開啟案件。請從左側選擇已保存的案件。"); })
        .finally(() => { if (current) setBusy(false); });
    }
    return () => { current = false; };
  }, [initialLink, selectOpenedCase]);

  useEffect(() => {
    let open = true;
    void referenceDatasetApi.list().then(({ items }) => { if (open) setReferenceDatasets(items); })
      .catch((reason: unknown) => { if (open) setError(errorMessage(reason)); });
    return () => { open = false; };
  }, []);
  useEffect(() => {
    if (selectedCaseId) {
      onSelectionChange({ caseId: selectedCaseId, sourceId: selectedSourceId, regionId: selectedRegionId });
    }
  }, [onSelectionChange, selectedCaseId, selectedRegionId, selectedSourceId]);

  useEffect(() => {
    if (selectedCaseId !== initialLink?.caseId || !initialLink?.caseSection) return;
    const section = initialLink.caseSection === "comparison" ? comparisonRef.current
      : initialLink.caseSection === "experiment" ? experimentRef.current : modelsRef.current;
    const frame = window.requestAnimationFrame(() => {
      section?.focus({ preventScroll: true });
      section?.scrollIntoView({ block: "start" });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [initialLink, selectedCaseId]);

  useEffect(() => {
    if (!selectedCase) return;
    setSelectedSourceId((current) => selectedCase.sources.some((source) => source.id === current)
      ? current : selectedCase.sources[0]?.id || "");
    setSelectedRegionId((current) => selectedCase.items.some((item) => !item.withdrawn && item.id === current)
      ? current : selectedCase.items.find((item) => !item.withdrawn && item.source_id === selectedSourceId)?.id || "");
    setReviewDrafts((current) => {
      const next = { ...current };
      for (const item of selectedCase.items) {
        if (!next[item.id]) {
          next[item.id] = {
            verdict: item.review.verdict,
            reviewer: item.review.reviewer,
            reason: item.review.reason,
          };
        }
      }
      return next;
    });
  }, [selectedCase, selectedSourceId]);

  async function createCase(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const file = createFileRef.current?.files?.[0];
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const created = await api.createFalsePositiveCase({
        ...await caseImageInput(file, createLocal, createSourceKind),
        title: newTitle,
        description: newDescription,
        external_model_id: newModel,
        threshold: newThreshold,
        raw_output: newRawOutput,
      });
      setSelectedCase(created);
      setSelectedSourceId(created.sources[0]?.id || "");
      setSelectedRegionId("");
      setRoiDrag(null);
      setRoiDrawing(false);
      setActiveSearchId("");
      setNewTitle("");
      setNewDescription("");
      setNewModel("");
      setNewThreshold("");
      setNewRawOutput("");
      if (createFileRef.current) createFileRef.current.value = "";
      setCreateLocal(emptyImagePath);
      await refreshCases();
      const duplicates = cases.filter((item) => item.sources.some((source) => source.sha256 === created.sources[0]?.sha256));
      setNotice("案件已保存；外部模型尚未重播。" + (duplicates.length ? ` 相同圖片已有案件：${duplicates.map((item) => `${item.title}（${item.id}）`).join("、")}` : ""));
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function checkSourceMatches(file: File | undefined, local: typeof emptyImagePath, kind: "original" | "screenshot") {
    setBusy(true);
    setError("");
    try {
      const { items } = await api.falsePositiveSourceMatches(await caseImageInput(file, local, kind));
      setNotice(items.length ? `相同圖片已有案件：${items.map((item) => `${item.title}（${item.id}）`).join("、")}` : "沒有找到相同圖片的案件。");
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function openCase(caseId: string) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      selectOpenedCase(await api.falsePositiveCase(caseId));
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function reloadCase() {
    if (!selectedCase) return;
    setBusy(true);
    setError("");
    try {
      const latest = await api.falsePositiveCase(selectedCase.id);
      setSelectedCase(latest);
      setActiveSearchId(latest.searches[latest.searches.length - 1]?.id || "");
      const nextDrafts = { ...reviewDrafts };
      const conflicts: string[] = [];
      for (const item of latest.items) {
        const old = selectedCase.items.find((row) => row.id === item.id);
        const draft = reviewDrafts[item.id];
        const changed = old && draft && (draft.verdict !== old.review.verdict || draft.reviewer !== old.review.reviewer || draft.reason !== old.review.reason);
        if (changed) conflicts.push(item.id);
        else nextDrafts[item.id] = updateReviewDraft({}, item);
      }
      setReviewDrafts(nextDrafts);
      setDraftConflictIds(conflicts);
      await refreshCases();
      setNotice(`已重新載入案件版本 ${latest.revision}，未保存的區域覆核草稿已保留。`);
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function addSource(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedCase) return;
    const file = addSourceFileRef.current?.files?.[0];
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const updated = await api.addFalsePositiveSource(selectedCase.id, selectedCase.revision, {
        ...await caseImageInput(file, addLocal, newSourceKind),
      });
      setSelectedCase(updated);
      const added = updated.sources[updated.sources.length - 1];
      setSelectedSourceId(added?.id || "");
      setRoiDrag(null);
      if (addSourceFileRef.current) addSourceFileRef.current.value = "";
      setAddLocal(emptyImagePath);
      await refreshCases();
      const duplicates = cases.filter((item) => item.id !== selectedCase.id && item.sources.some((source) => source.sha256 === added?.sha256));
      setNotice(`${sourceKindLabel(newSourceKind)}已加入案件；原來源仍保留。` + (duplicates.length ? ` 相同圖片已有案件：${duplicates.map((item) => `${item.title}（${item.id}）`).join("、")}` : ""));
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function addRegion(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedCase || !selectedSource) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const roi = regionDraft.coordinates.map(Number);
      const scoreText = regionDraft.score.trim();
      const score = scoreText === "" ? null : Number(scoreText);
      if (scoreText && !Number.isFinite(score)) {
        throw new Error("預測分數必須是有限數值；未知時請留空。");
      }
      const response = await api.addFalsePositiveRegion(selectedCase.id, selectedCase.revision, {
        source_id: selectedSource.id,
        roi,
        label: regionDraft.label,
        score,
        prediction_id: regionDraft.predictionId,
      });
      setSelectedCase(response.case);
      setSelectedRegionId(response.item_id);
      setRegionDrafts((current) => {
        const next = { ...current };
        delete next[regionDraftKey];
        return next;
      });
      await refreshCases();
      setNotice("爭議區域已加入，狀態為待覆核。");
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function selectDetection(index: number) {
    if (!selectedCase || !visibleRun) return;
    const detection = visibleRun.prediction.detections[index];
    if (!detection) return;
    setBusy(true);
    setError("");
    try {
      const result = await api.bindExternalDetectorTarget(selectedCase.id, visibleRun.id, {
        expected_revision: selectedCase.revision,
        output_index: detection.output_index ?? index,
        class_name: detection.class,
      });
      setSelectedCase(result.case);
      setSelectedRegionId(result.item_id);
      setNotice("已選取此模型預測框，可直接覆核。");
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function importPredictions(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedCase || !selectedSource) return;
    const file = predictionFileRef.current?.files?.[0];
    if (!file) {
      setError("請選擇六欄 YOLO 預測檔。");
      return;
    }
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const response = await api.importFalsePositiveYolo(selectedCase.id, selectedCase.revision, {
        source_id: selectedSource.id,
        filename: file.name,
        content: await file.text(),
      });
      setSelectedCase(response.case);
      setSelectedRegionId(response.case.items[response.case.items.length - response.imported]?.id || "");
      if (predictionFileRef.current) predictionFileRef.current.value = "";
      await refreshCases();
      setNotice(`已匯入 ${response.imported} 個預測區域；全部保持待覆核。`);
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function saveReview() {
    if (!selectedCase || !selectedRegion || !selectedReviewDraft) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const updated = await api.reviewFalsePositiveRegion(
        selectedCase.id,
        selectedRegion.id,
        selectedCase.revision,
        selectedReviewDraft,
      );
      setSelectedCase(updated);
      setReviewDrafts((current) => ({
        ...current,
        [selectedRegion.id]: { ...selectedReviewDraft },
      }));
      setDraftConflictIds((current) => current.filter((id) => id !== selectedRegion.id));
      await refreshCases();
      setNotice("此區域覆核已保存；其他區域與整圖標籤不會隨之改變。");
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  function comparisonFolderInput() {
    const [normalGrant, defectGrant] = api.folderGrantIds([normalFolder, defectFolder]);
    return {
      normal_folder: normalFolder,
      normal_folder_grant_id: normalGrant,
      defect_folder: defectFolder,
      defect_folder_grant_id: defectGrant,
    };
  }

  async function chooseComparisonFolder(category: "normal" | "defect") {
    setChoosingFolder(true);
    setError("");
    try {
      const paths = await api.chooseNativeFolders();
      if (!paths.length) return;
      if (paths.length !== 1) throw new Error("請一次選擇一個對照資料夾。");
      const setFolder = category === "normal" ? setNormalFolder : setDefectFolder;
      setFolder(paths[0]);
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setChoosingFolder(false);
    }
  }

  async function findComparison(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedCase || !searchRegion) {
      setError("先加入或選取一個爭議區域，再找對照。");
      return;
    }
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const response = await api.searchFalsePositiveCase(selectedCase.id, {
        expected_revision: selectedCase.revision,
        item_id: searchRegion.id,
        attribution_evidence_id: searchAttribution,
        ...comparisonFolderInput(),
        normal_dataset_id: normalDatasetId || undefined,
        defect_dataset_id: defectDatasetId || undefined,
        candidate_scope: candidateScope,
        limit: searchLimit,
        top_k: searchTopK,
        include_history: includeHistory,
        background: true,
      });
      if (activeCaseRef.current !== selectedCase.id) return;
      if ("job" in response) comparison.track(response.job);
      else readComparison(response);
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function addSearchCandidate(row: FalsePositiveSearchRow) {
    if (!selectedCase || !activeSearch || activeSearch.query_revision_stale) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const response = await api.addFalsePositiveSearchCandidate(
        selectedCase.id,
        activeSearch.id,
        row.id,
        selectedCase.revision,
        row.category,
      );
      setSelectedCase(response.case);
      await refreshCases();
      setNotice(response.added ? "對照已加入待覆核候選；尚未成為人工標籤。" : "此影像與區域已在待覆核候選中。");
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  function showNewCaseForm() {
    onSelectionChange(null);
    setSelectedCase(null);
    setSelectedSourceId("");
    setSelectedRegionId("");
    setRoiDrag(null);
    setRoiDrawing(false);
    setActiveSearchId("");
    setError("");
    setNotice("");
  }

  function retrySourceImage(sourceId: string) {
    setUnavailableSources((current) => current.filter((id) => id !== sourceId));
    setImageVersion((value) => value + 1);
  }

  async function restoreSourceImage(event: React.FormEvent) {
    event.preventDefault();
    const file = restoreSourceFileRef.current?.files?.[0];
    if (!selectedCase || !selectedSource || !file) {
      setError("請先選擇要補回的原始圖片。");
      return;
    }
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const restored = await api.restoreFalsePositiveSource(
        selectedCase.id, selectedSource.id, selectedCase.revision, await fileToBase64(file),
      );
      retrySourceImage(restored.source_id);
      setNotice("原始圖片已依 SHA-256 驗證並修復，既有區域和證據已重新連結。");
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="fp-case-workspace" aria-labelledby="fp-case-title">
      <aside className="fp-case-sidebar">
        <div className="eyebrow">FALSE-POSITIVE CASES</div>
        <h1 id="fp-case-title">誤逮案件</h1>
        <p>保存外部報案來源，逐區域覆核並保留每次案件版本。</p>
        <button type="button" className="fp-new-case-button" disabled={busy} onClick={showNewCaseForm}>＋ 建立案件</button>
        <div className="fp-case-list-heading">案件列表 <span>{visibleCases.length} / {cases.length}</span></div>
        <label>搜尋案件名稱或描述<input type="search" value={caseQuery} onChange={(event) => setCaseQuery(event.target.value)} /></label>
        <label>回覆狀態<select value={replyFilter} onChange={(event) => setReplyFilter(event.target.value as typeof replyFilter)}>
          <option value="">全部</option><option value="draft">待回覆</option><option value="replied">已回覆</option>
        </select></label>
        {loading ? <p className="fp-muted">載入案件…</p> : cases.length === 0 ? (
          <p className="fp-muted">尚無已保存案件。</p>
        ) : <div className="fp-case-list" aria-label="案件導航">
          {visibleCases.map((item) => (
            <button
              type="button"
              key={item.id}
              data-testid={`fp-open-case-${item.id}`}
              aria-current={selectedCase?.id === item.id ? "page" : undefined}
              className={selectedCase?.id === item.id ? "active" : ""}
              onClick={() => void openCase(item.id)}
              disabled={busy}
            >
              <strong>{item.title}</strong>
              <span>{item.id} · v{item.revision}</span>
              <small>{item.sources.length} 個來源 · {item.items.length} 個區域</small>
            </button>
          ))}
        </div>}
        <div className="fp-privacy-note">本機保存 · 來源影像使用 SHA-256 身分 · 不修改原始資料集</div>
      </aside>

      <section className="fp-case-main">
        {workspaceId && <InvestigationWorkspaceBanner status={workspaceStatus} onReturn={() => switchWorkspace(null)} />}
        {error && <div className="alert alert-error" data-testid="fp-case-error" role="alert">{error}</div>}
        {notice && <div className="alert alert-info" data-testid="fp-case-notice" role="status">{notice}</div>}
        <details className="fp-card fp-reference-library">
          <summary>調查資料庫</summary>
          <ReferenceDatasetLibrary datasets={referenceDatasets} onDatasetSaved={datasetsLoaded} />
        </details>
        <InvestigationWorkspaceBackup onOpen={(result) => switchWorkspace(result.workspace_id, result.first_case_id)} />
        <details className="fp-card" onToggle={(event) => setModelLibraryOpen(event.currentTarget.open)}>
          <summary>外部模型庫與圖片試跑</summary>
          <FalsePositiveExternalModels active={modelLibraryOpen} cases={cases}
            onTrialPublished={(result) => {
              selectOpenedCase(result.case, { caseId: result.case.id, sourceId: result.source_id });
              void refreshCases();
            }} />
        </details>
        <details className="fp-card" onToggle={(event) => setWorkLogOpen(event.currentTarget.open)}>
          <summary>跨案件工作紀錄</summary>
          <FalsePositiveWorkLog active={workLogOpen} cases={cases} onCaseUpdated={acceptCaseUpdate}
            onOpenCase={(caseId, step, target) => {
              void api.falsePositiveCase(caseId).then((opened) => {
                selectOpenedCase(opened, { caseId, sourceId: target.sourceId, regionId: target.itemId });
                window.requestAnimationFrame(() => {
                  const section = step === "comparison" ? comparisonRef.current : step === "models" ? modelsRef.current : null;
                  section?.scrollIntoView({ block: "start" });
                });
              }).catch((reason: unknown) => setError(errorMessage(reason)));
            }} />
        </details>

        {!selectedCase ? (
          <section className="fp-card fp-create-card">
            <div className="eyebrow">NEW INVESTIGATION</div>
            <h2>建立誤逮案件</h2>
            <p>先保存可取得的截圖或原圖；來源可在建案後補入。建立案件不會自動重播外部模型。</p>
            <form className="fp-form" onSubmit={(event) => void createCase(event)}>
              <label>案件名稱（可留空）
                <input aria-label="案件名稱（可留空）" value={newTitle} onChange={(event) => setNewTitle(event.target.value)} maxLength={240} />
              </label>
              <label>建立時的影像類型
                <select aria-label="新案件來源類型" value={createSourceKind} onChange={(event) => setCreateSourceKind(event.target.value as "original" | "screenshot")}>
                  <option value="screenshot">截圖</option>
                  <option value="original">原圖</option>
                </select>
              </label>
              <CaseImageFields fileLabel="報案圖片或截圖" inputLabel="建立案件圖片" fileRef={createFileRef} local={createLocal} setLocal={setCreateLocal} disabled={busy} onError={setError} />
              <button type="button" className="fp-secondary-button" disabled={busy} onClick={() => void checkSourceMatches(createFileRef.current?.files?.[0], createLocal, createSourceKind)}>檢查相同圖片案件</button>
              <label className="fp-form-wide">使用者描述／報案理由
                <textarea aria-label="使用者描述／報案理由" value={newDescription} onChange={(event) => setNewDescription(event.target.value)} rows={3} maxLength={10000} />
              </label>
              <label>外部模型版本（未知可留空）
                <input aria-label="外部模型版本" value={newModel} onChange={(event) => setNewModel(event.target.value)} maxLength={240} />
              </label>
              <label>預測門檻（未知可留空）
                <input aria-label="預測門檻" value={newThreshold} onChange={(event) => setNewThreshold(event.target.value)} maxLength={120} />
              </label>
              <label className="fp-form-wide">外部模型原始預測／輸出（可留空）
                <textarea aria-label="外部模型原始預測／輸出" value={newRawOutput} onChange={(event) => setNewRawOutput(event.target.value)} rows={3} maxLength={20000} />
              </label>
              <button className="run-button fp-form-wide" type="submit" disabled={busy}>{busy ? "正在保存…" : "建立案件"}</button>
            </form>
            <p className="fp-boundary-note">截圖含有文字、框線或縮放時，會保留為獨立來源，不會當成外部模型的原始輸入。</p>
            <details className="fp-search-settings">
              <summary>批次收案／由資料集建立案件</summary>
              <ReferenceDatasetIntake datasets={referenceDatasets} onImported={viewImportedCases} onDatasetSaved={datasetsLoaded} />
            </details>
          </section>
        ) : (
          <>
            <header className="fp-detail-header">
              <div>
                <div className="eyebrow">CASE {selectedCase.id}</div>
                <h2 data-testid="fp-case-title-readback">{selectedCase.title}</h2>
                <p>版本 {selectedCase.revision} · 外部模型 {selectedCase.external_runs.length ? `${selectedCase.external_runs.length} 筆推論已保存` : "尚未執行"} · 逐區域記錄，不產生整圖標籤</p>
              </div>
              <button type="button" className="fp-secondary-button" onClick={() => void reloadCase()} disabled={busy}>重新載入案件</button>
            </header>
            <FalsePositiveCaseEffort key={selectedCase.id} caseData={selectedCase} onSaved={acceptCaseUpdate} />
            <FalsePositiveReportedContext key={selectedCase.id} value={selectedCase} onSaved={acceptCaseUpdate} />
            <details className="fp-card fp-reference-library">
              <summary>補入多張圖片／匯入紀錄</summary>
              <ReferenceDatasetIntake key={selectedCase.id} caseId={selectedCase.id} caseRevision={selectedCase.revision}
                datasets={referenceDatasets} onImported={(imported) => viewImportedCases(imported, selectedCase.id)}
                onDatasetSaved={datasetsLoaded} />
            </details>

            <div className="fp-content-grid">
              <section className="fp-card fp-source-card">
                <div className="fp-card-heading">
                  <div><div className="eyebrow">IMAGE SOURCES</div><h3>案件影像來源</h3></div>
                  <span>{selectedCase.sources.length} 個來源</span>
                </div>
                <div className="fp-source-nav" aria-label="影像來源導航">
                  {selectedCase.sources.map((source) => (
                    <button
                      type="button"
                      key={source.id}
                      data-testid={`fp-source-${source.id}`}
                      aria-pressed={selectedSource?.id === source.id}
                      onClick={() => {
                        setSelectedSourceId(source.id);
                        setSelectedRegionId(searchRegions.find((item) => item.source_id === source.id)?.id || "");
                        setRoiDrag(null);
                      }}
                    >
                      <strong>{sourceKindLabel(source.kind)} · {source.name}</strong>
                      <small>{shortHash(source.sha256)}</small>
                    </button>
                  ))}
                </div>
                {selectedSource && sourceUnavailable && <form className="fp-add-source-form" onSubmit={(event) => void restoreSourceImage(event)}
                  data-testid="fp-restore-source">
                  <p className="alert alert-error" role="alert">案件影像遺失或內容已改變。請補回同一份原始檔案，以保留區域與證據的對應。</p>
                  <label>補回原始檔案
                    <input key={selectedSource.id} ref={restoreSourceFileRef} aria-label="補回原始檔案" type="file"
                      accept="image/png,image/jpeg,image/bmp,image/tiff,image/webp" disabled={busy} />
                  </label>
                  <button type="submit" className="fp-secondary-button" disabled={busy}>驗證並修復案件圖片</button>
                  <button type="button" className="fp-secondary-button" disabled={busy}
                    onClick={() => retrySourceImage(selectedSource.id)}>重新讀取案件圖片</button>
                </form>}
                {selectedSource && !sourceUnavailable && <>
                  {sourceRuns.length > 0 && <label>顯示的推論紀錄
                    <select aria-label="顯示的推論紀錄" value={visibleRun?.id ?? ""} onChange={(event) => setVisibleRunId(event.target.value)}>
                      {sourceRuns.map((run) => <option key={run.id} value={run.id}>{run.at.slice(0, 19)} · {run.profile_name || "模型"} · v{run.profile_revision || "?"}</option>)}
                    </select>
                  </label>}
                  <button
                    type="button"
                    className="fp-secondary-button fp-roi-draw-toggle"
                    aria-pressed={roiDrawing}
                    onClick={() => { setRoiDrawing((active) => !active); setRoiDrag(null); }}
                  >{roiDrawing ? "停止影像框選" : "在影像上框選 ROI"}</button>
                  {roiDrawing && <p className="fp-roi-draw-help">拖曳影像建立 ROI；座標會同步到下方欄位，可再微調。</p>}
                  <figure className="fp-source-preview">
                    <div
                      className={`fp-image-stage${roiDrawing ? " fp-image-stage-drawing" : ""}`}
                      onPointerDown={startRoiDrawing}
                      onPointerMove={moveRoiDrawing}
                      onPointerUp={finishRoiDrawing}
                      onPointerCancel={() => setRoiDrag(null)}
                    >
                      <img
                        data-testid="fp-source-image"
                        src={api.falsePositiveSourceImageUrl(selectedCase.id, selectedSource.id) + `?read=${imageVersion}`}
                        alt={`${sourceKindLabel(selectedSource.kind)} ${selectedSource.name}`}
                        draggable={false}
                        onError={() => setUnavailableSources((current) => current.includes(selectedSource.id) ? current : [...current, selectedSource.id])}
                      />
                      {previewRegion && <svg
                        data-testid="fp-selected-region-roi"
                        aria-label="目前爭議區域 ROI"
                        viewBox="0 0 1 1"
                        preserveAspectRatio="none"
                      >
                        <rect
                          x={previewRegion.roi[0]}
                          y={previewRegion.roi[1]}
                          width={previewRegion.roi[2] - previewRegion.roi[0]}
                          height={previewRegion.roi[3] - previewRegion.roi[1]}
                        />
                      </svg>}
                      {!roiDrawing && <svg className="fp-all-regions" aria-label="案件與預測框" viewBox="0 0 1 1" preserveAspectRatio="none">
                        {searchRegions.filter((item) => item.source_id === selectedSource.id).map((item) => <rect key={item.id}
                          className="fp-selectable-region" x={item.roi[0]} y={item.roi[1]} width={item.roi[2] - item.roi[0]} height={item.roi[3] - item.roi[1]}
                          onClick={() => selectRegion(item)}><title>{item.label || "爭議區域"}</title></rect>)}
                        {visibleRun?.prediction.detections?.map((detection, index) => <rect key={`${visibleRun.id}-${index}`} className="fp-selectable-detection"
                          x={detection.box[0]} y={detection.box[1]} width={detection.box[2] - detection.box[0]} height={detection.box[3] - detection.box[1]}
                          onClick={() => void selectDetection(index)}><title>{detection.class} · {detection.score.toFixed(3)}</title></rect>)}
                      </svg>}
                      {drawnRoi && <svg
                        data-testid="fp-drawn-region-roi"
                        aria-label="正在框選的 ROI"
                        viewBox="0 0 1 1"
                        preserveAspectRatio="none"
                      >
                        <rect className="fp-draft-roi" x={drawnRoi[0]} y={drawnRoi[1]} width={drawnRoi[2] - drawnRoi[0]} height={drawnRoi[3] - drawnRoi[1]} />
                      </svg>}
                    </div>
                  </figure>
                  {Boolean(visibleRun?.prediction.detections?.length) && <div aria-label="模型預測框清單">
                    {visibleRun?.prediction.detections.map((detection, index) => <button type="button" className="fp-secondary-button" disabled={busy}
                      key={`${visibleRun.id}-${index}`} onClick={() => void selectDetection(index)}>
                      預測框 {index + 1} · {detection.class} · {detection.score.toFixed(3)}
                    </button>)}
                  </div>}
                  <dl className="fp-source-metadata">
                    <div><dt>來源類型</dt><dd>{sourceKindLabel(selectedSource.kind)}</dd></div>
                    <div><dt>影像尺寸</dt><dd>{selectedSource.size[0]} × {selectedSource.size[1]}</dd></div>
                    <div><dt>SHA-256</dt><dd title={selectedSource.sha256}>{shortHash(selectedSource.sha256)}</dd></div>
                  </dl>
                </>}
                <form className="fp-add-source-form" onSubmit={(event) => void addSource(event)}>
                  <label>補入來源類型
                    <select aria-label="補入來源類型" value={newSourceKind} onChange={(event) => setNewSourceKind(event.target.value as "original" | "screenshot")}>
                      <option value="original">原圖</option>
                      <option value="screenshot">截圖</option>
                    </select>
                  </label>
                  <CaseImageFields fileLabel="補入原圖或截圖" inputLabel="補入原圖或截圖" fileRef={addSourceFileRef} local={addLocal} setLocal={setAddLocal} disabled={busy} onError={setError} />
                  <button type="button" className="fp-secondary-button" disabled={busy} onClick={() => void checkSourceMatches(addSourceFileRef.current?.files?.[0], addLocal, newSourceKind)}>檢查相同圖片案件</button>
                  <button type="submit" className="fp-secondary-button" disabled={busy}>加入此案件</button>
                </form>
              </section>

              <section className="fp-card fp-region-card">
                <div className="fp-card-heading">
                  <div><div className="eyebrow">REGION REVIEW</div><h3>案件與區域</h3></div>
                  <span data-testid="fp-region-count">{searchRegions.length} 個區域</span>
                </div>
                <p className="fp-boundary-note">每個 ROI 獨立記錄 normal／defect／disputed／insufficient；缺少預測或標註不會自動成為正常。</p>
                <form className="fp-prediction-import" onSubmit={(event) => void importPredictions(event)}>
                  <label>匯入來源影像的六欄 YOLO 預測（class cx cy width height confidence）
                    <input ref={predictionFileRef} data-testid="fp-yolo-file" aria-label="YOLO 預測檔" type="file" accept=".txt,text/plain" />
                  </label>
                  <button type="submit" className="fp-secondary-button" disabled={busy || !selectedSource}>匯入 YOLO 預測</button>
                </form>

                <form className="fp-add-region-form" onSubmit={(event) => void addRegion(event)}>
                  <h4>手動加入爭議區域</h4>
                  <label>預測類別／爭議名稱
                    <input aria-label="預測類別／爭議名稱" value={regionDraft.label} onChange={(event) => updateRegionDraft({ label: event.target.value })} maxLength={256} disabled={busy} />
                  </label>
                  <label>預測分數（未知可留空）
                    <input aria-label="預測分數（未知可留空）" inputMode="decimal" value={regionDraft.score} onChange={(event) => updateRegionDraft({ score: event.target.value })} disabled={busy} />
                  </label>
                  <label>預測框 ID（可留空）
                    <input aria-label="預測框 ID" value={regionDraft.predictionId} onChange={(event) => updateRegionDraft({ predictionId: event.target.value })} maxLength={256} disabled={busy} />
                  </label>
                  <div className="fp-roi-grid" aria-label="Normalized ROI">
                    {regionDraft.coordinates.map((value, index) => (
                      <label key={index}>ROI {(["x1", "y1", "x2", "y2"] as const)[index]}
                        <input aria-label={`ROI ${(["x1", "y1", "x2", "y2"] as const)[index]}`} inputMode="decimal" value={value} disabled={busy} onChange={(event) => {
                          const coordinates = [...regionDraft.coordinates] as RegionDraft["coordinates"];
                          coordinates[index] = event.target.value;
                          updateRegionDraft({ coordinates, drawn: null });
                        }} />
                      </label>
                    ))}
                  </div>
                  <button type="submit" className="fp-secondary-button" disabled={busy || !selectedSource}>加入爭議區域</button>
                </form>

                {searchRegions.length === 0 ? <div className="fp-empty-regions">尚無爭議區域。可以手動新增，或匯入 YOLO 預測檔。</div> : <>
                  <div className="fp-region-nav" aria-label="區域導航">
                    <button type="button" className="fp-secondary-button" disabled={selectedRegionIndex <= 0} onClick={() => selectRegion(searchRegions[selectedRegionIndex - 1])}>上一區域</button>
                    <span data-testid="fp-region-position">{Math.max(selectedRegionIndex + 1, 0)} / {searchRegions.length}</span>
                    <button type="button" className="fp-secondary-button" disabled={selectedRegionIndex >= searchRegions.length - 1} onClick={() => selectRegion(searchRegions[selectedRegionIndex + 1])}>下一區域</button>
                  </div>
                  <div className="fp-region-tabs" aria-label="選擇案件區域">
                    {searchRegions.map((item, index) => (
                      <button
                        type="button"
                        key={item.id}
                        data-testid={`fp-region-tab-${item.id}`}
                        aria-current={item.id === selectedRegionId ? "step" : undefined}
                        onClick={() => selectRegion(item)}
                      >
                        <strong>區域 {index + 1} · {item.label || "未命名"}</strong>
                        <small>{verdictLabels.get(item.review.verdict)}</small>
                      </button>
                    ))}
                  </div>
                  {selectedRegion && selectedReviewDraft && <section className="fp-review-detail" data-testid={`fp-region-review-${selectedRegionIndex}`}>
                    {draftConflictIds.includes(selectedRegion.id) && <div className="alert alert-info" role="status">
                      <strong>已保留這個區域的未保存草稿。</strong>
                      <p>最新保存結果：{verdictLabels.get(selectedRegion.review.verdict)} · {selectedRegion.review.reviewer || "無覆核者"} · {selectedRegion.review.reason || "無判斷依據"}</p>
                      <p>下方欄位是你的草稿，確認後可儲存。</p>
                      <button type="button" className="fp-secondary-button" onClick={() => {
                        setReviewDrafts((current) => ({ ...current, [selectedRegion.id]: updateReviewDraft({}, selectedRegion) }));
                        setDraftConflictIds((current) => current.filter((id) => id !== selectedRegion.id));
                      }}>使用最新保存結果</button>
                    </div>}
                    <div className="fp-review-heading">
                      <div><strong>區域 {selectedRegionIndex + 1} · {selectedRegion.label || "未命名"}</strong><small>{selectedRegion.origin === "cam_region" ? "熱圖圈選" : selectedRegion.origin === "yolo_prediction_file" ? "外部 YOLO 預測" : "手動建立"}</small></div>
                      <span>{selectedRegion.score === null ? "分數未知" : `分數 ${selectedRegion.score}`}</span>
                    </div>
                    <dl className="fp-region-metadata">
                      <div><dt>來源</dt><dd>{selectedCase.sources.find((source) => source.id === selectedRegion.source_id)?.name || "來源不存在"}</dd></div>
                      <div><dt>Normalized ROI (x1, y1, x2, y2)</dt><dd>{selectedRegion.roi.map((value) => value.toFixed(4)).join(", ")}</dd></div>
                      <div><dt>預測 ID</dt><dd>{selectedRegion.prediction_id || "—"}</dd></div>
                    </dl>
                    {"external_target" in selectedRegion && Boolean(selectedRegion.external_target) && <button type="button" className="fp-secondary-button"
                      onClick={() => onOpenDetectorDiagnostics({ caseId: selectedCase.id, regionId: selectedRegion.id, sourceId: selectedRegion.source_id })}>分析此偵測框</button>}
                    <label>覆核結果
                      <select
                        aria-label="覆核結果"
                        data-testid="fp-review-verdict"
                        value={selectedReviewDraft.verdict}
                        onChange={(event) => setReviewDrafts((current) => ({
                          ...current,
                          [selectedRegion.id]: { ...selectedReviewDraft, verdict: event.target.value as ReviewDraft["verdict"] },
                        }))}
                      >
                        {verdicts.map((verdict) => <option key={verdict.value} value={verdict.value}>{verdict.label}</option>)}
                      </select>
                    </label>
                    <label>覆核者
                      <input aria-label="覆核者" data-testid="fp-reviewer" value={selectedReviewDraft.reviewer} onChange={(event) => setReviewDrafts((current) => ({
                        ...current,
                        [selectedRegion.id]: { ...selectedReviewDraft, reviewer: event.target.value },
                      }))} maxLength={256} />
                    </label>
                    <label>判斷依據
                      <textarea aria-label="判斷依據" data-testid="fp-review-reason" value={selectedReviewDraft.reason} onChange={(event) => setReviewDrafts((current) => ({
                        ...current,
                        [selectedRegion.id]: { ...selectedReviewDraft, reason: event.target.value },
                      }))} rows={3} maxLength={4000} />
                    </label>
                    <button type="button" className="run-button" data-testid="fp-save-review" onClick={() => void saveReview()} disabled={busy}>儲存此區域覆核</button>
                    <CaseRegionRevisionEditor key={selectedRegion.id} caseId={selectedCase.id} caseRevision={selectedCase.revision}
                      target={selectedRegion} kind="region" disabled={busy} onChanged={applyRegionChange}
                      drawnRoi={selectedRegion.source_id === selectedSource?.id ? regionDraft.drawn : null} />
                  </section>}
                </>}
              </section>
            </div>
            <WithdrawnCaseRegions key={selectedCase.id} caseData={selectedCase} onChanged={applyRegionChange} />
            <div ref={modelsRef} tabIndex={-1}>
              <FalsePositiveExternalModels
                key={selectedCase.id}
                caseData={selectedCase}
                cases={cases}
                onTrialPublished={(result) => { selectOpenedCase(result.case, { caseId: result.case.id, sourceId: result.source_id }); void refreshCases(); }}
                selectedSourceId={selectedSource?.id || ""}
                onCaseUpdated={(next) => {
                  setSelectedCase(next);
                  void refreshCases();
                }}
                onOpenDetectorDiagnostics={(target) => onOpenDetectorDiagnostics({ caseId: selectedCase.id, ...target })}
              />
            </div>
            <div ref={experimentRef} tabIndex={-1}>
              <FalsePositiveExperiment key={selectedCase.id} caseData={selectedCase} onCaseUpdated={acceptCaseUpdate}
                preferredRunId={initialLink?.caseSection === "experiment" ? selectedRegion?.external_target?.run_id : undefined}
                preferredRegionId={initialLink?.caseSection === "experiment" ? selectedRegion?.id : undefined} />
            </div>
            {searchRegions.some((item) => item.external_target) && <details className="fp-card" key={`batch-${selectedCase.id}`}
              onToggle={(event) => setOpenBatchCase(event.currentTarget.open ? selectedCase.id : "")}>
              <summary>批次檢查已選模型框</summary>
              {openBatchCase === selectedCase.id && <DetectorAttributionBatch caseId={selectedCase.id}
                initialRegionId={selectedRegion?.id}
                onCaseRevision={(revision) => {
                  if (revision <= selectedCase.revision) return;
                  void api.falsePositiveCase(selectedCase.id).then((next) => {
                    setSelectedCase((current) => current?.id === next.id && current.revision < next.revision ? next : current);
                    void refreshCases();
                  }).catch((reason: unknown) => setError(errorMessage(reason)));
                }} />}
            </details>}
            <FalsePositiveEvaluationTraining
              key={"evaluation-training-" + selectedCase.id}
              caseData={selectedCase}
              datasets={referenceDatasets}
              onCaseUpdated={(next) => {
                setSelectedCase((current) => current?.id === next.id && current.revision <= next.revision ? next : current);
                void refreshCases();
              }}
            />
            <section ref={comparisonRef} tabIndex={-1} className="fp-card fp-search-card" aria-labelledby="fp-search-title">
              <div className="fp-card-heading">
                <div><div className="eyebrow">AUXILIARY RETRIEVAL</div><h3 id="fp-search-title">找對照</h3></div>
                <span>{selectedCase.searches.length} 筆搜尋</span>
              </div>
              <p className="fp-boundary-note">按下「找對照案例」才載入本機 DINOv2-small 並計算；不會自動執行推論或訓練分類 head。LV cosine 相似度是外觀線索，不是外部模型信心或原因。</p>
              {searchAttribution && <p role="status" data-testid="fp-search-heatmap-context">搜尋起點連結熱圖證據 <code>{searchAttribution}</code></p>}
              <details className="fp-search-settings" open={searchSettingsOpen} onToggle={(event) => setSearchSettingsOpen(event.currentTarget.open)}>
                <summary>搜尋設定</summary>
              <form className="fp-search-form" onSubmit={(event) => void findComparison(event)}>
                <label>搜尋起點區域
                  <select aria-label="搜尋起點區域" disabled={busy || searchRegions.length === 0} value={searchRegion?.id ?? ""}
                    onChange={(event) => {
                      const item = searchRegions.find((region) => region.id === event.target.value);
                      if (!item) return;
                      setSelectedRegionId(item.id);
                      setSelectedSourceId(item.source_id);
                    }}>
                    {!searchRegion && <option value="" disabled>請選擇案件區域</option>}
                    {searchRegions.map((item) => <option key={item.id} value={item.id}>{item.label || "未命名"} · {item.id}</option>)}
                  </select>
                </label>
                {(["normal", "defect"] as const).map((category) => {
                  const name = searchCategoryLabel(category);
                  const datasetId = category === "normal" ? normalDatasetId : defectDatasetId;
                  const setDatasetId = category === "normal" ? setNormalDatasetId : setDefectDatasetId;
                  return <label key={category}>{name}資料集
                    <select value={datasetId} onChange={(event) => setDatasetId(event.currentTarget.value)}>
                      <option value="">未選擇</option>
                      {referenceDatasets.map((dataset) => <option key={dataset.id} value={dataset.id}>{dataset.name}</option>)}
                    </select>
                  </label>;
                })}
                {(["normal", "defect"] as const).map((category) => {
                  const name = searchCategoryLabel(category);
                  const folder = category === "normal" ? normalFolder : defectFolder;
                  const setFolder = category === "normal" ? setNormalFolder : setDefectFolder;
                  return <div className="fp-compare-folder" key={category}>
                    <label>{name}資料夾（可留空）
                      <LocalFolderInput value={folder} onChangeValue={setFolder}
                        placeholder={canChooseFolder ? "尚未選擇" : "本機資料夾路徑"} maxLength={4096} readOnly={canChooseFolder} />
                    </label>
                    {canChooseFolder && <div className="fp-comparison-actions">
                      <button type="button" className="fp-secondary-button" disabled={busy || choosingFolder || searchRunning}
                        onClick={() => void chooseComparisonFolder(category)}>選擇{name}資料夾</button>
                      {folder && <button type="button" className="fp-secondary-button" disabled={busy || choosingFolder || searchRunning}
                        aria-label={`移除${name}資料夾`} onClick={() => setFolder("")}>移除</button>}
                    </div>}
                  </div>;
                })}
                <label>對照圖片比對範圍
                  <select aria-label="對照圖片比對範圍" value={candidateScope} onChange={(event) => setCandidateScope(event.target.value as "whole_image" | "same_roi")}>
                    <option value="whole_image">整張對照圖（適合已裁切物件）</option>
                    <option value="same_roi">相同比例位置（僅適合已對齊影像）</option>
                  </select>
                </label>
                <label>每個來源最多搜尋圖片／區域數
                  <input aria-label="每個來源最多搜尋圖片／區域數" type="number" min={1} max={5000} value={searchLimit} onChange={(event) => setSearchLimit(Number(event.target.value))} />
                </label>
                <label>每欄最多顯示對照數
                  <input aria-label="每欄最多顯示對照數" type="number" min={1} max={100} value={searchTopK} onChange={(event) => setSearchTopK(Number(event.target.value))} />
                </label>
                <label className="fp-history-toggle">
                  <input type="checkbox" aria-label="包含已覆核歷史案件" checked={includeHistory} onChange={(event) => setIncludeHistory(event.target.checked)} />
                  <span>包含已覆核歷史案件</span>
                </label>
                <button type="submit" className="run-button fp-search-run" data-testid="fp-run-search" disabled={busy || choosingFolder || searchRunning || !searchRegion}>
                  {busy || searchRunning ? "正在搜尋…" : "找對照案例"}
                </button>
              </form>
              </details>
              {comparison.jobs.length > 1 && <label className="fp-search-history-select">對照搜尋工作
                <select value={comparisonJob?.id ?? ""} onChange={(event) => comparison.select(event.currentTarget.value)}>
                  {comparison.jobs.map((job) => <option key={job.id} value={job.id}>{job.item_id} · {job.id}</option>)}
                </select>
              </label>}
              {comparisonJob && <div className="fp-comparison-job" data-testid="fp-comparison-job">
                <div role="status">
                  {({ queued: "等待搜尋", running: "正在搜尋", succeeded: comparisonJob.search_id ? "對照搜尋已保存" : "正在保存對照結果",
                       cancelled: "已取消搜尋", failed: "搜尋失敗", interrupted: "搜尋中斷" })[comparisonJob.state]}
                  {searchRunning && comparisonJob.stage.startsWith("搜尋對照") && ` · ${comparisonJob.stage}`}
                </div>
                {searchRunning && <progress aria-label="對照搜尋進度" value={comparisonJob.progress} max={1} />}
                {comparisonJob.error && <div>{comparisonJob.error}</div>}
                {searchRunning && <button type="button" className="fp-secondary-button"
                  onClick={() => void comparison.change("cancel")}>取消搜尋</button>}
                {["cancelled", "failed", "interrupted"].includes(comparisonJob.state) && <>
                  {retryNeedsFolders && <button type="button" className="fp-secondary-button"
                    onClick={() => setSearchSettingsOpen(true)}>重新選取原對照資料夾</button>}
                  <button type="button" className="fp-secondary-button" disabled={choosingFolder || retryNeedsFolders}
                    onClick={() => void comparison.change("retry", comparisonFolderInput())}>重試搜尋</button>
                </>}
                {comparisonJob.search_id && <button type="button" className="fp-secondary-button"
                  onClick={() => setActiveSearchId(comparisonJob.search_id ?? "")}>查看搜尋結果</button>}
              </div>}
              {comparison.error && <div className="alert alert-error" role="alert">{comparison.error}
                <button type="button" className="fp-secondary-button" onClick={comparison.reload}>重新讀取搜尋進度</button>
              </div>}
              <p className="fp-search-note">正常／瑕疵資料集和資料夾是使用者提供的類別範圍，未經人工覆核。</p>

              {selectedCase.searches.length > 0 && <label className="fp-search-history-select">搜尋紀錄
                <select aria-label="搜尋紀錄" value={activeSearch?.id || ""} onChange={(event) => setActiveSearchId(event.target.value)}>
                  {selectedCase.searches.slice().reverse().map((search) => (
                    <option key={search.id} value={search.id}>{search.at.slice(0, 19)} · {search.query_item_id}</option>
                  ))}
                </select>
              </label>}

              {activeSearch && <>
                {activeSearch.query_revision_stale && <div className="alert alert-info" role="status">
                  搜尋起點已修改或撤回。這是歷史結果，請用目前區域重新搜尋以加入候選。
                </div>}
                <div className="fp-search-summary" data-testid="fp-search-summary">
                  <div>
                    <strong>搜尋起點：{activeSearchSource?.name || activeSearch.query_item_id}</strong>
                    <span>ROI {activeSearch.query_roi.map((value) => value.toFixed(3)).join(", ")}</span>
                    {"attribution_evidence_id" in activeSearch && typeof activeSearch.attribution_evidence_id === "string" && <small data-testid="fp-search-saved-heatmap-context">
                      來源熱圖證據 <code>{activeSearch.attribution_evidence_id}</code>
                    </small>}
                    <small>{activeSearchSource?.kind === "screenshot" ? "來源為截圖；外部模型原始輸入與判定尚未重現。" : "外部模型判定未重播。"}</small>
                  </div>
                  <div>
                    <strong>{String(activeSearch.recipe.model || "local model")}</strong>
                    <span>權重 SHA-256 {String(activeSearch.recipe.checkpoint_sha256 || "unknown").slice(0, 16)}…</span>
                    <small>{activeSearch.candidate_scope === "same_roi" ? "相同比例位置；不同照片不一定對齊。" : "整張候選圖與報案 ROI 比較。"}</small>
                  </div>
                </div>
                <div className="fp-search-source-summary" aria-label="搜尋來源摘要">
                  {(["normal", "defect", "history"] as const).map((category) => {
                    const source = activeSearch.sources[category];
                    const count = source.n_files ?? source.n_regions ?? 0;
                    return <div key={category}>
                      <strong>{searchCategoryLabel(category)}</strong>
                      <span>{category === "history" ? `${count} 個已覆核區域` : `${source.folder_name || "未指定來源"} · ${count}${source.truncated ? "+" : ""} 個檔案`}</span>
                      {source.dataset && <span>資料集 {source.dataset.name} · {source.dataset.n_files}{source.dataset.truncated ? "+" : ""} 張</span>}
                      {source.folder_sha256 && <small>來源指紋 {source.folder_sha256.slice(0, 16)}…</small>}
                      {source.truncated && <small>已達搜尋上限，結果不是整個來源的完整覆蓋。</small>}
                    </div>;
                  })}
                </div>
                {Object.values(activeSearch.sources).some((source) => source.truncated || source.dataset?.truncated)
                  && <div className="alert alert-info" role="status">有來源達到搜尋上限；提高上限或縮小來源後再搜尋，才能檢查剩餘部分。</div>}
                {activeSearch.skipped_total > 0 && <details className="fp-search-skipped">
                  <summary>{activeSearch.skipped_total} 個檔案無法比對</summary>
                  <ul>{activeSearch.skipped.map((row, index) => <li key={`${row.category}-${row.name}-${index}`}>{row.category} · {row.name}：{row.reason}</li>)}</ul>
                </details>}
                <div className="fp-search-columns" data-testid="fp-search-results">
                  {(["normal", "defect", "history"] as const).map((category) => (
                    <section className="fp-search-column" key={category} data-testid={`fp-search-${category}`}>
                      <h4>{searchCategoryLabel(category)}</h4>
                      {activeSearch.groups[category].length === 0
                        ? <div className="fp-search-empty">本次搜尋範圍內沒有可用對照。</div>
                        : activeSearch.groups[category].map((row) => {
                          const alreadyAdded = selectedCase.candidates.some((candidate) => candidate.id === row.id);
                          return <article className="fp-search-result-card" key={`${category}-${row.id}`}>
                            <img
                              src={api.falsePositiveSearchImageUrl(selectedCase.id, activeSearch.id, row.id)}
                              alt={`${searchCategoryLabel(category)} ${row.name}`}
                              loading="lazy"
                            />
                            <div className="fp-search-result-body">
                              <strong title={row.name}>{row.name}</strong>
                              <span>cosine 相似度 {row.similarity.toFixed(3)} · {searchStatusLabel(row)}</span>
                              {row.category === "history" && <small>歷史案件 {row.historical_case} · 外部模型 {row.external_model || "unknown"}；歷史原因不會套用到本案。</small>}
                              {row.dataset_name && <small>來源資料集 {row.dataset_name}</small>}
                              {row.label_conflict && <span className="fp-search-conflict" role="alert">同一內容也出現在另一個標籤來源，請先確認資料夾標籤。</span>}
                              <small>證據 {row.evidence_id}</small>
                              <button type="button" className="fp-secondary-button"
                                disabled={busy || alreadyAdded || activeSearch.query_revision_stale} onClick={() => void addSearchCandidate(row)}>
                                {alreadyAdded ? "已加入待覆核" : "加入待覆核"}
                              </button>
                            </div>
                          </article>;
                        })}
                    </section>
                  ))}
                </div>
              </>}
            </section>
            <FalsePositiveCaseReport
              caseData={selectedCase}
              onCaseUpdated={(next) => {
                setSelectedCase(next);
                void refreshCases();
              }}
            />
            <FalsePositiveReviewBatches
              key={selectedCase.id}
              caseData={selectedCase}
              onRegionChanged={applyRegionChange}
              onCaseUpdated={(next) => {
                setSelectedCase(next);
                void refreshCases();
              }}
            />
          </>
        )}
      </section>
    </main>
  );
}

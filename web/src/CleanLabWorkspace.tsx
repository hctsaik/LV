import { decisionText } from "./cleanlabDecision";
import CleanLabExportPanel from "./CleanLabExportPanel";
import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { useUiLanguage } from "./UiLanguage";
import {
  api,
  type CleanLabCandidate,
  type NeighborSource,
  type CleanLabCandidatePage,
  type CleanLabDecision,
  type CleanLabEvidence,
  type CleanLabHistoryItem,
  type CleanLabReviewListItem,
  type CleanLabSavedReview,
  type CleanLabStatus,
} from "./api";
import CleanLabEvidencePanel, { consensusText } from "./CleanLabEvidencePanel";
import { PriorityVotes } from "./CleanLabPriority";
import SourceImagePreview from "./SourceImagePreview";
import "./cleanlabWorkspace.css";

type Props = {
  runId: string;
  modelId: string;
  initialOffset?: number;
  startAtFirstUnreviewed?: boolean;
  initialHistory?: boolean;
  onReturnToList: () => void;
  onSwitchMode: () => void;
  modelRankingId?: string;
  neighborSource?: NeighborSource;
  neighborRankingId?: string;
  onDirtyChange?: (dirty: boolean, saving: boolean) => void;
};

type Navigation = "previous" | "next" | "list" | "mode" | number;
type RestoreRequest = {recordId: string; input: Parameters<typeof api.restoreCleanlabReview>[2]};
type Filters = { status: CleanLabStatus | ""; own: string; suggested: string; q: string };
const PAGE_SIZE = 30;

// Match cleanlab_evidence_blocker for six-decimal YOLO center and size rounding.
function validBoxAxis(center: number, size: number) {
  const edgeTolerance = 0.75e-6;
  return center >= 0 && center <= 1 && size > 0 && size <= 1 &&
    center - size / 2 >= -edgeTolerance && center + size / 2 <= 1 + edgeTolerance;
}

function operationId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") return crypto.randomUUID();
  return `${Date.now().toString(16)}-${Math.random().toString(16).slice(2)}-${Math.random().toString(16).slice(2)}`;
}

function SavedEvidence({review}: {review: CleanLabSavedReview | CleanLabHistoryItem}) {
  const {t} = useUiLanguage();
  return <small>
    {review.ranking_source === "oof" ? t("Local model assistance", "本機模型輔助") : (
      review.ranking_source === "consensus_adaptive" ? t("Consensus + automatic thresholds", "多模型共識＋分類別自動門檻")
      : review.ranking_source === "adaptive" ? t("Automatic class thresholds", "分類別自動門檻")
      : review.ranking_source === "consensus" ? t("Model consensus", "多模型共識") : t("Neighbors", "近鄰"))}
    {review.label_quality != null && review.suggested_score != null &&
      ` · ${t("Original label quality", "原標籤品質")} ${review.label_quality.toFixed(2)} · ${t("Model score", "模型分數")} ${review.suggested_score.toFixed(2)} · ${review.algorithm_version}`}
  </small>;
}

function editableDecision(candidate: CleanLabCandidate | null, modelId: string, page: CleanLabCandidatePage | null): CleanLabDecision | "" {
  const review = candidate?.review;
  if (
    review?.decision === "accept_suggestion"
    && (review.model_id !== modelId || review.suggested_label !== candidate?.suggested
      || review.ranking_source !== page?.ranking_source || review.ranking_id !== page?.ranking_id)
  ) return "";
  return review?.decision || "";
}

export default function CleanLabWorkspace({
  runId,
  modelId,
  initialOffset = 0,
  startAtFirstUnreviewed = false,
  initialHistory = false,
  onReturnToList,
  onSwitchMode,
  modelRankingId,
  neighborSource = "knn",
  neighborRankingId,
  onDirtyChange,
}: Props) {
  const { t } = useUiLanguage();
  const ranking = modelRankingId ? {ranking_source: "oof" as const, ranking_id: modelRankingId}
    : {ranking_source: neighborSource, ranking_id: neighborRankingId};
  const [page, setPage] = useState<CleanLabCandidatePage | null>(null);
  const [filters, setFilters] = useState<Filters>({ status: "", own: "", suggested: "", q: "" });
  const [candidate, setCandidate] = useState<CleanLabCandidate | null>(null);
  const [evidence, setEvidence] = useState<CleanLabEvidence | null>(null);
  const [evidenceError, setEvidenceError] = useState("");
  const [evidenceAttempt, setEvidenceAttempt] = useState(0);
  const [jumpTarget, setJumpTarget] = useState("");
  const [keyboardHelp, setKeyboardHelp] = useState(false);
  const [reviewHistoryRows, setReviewHistoryRows] = useState<CleanLabReviewListItem[]>([]);
  const [reviewHistory, setReviewHistory] = useState<CleanLabHistoryItem[]>([]);
  const [showReviewHistory, setShowReviewHistory] = useState(false);
  const [historyPage, setHistoryPage] = useState({offset: 0, total: 0});
  const [restoreRetry, setRestoreRetry] = useState<RestoreRequest | null>(null);
  const historyRequest = useRef(0);
  const [historyError, setHistoryError] = useState("");
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [selectedCandidates, setSelectedCandidates] = useState<Map<string, CleanLabCandidate>>(new Map());
  const [showBatchDialog, setShowBatchDialog] = useState(false);
  const [batchDecision, setBatchDecision] = useState<CleanLabDecision>("exclude");
  const [batchLabel, setBatchLabel] = useState("");
  const [batchPreview, setBatchPreview] = useState<Awaited<ReturnType<typeof api.cleanlabBatchPreview>> | null>(null);
  const [batchError, setBatchError] = useState("");
  const [batchBusy, setBatchBusy] = useState(false);
  const [pendingFilters, setPendingFilters] = useState<Filters | null>(null);
  const [outside, setOutside] = useState(false);
  const [activeOffset, setActiveOffset] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [imageLoaded, setImageLoaded] = useState(false);
  const [imageError, setImageError] = useState(false);
  const [error, setError] = useState("");
  const [errorAction, setErrorAction] = useState<"load" | "save" | "reload" | null>(null);
  const [saveStatus, setSaveStatus] = useState("");
  const [draftDecision, setDraftDecision] = useState<CleanLabDecision | "">("");
  const [draftLabel, setDraftLabel] = useState("");
  const [pendingNavigation, setPendingNavigation] = useState<Navigation | null>(null);
  const requestId = useRef(0);
  const pendingOperation = useRef<{ key: string; id: string } | null>(null);
  const retryNext = useRef(false);
  const [navigationRetry, setNavigationRetry] = useState<(() => Promise<void>) | null>(null);
  const initialized = useRef(false);
  const title = useRef<HTMLHeadingElement>(null);
  const position = useRef<HTMLDivElement>(null);
  const batchOperation = useRef<{ key: string; id: string } | null>(null);

  function installPage(nextPage: CleanLabCandidatePage, absoluteOffset: number) {
    const indexInPage = absoluteOffset - nextPage.offset;
    const selected = nextPage.candidates[indexInPage] || null;
    setNavigationRetry(null);
    setOutside(false);
    setPage(nextPage);
    setCandidate(selected);
    setActiveOffset(selected ? absoluteOffset : null);
    setDraftDecision(editableDecision(selected, modelId, nextPage));
    setDraftLabel(selected?.review?.decision === "relabel" ? selected.review.resolved_label || "" : "");
    // Reselecting the active row reuses the keyed image, so no new load event fires.
    if (selected?.record_id !== candidate?.record_id) setImageLoaded(false);
    const box = selected?.bbox;
    setImageError(nextPage.unit === "object" &&
      (!box || !validBoxAxis(box[0], box[2]) || !validBoxAxis(box[1], box[3])));
    setEvidence(null);
    setEvidenceError("");
    setSaveStatus("");
    setErrorAction(null);
    pendingOperation.current = null;
    if (selected && !document.activeElement?.closest(".cleanlab-filters")) {
      window.requestAnimationFrame(() => title.current?.focus({preventScroll: true}));
    }
    setEvidenceAttempt(value => value + 1);
  }

  async function loadOffset(absoluteOffset: number, nextFilters: Filters = filters, force = false) {
    const request = ++requestId.current;
    if (!force && page && nextFilters === filters && absoluteOffset >= page.offset
        && absoluteOffset < page.offset + page.candidates.length && !loading && !error) {
      installPage(page, absoluteOffset);
      return;
    }
    setLoading(true);
    setNavigationRetry(null);
    setCandidate(null);
    setActiveOffset(absoluteOffset);
    setError("");
    setErrorAction(null);
    setSaveStatus("");
    setImageLoaded(false);
    setImageError(false);
    try {
      const pageOffset = Math.floor(absoluteOffset / PAGE_SIZE) * PAGE_SIZE;
      const result = await api.cleanlabCandidates(runId, modelId, pageOffset, PAGE_SIZE, {
        ...nextFilters, ...ranking, ranking_id: page?.ranking_id ?? ranking.ranking_id,
      });
      if (request !== requestId.current) return;
      if (result.total === 0) {
        setPage(result);
        setActiveOffset(null);
        return;
      }
      const bounded = Math.max(0, Math.min(absoluteOffset, result.total - 1));
      if (bounded !== absoluteOffset) {
        setLoading(false);
        void loadOffset(bounded, nextFilters, true);
        return;
      }
      installPage(result, bounded);
    } catch (reason) {
      if (request === requestId.current) {
        setError(reason instanceof Error ? reason.message : t("Could not load review candidates.", "無法載入覆核候選。"));
        setErrorAction("load");
      }
    } finally {
      if (request === requestId.current) setLoading(false);
    }
  }

  useEffect(() => {
    if (initialized.current) return;
    initialized.current = true;
    let cancelled = false;
    const request = ++requestId.current;
    setLoading(true);
    api.cleanlabCandidates(runId, modelId, 0, PAGE_SIZE, {...filters, ...ranking}).then(async (firstPage) => {
      if (cancelled || request !== requestId.current) return;
      if (!firstPage.total) {
        setPage(firstPage);
        setCandidate(null);
        setActiveOffset(null);
        return;
      }
      const preferredOffset = startAtFirstUnreviewed
        ? firstPage.first_unreviewed_offset ?? 0
        : Math.max(0, Math.min(initialOffset, firstPage.total - 1));
      const pageOffset = Math.floor(preferredOffset / PAGE_SIZE) * PAGE_SIZE;
      const result = pageOffset === 0
        ? firstPage
        : await api.cleanlabCandidates(runId, modelId, pageOffset, PAGE_SIZE, {...filters, ...ranking, ranking_id: firstPage.ranking_id});
      if (!cancelled && request === requestId.current) installPage(result, preferredOffset);
    }).catch((reason) => {
      if (!cancelled && request === requestId.current) {
        setError(reason instanceof Error ? reason.message : t("Could not load review candidates.", "無法載入覆核候選。"));
        setErrorAction("load");
      }
    }).finally(() => {
      if (!cancelled && request === requestId.current) setLoading(false);
    });
    return () => {
      cancelled = true;
      requestId.current += 1;
    };
  }, [runId, modelId, modelRankingId, neighborSource, neighborRankingId, initialOffset, startAtFirstUnreviewed]);

  useEffect(() => {
    if (!candidate || !page) return;
    const controller = new AbortController();
    const targetId = candidate.record_id;
    setEvidence(null);
    setEvidenceError("");
    api.cleanlabEvidence(runId, targetId, modelId, page.snapshot_id, page.ranking_id, controller.signal, page.ranking_source)
      .then((result) => {
        if (controller.signal.aborted || result.record_id !== targetId ||
            result.snapshot_id !== page.snapshot_id || result.ranking_id !== page.ranking_id) return;
        if (result.record_revision !== candidate.record_revision) {
          // A second window changed this record since we fetched the page.
          // Reapply the filter against the server's latest decisions before editing.
          void loadOffset(activeOffset ?? 0, filters, true);
          return;
        }
        setEvidence(result);
      })
      .catch((reason) => {
        if (!controller.signal.aborted) setEvidenceError(reason instanceof Error ? reason.message : t("Evidence is unavailable.", "無法載入近鄰證據。"));
      });
    return () => controller.abort();
  }, [runId, modelId, candidate?.record_id, page?.snapshot_id, page?.ranking_id, evidenceAttempt]);

  const decisionBeforeEditing = editableDecision(candidate, modelId, page);
  const draftDirty = Boolean(candidate && (
    draftDecision !== decisionBeforeEditing
    || (draftDecision === "relabel" && draftLabel !== (candidate.review?.resolved_label || ""))
  ));

  useLayoutEffect(() => {
    onDirtyChange?.(draftDirty || selectedIds.size > 0, saving || batchBusy);
    return () => onDirtyChange?.(false, false);
  }, [draftDirty, saving, selectedIds.size, batchBusy, onDirtyChange]);

  function performNavigation(action: Navigation) {
    setPendingNavigation(null);
    if (action === "mode") return onSwitchMode();
    if (action === "list") {
      onReturnToList();
      return;
    }
    if (activeOffset === null || !page) return;
    const next = typeof action === "number" ? action : activeOffset + (action === "previous" ? -1 : outside ? 0 : 1);
    if (next >= 0 && next < page.total) void loadOffset(next);
  }

  function requestNavigation(action: Navigation) {
    if (saving || batchBusy) return;
    if (draftDirty || ((action === "list" || action === "mode") && selectedIds.size)) setPendingNavigation(action);
    else performNavigation(action);
  }

  function discardAndContinue() {
    const action = pendingNavigation;
    setDraftDecision(editableDecision(candidate, modelId, page));
    setDraftLabel(candidate?.review?.decision === "relabel" ? candidate.review.resolved_label || "" : "");
    if (action !== null) performNavigation(action);
  }

  async function saveDecision(advance = false) {
    if (navigationRetry || !candidate || !page || !draftDecision || !draftDirty || saving || batchBusy || imageError || !imageLoaded || !evidence) return false;
    if (draftDecision === "accept_suggestion" && candidate.consensus === "tie") {
      setError(t("A tied neighbor vote cannot be accepted directly.", "近鄰票數平手時不能直接接受建議。"));
      setErrorAction(null);
      return false;
    }
    if (draftDecision === "relabel" && (!draftLabel || draftLabel === candidate.own || !page.valid_labels.includes(draftLabel))) {
      setError(t("Choose a valid class different from the current label.", "請選擇有效且不同於目前類別的類別。"));
      setErrorAction(null);
      return false;
    }
    retryNext.current = advance;
    setSaving(true);
    setError("");
    setErrorAction(null);
    setSaveStatus(t("Saving decision…", "正在儲存決定…"));
    try {
      const intentKey = JSON.stringify([page.snapshot_id, candidate.record_id, candidate.record_revision, draftDecision, draftLabel]);
      if (!pendingOperation.current || pendingOperation.current.key !== intentKey) {
        pendingOperation.current = { key: intentKey, id: operationId() };
      }
      const input = {
        model_id: modelId,
        snapshot_id: page.snapshot_id,
        expected_revision: candidate.record_revision,
        operation_id: pendingOperation.current.id,
        decision: draftDecision,
        suggested_label: candidate.suggested,
        ranking_source: page.ranking_source,
        ranking_id: page.ranking_id,
        ...(draftDecision === "relabel" ? { label: draftLabel } : {}),
      };
      const result = await api.saveCleanlabReview(runId, candidate.record_id, input);
      const saved = {...candidate, review: result.review, record_revision: result.review.revision};
      setCandidate(saved);
      setPage({...page, candidates: page.candidates.map(row => row.record_id === saved.record_id ? saved : row)});
      pendingOperation.current = null;
      setDraftDecision(result.review.decision);
      setDraftLabel(result.review.decision === "relabel" ? result.review.resolved_label || "" : "");
      setSaveStatus(t("Decision saved.", "決定已儲存。"));
      setShowReviewHistory(false);
      if (selectedIds.has(saved.record_id)) {
        const remaining = new Map(selectedCandidates);
        remaining.delete(saved.record_id);
        setSelectedCandidates(remaining);
        setSelectedIds(new Set(remaining.keys()));
      }
      await refreshAfterSave(saved, advance);
      return true;
    } catch (reason) {
      setSaveStatus("");
      setError(reason instanceof Error ? reason.message : t("Could not save the decision. Retry without losing the draft.", "無法儲存決定。草稿已保留，請重試。"));
      const status = (reason as Error & { status?: number }).status;
      setErrorAction(status === 409 ? "reload" : status === undefined || status >= 500 ? "save" : null);
      return false;
    } finally {
      setSaving(false);
    }
  }

  async function retryLoad() {
    if (activeOffset !== null) {
      await loadOffset(activeOffset, filters, true);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const first = await api.cleanlabCandidates(runId, modelId, 0, PAGE_SIZE, {...filters, ...ranking});
      if (!first.total) {
        setPage(first);
        return;
      }
      const preferred = startAtFirstUnreviewed ? first.first_unreviewed_offset ?? 0 : initialOffset;
      await loadOffset(preferred, filters, true);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not load review candidates.", "無法載入覆核候選。"));
    } finally {
      setLoading(false);
    }
  }

  function applyFilters(next: Filters, discardSelection = false) {
    if (saving || batchBusy) return;
    if ((selectedIds.size || draftDirty) && !discardSelection) {
      setPendingFilters(next);
      return;
    }
    setFilters(next);
    setSelectedIds(new Set());
    setSelectedCandidates(new Map());
    setShowReviewHistory(false);
    void loadOffset(0, next, true);
  }

  useEffect(() => {
    if (initialHistory && page?.snapshot_id) void loadReviewHistory();
  }, [initialHistory, page?.snapshot_id]);

  async function loadReviewHistory(offset = 0, recordId?: string) {
    if (!page) return;
    const token = ++historyRequest.current;
    setShowReviewHistory(true);
    setHistoryError("");
    setRestoreRetry(null);
    setReviewHistory([]);
    try {
      const result = await api.cleanlabReviews(runId, page.snapshot_id, offset, PAGE_SIZE);
      if (token !== historyRequest.current) return;
      setReviewHistoryRows(result.items);
      setHistoryPage({total: result.total, offset});
      if (recordId) await showHistoryFor(recordId);
    } catch (reason) {
      if (token === historyRequest.current) setHistoryError(reason instanceof Error ? reason.message : t("Could not load review history.", "無法載入覆核紀錄。"));
    }
  }

  async function showHistoryFor(recordId: string) {
    if (!page) return;
    const token = ++historyRequest.current;
    setHistoryError("");
    setRestoreRetry(null);
    setReviewHistory([]);
    setShowReviewHistory(true);
    try {
      const result = await api.cleanlabReviewHistory(runId, recordId, page.snapshot_id);
      if (token === historyRequest.current) setReviewHistory(result.history);
    } catch (reason) {
      if (token === historyRequest.current) setHistoryError(reason instanceof Error ? reason.message : t("Could not load revision history.", "無法載入版本紀錄。"));
    }
  }

  async function restoreRevision(request: RestoreRequest) {
    if (!page || saving || draftDirty || batchBusy) return;
    setSaving(true);
    setHistoryError("");
    try {
      await api.restoreCleanlabReview(runId, request.recordId, request.input);
      setRestoreRetry(null);
      await loadOffset(activeOffset ?? 0, filters, true);
      await loadReviewHistory(0, request.recordId);
    } catch (reason) {
      setRestoreRetry((reason as {status?: number}).status === 409 ? null : request);
      setHistoryError(reason instanceof Error ? reason.message : t("Could not restore this decision.", "無法復原這筆決定。"));
    } finally {
      setSaving(false);
    }
  }

  async function refreshAfterSave(saved: CleanLabCandidate, advance: boolean) {
    if (!page) return;
    const nextFilters: Filters = advance ? {...filters, status: "unreviewed"} : filters;
    const query = {...nextFilters, ...ranking, ranking_id: page.ranking_id, after_rank: advance ? saved.rank : undefined,
      anchor_rank: saved.rank};
    setError("");
    setNavigationRetry(null);
    setSaving(true);
    try {
      let result = await api.cleanlabCandidates(runId, modelId, advance ? 0 : page.offset, PAGE_SIZE, query);
      const next = advance ? result.next_unreviewed_offset : null;
      const anchor = result.anchor_offset ?? activeOffset ?? 0;
      const target = next ?? Math.max(0, Math.min(anchor, result.total - 1));
      const start = Math.floor(target / PAGE_SIZE) * PAGE_SIZE;
      if (start !== result.offset) result = await api.cleanlabCandidates(runId, modelId, start, PAGE_SIZE, query);
      setFilters(nextFilters);
      if (next !== null) {
        installPage(result, next);
        setSaveStatus(t("Decision saved.", "決定已儲存。"));
      } else {
        const retained = result.candidates.findIndex(row => row.record_id === saved.record_id);
        setPage(result);
        setOutside(retained < 0);
        setActiveOffset(retained < 0 ? anchor : result.offset + retained);
        if (retained >= 0) setCandidate(result.candidates[retained]);
        setSaveStatus(advance ? t("No more unreviewed candidates.", "沒有其他未覆核候選。") : t("Decision saved.", "決定已儲存。"));
        position.current?.focus({preventScroll: true});
      }
    } catch (reason) {
      setError(t("Decision saved. Could not refresh the list.", "決定已儲存，但無法更新清單。") + " " +
        (reason instanceof Error ? reason.message : ""));
      setErrorAction(null);
      setNavigationRetry(() => () => refreshAfterSave(saved, advance));
    } finally {
      setSaving(false);
    }
  }

  async function createBatchPreview() {
    if (!page || selectedIds.size === 0 || selectedIds.size > 100 || batchBusy || saving || draftDirty) return;
    setBatchBusy(true);
    setBatchError("");
    try {
      const selected = [...selectedCandidates.values()];
      const input = {
        snapshot_id: page.snapshot_id, model_id: modelId,
        ranking_source: page.ranking_source, ranking_id: page.ranking_id,
        decision: batchDecision,
        ...(batchDecision === "relabel" ? { label: batchLabel } : {}),
        items: selected.map((item) => ({ record_id: item.record_id,
          expected_revision: item.record_revision, suggested_label: item.suggested })),
      };
      const result = await api.cleanlabBatchPreview(runId, input);
      setBatchPreview(result);
      batchOperation.current = { key: JSON.stringify(input), id: operationId() };
    } catch (reason) {
      setBatchError(reason instanceof Error ? reason.message : t("Could not prepare the batch.", "無法預覽批次決定。"));
    } finally {
      setBatchBusy(false);
    }
  }

  async function commitBatch() {
    if (!page || !batchPreview || !batchPreview.can_commit || batchBusy) return;
    setBatchBusy(true);
    setBatchError("");
    const selected = [...selectedCandidates.values()];
    const input = {
      snapshot_id: page.snapshot_id, model_id: modelId,
      ranking_source: page.ranking_source, ranking_id: page.ranking_id,
      decision: batchDecision,
      ...(batchDecision === "relabel" ? { label: batchLabel } : {}),
      items: selected.map((item) => ({ record_id: item.record_id,
        expected_revision: item.record_revision, suggested_label: item.suggested })),
      preview_id: batchPreview.preview_id,
      operation_id: batchOperation.current?.id || operationId(),
    };
    try {
      await api.cleanlabBatchCommit(runId, input);
      setSelectedIds(new Set());
      setSelectedCandidates(new Map());
      setShowBatchDialog(false);
      setBatchPreview(null);
      batchOperation.current = null;
      await loadOffset(activeOffset ?? 0, filters, true);
    } catch (reason) {
      setBatchError(reason instanceof Error ? reason.message : t("The batch was not saved. Review the preview and retry.", "批次尚未儲存。請檢查預覽後重試。"));
    } finally {
      setBatchBusy(false);
    }
  }

  function handleWorkspaceKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (event.defaultPrevented || event.repeat || event.nativeEvent.isComposing || event.altKey) return;
    const target = event.target as HTMLElement;
    if (saving || loading || batchBusy || pendingNavigation !== null || pendingFilters || showBatchDialog ||
        target.closest("dialog, [role=dialog], [role=alertdialog]") || target.isContentEditable ||
        ["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(target.tagName)) return;
    if ((event.metaKey || event.ctrlKey) && event.key !== "Enter") return;
    if (event.key === "[") { event.preventDefault(); requestNavigation("previous"); }
    else if (event.key === "]") { event.preventDefault(); requestNavigation("next"); }
    else if (["1", "2", "3", "4", "5"].includes(event.key)) {
      const decisions: CleanLabDecision[] = ["accept_suggestion", "keep_original", "relabel", "defer", "exclude"];
      const decision = decisions[Number(event.key) - 1];
      if (evidence && !imageError && (decision !== "accept_suggestion" || candidate?.consensus !== "tie")) {
        event.preventDefault(); setDraftDecision(decision);
      }
    } else if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault(); void saveDecision(event.shiftKey);
    } else if (event.key === "?") { event.preventDefault(); setKeyboardHelp((value) => !value); }
  }

  const currentNumber = activeOffset === null ? 0 : activeOffset + 1;
  const lastSaved = candidate?.review;

  return (
    <section className="cleanlab-workspace" data-testid="cleanlab-workspace" data-dirty={draftDirty || saving || undefined} aria-labelledby="cleanlab-title" onKeyDown={handleWorkspaceKeyDown}>
      <header className="cleanlab-header">
        <div>
          <div className="eyebrow">{t("VISUALIZE · LABEL REVIEW", "資料探索 · 標籤覆核")}</div>
          <h2 id="cleanlab-title" ref={title} tabIndex={-1}>{t("CleanLab label review", "CleanLab 標籤覆核")}</h2>
          <p>{t("Review each candidate against its source image and save a decision.", "對照來源原圖逐筆檢查候選並儲存決定。")}</p>
        </div>
        <div className="cleanlab-header-actions">
          <button type="button" className="workspace-secondary" onClick={() => void loadReviewHistory()} disabled={!page || saving}>
            {t("Review history", "覆核紀錄")}
          </button>
          <CleanLabExportPanel runId={runId} draft={draftDirty} disabled={saving || batchBusy} />
          <button type="button" className="secondary-action" onClick={() => requestNavigation("mode")} disabled={saving || batchBusy}>
            {modelRankingId ? t("Neighbors", "近鄰") : t("Local model assistance", "本機模型輔助")}
          </button>
          <button type="button" className="secondary-action" onClick={() => requestNavigation("list")} disabled={saving || batchBusy}>
            {t("Return to suspected labels", "返回疑似標錯清單")}
          </button>
        </div>
      </header>

      {page && <>
        <section className="cleanlab-progress" aria-label={t("Review progress", "覆核進度")}>
          <div><strong>{t("Review progress", "覆核進度")}</strong>
            <span>{page.counts.accept_suggestion + page.counts.keep_original + page.counts.relabel + page.counts.exclude} / {page.ranking_total}</span>
          </div>
          <progress max={Math.max(1, page.ranking_total)}
            value={page.counts.accept_suggestion + page.counts.keep_original + page.counts.relabel + page.counts.exclude} />
          <div className="cleanlab-counts">
            <button type="button" aria-pressed={filters.status === "unreviewed"} onClick={() => applyFilters({...filters, status: "unreviewed"})}>{t("Unreviewed", "未覆核")} {page.counts.unreviewed}</button>
            <button type="button" aria-pressed={filters.status === "defer"} onClick={() => applyFilters({...filters, status: "defer"})}>{t("Deferred", "留待")} {page.counts.defer}</button>
            <span>{t("Decided", "已定案")} {page.counts.accept_suggestion + page.counts.keep_original + page.counts.relabel + page.counts.exclude}</span>
            <span>{t("All ranked", "排名總數")} {page.ranking_total}</span>
            {page.ranking_total > 0 && !page.counts.unreviewed && <strong>{page.counts.defer
              ? t(`${page.counts.defer} awaiting review`, `尚有 ${page.counts.defer} 筆留待覆核`)
              : t("All decisions complete", "已全部定案")}</strong>}
          </div>
        </section>

        <section className="cleanlab-filters" aria-label={t("Candidate filters", "候選篩選")}>
          <label>{t("Status", "狀態")}
            <select aria-label={t("Status", "狀態")} value={filters.status}
              onChange={(event) => applyFilters({ ...filters, status: event.target.value as Filters["status"] })}>
              <option value="">{t("All statuses", "所有狀態")}</option>
              {(["unreviewed", "accept_suggestion", "keep_original", "relabel", "defer", "exclude"] as CleanLabStatus[]).map((status) => <option value={status} key={status}>{decisionText(status === "unreviewed" ? null : status, t)}</option>)}
            </select>
          </label>
          <label>{t("Current label", "目前類別")}
            <select aria-label={t("Filter current label", "篩選目前類別")} value={filters.own}
              onChange={(event) => applyFilters({ ...filters, own: event.target.value })}>
              <option value="">{t("All classes", "所有類別")}</option>
              {(page.valid_labels.length ? page.valid_labels : page.classes).map((label) => <option key={label} value={label}>{label}</option>)}
            </select>
          </label>
          <label>{t("Suggested label", "建議類別")}
            <select aria-label={t("Filter suggested label", "篩選建議類別")} value={filters.suggested}
              onChange={(event) => applyFilters({ ...filters, suggested: event.target.value })}>
              <option value="">{t("All classes", "所有類別")}</option>
              {page.classes.map((label) => <option key={label} value={label}>{label}</option>)}
            </select>
          </label>
          <label>{t("Filename search", "檔名搜尋")}
            <input aria-label={t("Filename search", "檔名搜尋")} value={filters.q}
              onChange={(event) => applyFilters({ ...filters, q: event.target.value })} />
          </label>
          <div className="cleanlab-filter-total">{t(`${page.total} results`, `共 ${page.total} 筆`)}
            <button type="button" className="workspace-secondary" onClick={() => applyFilters({status:"", own:"", suggested:"", q:""})}>
              {t("Clear filters", "清除篩選")}</button>
          </div>
        </section>

        <details className="cleanlab-candidate-list" open>
          <summary>{t("Candidate list", "候選清單")} · {page.total}</summary>
          {page.candidates.length === 0 ? <p>{t("No candidates match these filters.", "沒有符合條件的候選。")}</p> : <div className="cleanlab-candidate-rows">
            {page.candidates.map((item, index) => <div className={`cleanlab-candidate-row${candidate?.record_id === item.record_id ? " is-active" : ""}`} key={item.record_id}>
              {item.review === null && <input type="checkbox" aria-label={t(`Select ${item.filename}`, `選取 ${item.filename}`)}
                disabled={saving || batchBusy || loading} checked={selectedIds.has(item.record_id)} onChange={(event) => {
                  const nextIds = new Set(selectedIds);
                  const nextCandidates = new Map(selectedCandidates);
                  if (event.target.checked) { nextIds.add(item.record_id); nextCandidates.set(item.record_id, item); }
                  else { nextIds.delete(item.record_id); nextCandidates.delete(item.record_id); }
                  setSelectedIds(nextIds); setSelectedCandidates(nextCandidates);
                }} />}
              <button type="button" disabled={saving || batchBusy || loading} className="cleanlab-candidate-open" aria-current={candidate?.record_id === item.record_id ? "true" : undefined}
                onClick={() => requestNavigation(page.offset + index)}>
                <strong>#{item.rank} · {item.filename}{item.obj_index !== null && ` · ${t("object", "物件")} ${item.obj_index + 1}`}</strong><span>{item.own} → {item.suggested}</span>
                <small>{"is_priority" in item && item.is_priority && <strong>{t("Priority", "優先")} · </strong>}{decisionText(item.review?.decision, t)} · {"label_quality" in item
                  ? `${t("Quality", "品質")} ${item.label_quality.toFixed(2)}` : consensusText(item.consensus, t)}</small>
              </button>
            </div>)}
          </div>}
          {page.total > PAGE_SIZE && <div className="cleanlab-list-pagination">
            <button type="button" className="workspace-secondary" disabled={saving || batchBusy || loading || page.offset === 0}
              onClick={() => requestNavigation(Math.max(0, page.offset - PAGE_SIZE))}>{t("Previous page", "上一頁")}</button>
            <span>{page.offset + 1}–{Math.min(page.offset + page.candidates.length, page.total)} / {page.total}</span>
            <button type="button" className="workspace-secondary" disabled={saving || batchBusy || loading || page.offset + PAGE_SIZE >= page.total}
              onClick={() => requestNavigation(page.offset + PAGE_SIZE)}>{t("Next page", "下一頁")}</button>
          </div>}
          <div className="cleanlab-batch-controls">
            <span>{t(`${selectedIds.size} selected`, `已選 ${selectedIds.size} 筆`)}</span>
            {selectedIds.size > 100 && <span role="alert">{t("Select at most 100 records per batch.", "每批最多可選 100 筆。")}</span>}
            <button type="button" className="workspace-secondary" onClick={() => {
              const eligible = page.candidates.filter((item) => item.review === null);
              const nextIds = new Set(selectedIds); const nextCandidates = new Map(selectedCandidates);
              eligible.forEach((item) => { nextIds.add(item.record_id); nextCandidates.set(item.record_id, item); });
              setSelectedIds(nextIds); setSelectedCandidates(nextCandidates);
            }}>{t("Select page", "全選本頁未覆核")}</button>
            <button type="button" className="workspace-secondary" disabled={!selectedIds.size} onClick={() => {
              setSelectedIds(new Set()); setSelectedCandidates(new Map());
            }}>{t("Clear selection", "清除選取")}</button>
            <button type="button" className="primary-action" disabled={!selectedIds.size || selectedIds.size > 100 || batchBusy || saving || draftDirty}
              onClick={() => { setBatchPreview(null); setBatchError(""); setShowBatchDialog(true); }}>
              {t("Batch review", "批次覆核")}
            </button>
          </div>
        </details>
      </>}

      {showReviewHistory && <section className="cleanlab-history-panel" aria-label={t("Review history", "覆核紀錄")}>
        <header><h3>{t("Saved review history", "已儲存的覆核紀錄")}</h3>
          <button type="button" className="workspace-secondary" onClick={() => setShowReviewHistory(false)}>{t("Close", "關閉")}</button></header>
        {historyError && <p role="alert">{historyError}
          {restoreRetry ? <button type="button" onClick={() => void restoreRevision(restoreRetry)} disabled={saving}>{t("Retry restore", "重試復原")}</button>
            : <button type="button" onClick={() => void loadReviewHistory()}>{t("Reload history", "重新讀取紀錄")}</button>}</p>}
        {historyPage.total > PAGE_SIZE && <div className="cleanlab-list-pagination">
          <button type="button" disabled={!historyPage.offset || saving} onClick={() => void loadReviewHistory(historyPage.offset - PAGE_SIZE)}>{t("Earlier page", "上一頁紀錄")}</button>
          <span>{historyPage.offset + 1}–{historyPage.offset + reviewHistoryRows.length} / {historyPage.total}</span>
          <button type="button" disabled={historyPage.offset + PAGE_SIZE >= historyPage.total || saving} onClick={() => void loadReviewHistory(historyPage.offset + PAGE_SIZE)}>{t("More history", "更多紀錄")}</button>
        </div>}
        {reviewHistoryRows.length === 0 ? <p>{t("There are no saved decisions yet.", "目前沒有已儲存的決定。")}</p> : <ul>
          {reviewHistoryRows.map((row) => <li key={row.record_id}>
            <button type="button" className="workspace-secondary" onClick={() => void showHistoryFor(row.record_id)}>
              #{row.record_revision} · {row.filename}{row.obj_index !== null ? ` · ${t("object", "物件")} ${row.obj_index + 1}` : ""}
              {row.review ? ` · ${decisionText(row.review.decision, t)}` : ` · ${t("Restored to unreviewed", "已復原為未覆核")}`}
            </button>
          </li>)}
        </ul>}
        {reviewHistory.length > 0 && <ol className="cleanlab-history-versions">
          {reviewHistory.map((item) => <li key={item.revision}>
            <div><strong>v{item.revision} · {item.action} · {decisionText(item.decision, t)}</strong>
              <div>{item.original_label} → {item.resolved_label ?? "—"} · {t("Suggested", "當時建議")} {item.suggested_label || "—"}</div>
              {item.decision && <SavedEvidence review={item} />}
              <small>{item.model_id} · {item.ranking_source} · {item.updated_at || "—"} {item.batch_id && ` · ${t("Batch", "批次")} ${item.batch_id}`}</small>
            </div>
            {item.can_restore && item.record_id && page && <button type="button" className="workspace-secondary"
              disabled={saving || batchBusy || draftDirty} onClick={() => {
                if (item.record_id && window.confirm(t(`Restore revision ${item.revision} as a new decision?`, `確定將版本 ${item.revision} 復原為新決定？`))) {
                  void restoreRevision({recordId: item.record_id, input: {
                    snapshot_id: page.snapshot_id, expected_revision: reviewHistory[0].revision,
                    target_revision: item.revision, operation_id: operationId(),
                  }});
                }
              }}>{t("Restore", "復原")}</button>}
          </li>)}
        </ol>}
      </section>}

      {pendingFilters && <div className="cleanlab-guard-backdrop">
        <section className="cleanlab-guard" role="alertdialog" aria-modal="true" aria-labelledby="cleanlab-filter-guard-title">
          <h3 id="cleanlab-filter-guard-title">{t("Clear selected records?", "清除已選紀錄？")}</h3>
          <p>{t("Changing filters clears the batch selection and any unsaved draft. Continue reviewing or discard the selection.", "變更篩選條件會清除批次選取與尚未儲存的草稿。你可以繼續，或捨棄選取後套用篩選。")}</p>
          <div>
            <button type="button" className="workspace-secondary" autoFocus onClick={() => setPendingFilters(null)}>{t("Continue", "繼續")}</button>
            <button type="button" className="primary-action" onClick={() => {
              const next = pendingFilters; setPendingFilters(null); applyFilters(next, true);
            }}>{t("Clear selection and apply", "清除並套用")}</button>
          </div>
        </section>
      </div>}

      {showBatchDialog && <div className="cleanlab-guard-backdrop">
        <section className="cleanlab-batch-dialog" role="dialog" aria-modal="true" aria-labelledby="cleanlab-batch-title">
          <h3 id="cleanlab-batch-title">{t("Batch review preview", "批次覆核預覽")}</h3>
          <p>{t(`${selectedIds.size} selected records`, `已選 ${selectedIds.size} 筆`)} · {page?.unit === "object" ? t("objects", "物件") : t("images", "影像")}</p>
          {!batchPreview && <>
            <label>{t("Decision", "決定")}
              <select autoFocus disabled={batchBusy} value={batchDecision} onChange={(event) => setBatchDecision(event.target.value as CleanLabDecision)}>
                {page?.ranking_source !== "oof" && <option value="accept_suggestion">{t("Accept each suggestion", "接受各筆建議")}</option>}
                <option value="keep_original">{t("Keep original label", "保留原標籤")}</option>
                <option value="relabel">{t("Relabel to one class", "統一改標")}</option>
                <option value="defer">{t("Defer for review", "留待覆核")}</option>
                <option value="exclude">{t("Exclude", "排除")}</option>
              </select>
            </label>
            {batchDecision === "relabel" && <label>{t("Target class", "目標類別")}
              <select disabled={batchBusy} value={batchLabel} onChange={(event) => setBatchLabel(event.target.value)}>
                <option value="">{t("Choose a class", "選擇類別")}</option>
                {(page?.valid_labels || []).map((label) => <option value={label} key={label}>{label}</option>)}
              </select>
            </label>}
            <button type="button" className="primary-action" disabled={batchBusy || (batchDecision === "relabel" && !batchLabel)}
              onClick={() => void createBatchPreview()}>{batchBusy ? t("Preparing…", "正在準備…") : t("Preview batch", "預覽批次")}</button>
          </>}
          {batchPreview && <>
            <strong>{decisionText(batchPreview.decision, t)} · {batchPreview.unit === "object" ? t("objects", "物件") : t("images", "影像")}</strong>
            <p role="status">{batchPreview.can_commit ? t("All selected records are eligible.", "所有已選紀錄都可提交。") : t("Some records are blocked. Nothing will be skipped automatically.", "部分紀錄無法提交，系統不會自動略過。")}</p>
            <div className="cleanlab-batch-preview-list">{batchPreview.items.map((item) => <div key={item.record_id}>
              <strong>{item.filename}{item.obj_index !== null ? ` · ${item.obj_index + 1}` : ""}</strong>
              <span>{item.before_label} → {item.resolved_label ?? decisionText(item.decision, t)}</span>
              {item.blocker && <small role="alert">{item.blocker}</small>}
            </div>)}</div>
            {batchPreview.blockers.length > 0 && <ul>{batchPreview.blockers.map((item) => <li key={item.record_id}>{item.record_id.slice(0, 8)} · {item.reason}</li>)}</ul>}
            <button type="button" className="primary-action" disabled={!batchPreview.can_commit || batchBusy}
              onClick={() => void commitBatch()}>{batchBusy ? t("Saving batch…", "正在儲存批次…") : t("Confirm batch", "確認批次")}</button>
          </>}
          {batchError && <p role="alert">{batchError}</p>}
          <div className="cleanlab-batch-dialog-actions">
            {batchPreview && <button type="button" disabled={batchBusy} className="workspace-secondary" onClick={() => { setBatchPreview(null); setBatchError(""); }}>{t("Edit preview", "修改預覽")}</button>}
            <button type="button" className="workspace-secondary" disabled={batchBusy} onClick={() => { setShowBatchDialog(false); setBatchPreview(null); batchOperation.current = null; }}>{t("Cancel", "取消")}</button>
          </div>
        </section>
      </div>}

      {(loading || error || saveStatus) && <div className="cleanlab-status" role={error ? "alert" : "status"}>
        {loading ? t("Loading candidate…", "正在載入候選…") : error || saveStatus}
        {error && navigationRetry && <button type="button" className="workspace-secondary" disabled={saving}
          onClick={() => void navigationRetry()}>{t("Retry navigation", "重試導覽")}</button>}
        {error && !loading && errorAction && <button type="button" className="workspace-secondary"
          onClick={() => errorAction === "save" ? void saveDecision(retryNext.current) : void retryLoad()}>
          {errorAction === "save" ? t("Retry save", "重試儲存") : errorAction === "reload" ? t("Reload current decision", "重新讀取目前決定") : t("Retry", "重試")}
        </button>}
      </div>}

      {!loading && !error && !candidate && page?.total === 0 && <p className="label-quality-notice" data-testid="cleanlab-empty">
        {t("There are no suspected label candidates to review.", "目前沒有疑似標錯候選可覆核。")}
      </p>}

      {candidate && page && activeOffset !== null && <>
        <div className="cleanlab-position" data-testid="cleanlab-position" ref={position} tabIndex={-1}>
          <span>{outside ? t(`This record no longer matches the filter · rank #${candidate.rank}`, `此筆已不符合篩選 · 原排名 #${candidate.rank}`) : t(`Result ${currentNumber} of ${page.total} · rank #${candidate.rank}`, `篩選結果 ${currentNumber} / ${page.total} · 原排名 #${candidate.rank}`)}</span>
          {"is_priority" in candidate && <strong data-testid="cleanlab-priority-tier">
            {candidate.is_priority ? t("Priority", "優先覆核") : t("Standard", "一般覆核")}
          </strong>}
          <span>{candidate.filename}{candidate.obj_index !== null ? ` · ${t("object", "物件")} ${candidate.obj_index + 1}` : ""}</span>
          <span className={`cleanlab-review-state${lastSaved?.decision === "defer" ? " is-deferred" : lastSaved ? " is-reviewed" : ""}`} data-testid="cleanlab-review-state">
            {lastSaved ? decisionText(lastSaved.decision, t) : t("Not reviewed", "未覆核")}
          </span>
        </div>

        <div className="cleanlab-review-grid">
          <figure className="cleanlab-source-panel">
            <figcaption>{t("Source image", "來源原圖")} · {candidate.filename}</figcaption>
            <div className="cleanlab-image-viewport">
              {imageError ? <p role="alert">{t("The source image or target box is unavailable. Retry or open another candidate.", "無法讀取來源原圖或目標框。請重試或開啟其他候選。")}
                <button type="button" className="workspace-secondary" onClick={() => { setImageError(false); setImageLoaded(false); }}> {t("Retry image", "重試原圖")}</button>
              </p> : <div className="cleanlab-image-art">
                <img key={candidate.record_id} src={api.runImageUrl(runId, candidate.index)} alt={candidate.filename}
                  onLoad={() => { setImageError(false); setImageLoaded(true); }}
                  onError={() => { setImageLoaded(false); setImageError(true); }} />
                {candidate.bbox && <svg data-testid="cleanlab-target-box" aria-label={t("Target object bounding box", "目標物件框")} viewBox="0 0 1 1" preserveAspectRatio="none">
                  <rect x={candidate.bbox[0] - candidate.bbox[2] / 2} y={candidate.bbox[1] - candidate.bbox[3] / 2}
                    width={candidate.bbox[2]} height={candidate.bbox[3]} />
                </svg>}
              </div>}
            </div>
            {candidate.bbox && <small>{t("The box marks only this candidate. Resize the window or open the full-size image to inspect alignment.", "框線只標示目前候選。調整視窗或放大原圖檢查對齊。")}</small>}
            <SourceImagePreview src={api.runImageUrl(runId, candidate.index)} filename={candidate.filename} box={candidate.bbox} />
            {page.unit === "object" && candidate.bbox && <div className="cleanlab-crop">
              <span>{t("Target crop", "目標物件裁切")}</span>
              <img data-testid="cleanlab-crop" src={api.runObjectCropUrl(runId, candidate.index)} alt={t("Target crop", "目標物件裁切")} />
            </div>}
          </figure>

          <section className="cleanlab-decision-panel" aria-label={t("Review decision", "覆核決定")}>
            <div className="cleanlab-label-pair">
              <div><span>{t("Current label", "目前類別")}</span><strong data-testid="cleanlab-current-label">{candidate.own}</strong></div>
              <div><span>{t("Suggested class", "建議類別")}</span><strong data-testid="cleanlab-suggested-label">{candidate.suggested}</strong></div>
            </div>
            {"label_quality" in candidate ? <div className="cleanlab-model-scores" data-testid="model-scores">
              <strong>{t("Original label quality", "原標籤品質")} {candidate.label_quality.toFixed(2)}</strong>
              <span>{t(`Suggested ${candidate.suggested}, model score ${candidate.suggested_score.toFixed(2)}`,
                `建議 ${candidate.suggested}，模型分數 ${candidate.suggested_score.toFixed(2)}`)}</span>
              <small>{t("Lower scores indicate weaker support for the original label. Use this for ranking only. It is not the probability of an error.",
                "分數越低，模型對原標籤的支持越弱。僅供排序參考，並非標錯機率。")}</small>
            </div> : <>
              {candidate.model_votes && <PriorityVotes votes={candidate.model_votes} />}
              <p className="cleanlab-neighbor-ratio">{t("Neighbor share", "近鄰比例")} · {candidate.suggested} {(candidate.suggested_frac * 100).toFixed(0)}% · {candidate.own} {(candidate.own_frac * 100).toFixed(0)}% · {consensusText(candidate.consensus, t)}</p>
              {candidate.consensus !== "majority" && <p className="cleanlab-warning">{candidate.consensus === "tie"
                ? t("Votes are tied. Use Relabel to choose a class.", "近鄰平票，請使用改標明確選擇類別。")
                : t("No class has a majority. Check the examples before deciding.", "近鄰票數未過半，請比對範例再決定。")}</p>}
            </>}
            {!page.valid_labels.length && <p className="cleanlab-warning">{t("Check the source class names and IDs before relabeling.", "類別表或編號不一致，請修正後再改標。")}</p>}

            {lastSaved && <p className="cleanlab-saved-decision" data-testid="cleanlab-saved-decision">
              {t("Saved decision", "已儲存決定")}: <strong>{decisionText(lastSaved.decision, t)}</strong>
              {lastSaved.resolved_label ? ` · ${lastSaved.resolved_label}` : ""}
              <SavedEvidence review={lastSaved} />
              {lastSaved.model_id !== modelId || lastSaved.suggested_label !== candidate.suggested
                || lastSaved.ranking_source !== page.ranking_source || lastSaved.ranking_id !== page.ranking_id
                ? <small>{t(`Saved under ${lastSaved.model_id}: ${lastSaved.suggested_label} was suggested`, `儲存時模型 ${lastSaved.model_id} 的建議類別為 ${lastSaved.suggested_label}`)}</small>
                : null}
            </p>}

            <fieldset className="cleanlab-decisions" disabled={saving || imageError || !evidence || Boolean(navigationRetry)}>
              <legend>{t("Choose a decision", "選擇覆核決定")}</legend>
              {([
                ["accept_suggestion", t("Accept suggestion", "接受建議")],
                ["keep_original", t("Keep original label", "保留原標籤")],
                ["relabel", t("Relabel", "改標")],
                ["defer", t("Defer for review", "留待覆核")],
                ["exclude", t("Exclude", "排除")],
              ] as Array<[CleanLabDecision, string]>).map(([value, label]) => <label key={value}>
                <input type="radio" name="cleanlab-decision" value={value} checked={draftDecision === value}
                  disabled={(value === "accept_suggestion" && candidate.consensus === "tie") || (value === "relabel" && !page.valid_labels.length)}
                  onChange={() => setDraftDecision(value)} />
                <span>{label}</span>
              </label>)}
            </fieldset>
            {draftDecision === "relabel" && <label className="cleanlab-relabel-label">
              {t("New class", "新類別")}
              <select size={Math.max(2, Math.min(5, page.valid_labels.length))} aria-label={t("New class", "新類別")} value={draftLabel} disabled={saving || imageError || !evidence || Boolean(navigationRetry)}
                onChange={(event) => setDraftLabel(event.target.value)}>
                <option value="">{t("Choose a class", "選擇類別")}</option>
                {page.valid_labels.filter((label) => label !== candidate.own).map((label) => <option value={label} key={label}>{label}</option>)}
              </select>
            </label>}
            <div className="cleanlab-save-actions">
              <button type="button" className="primary-action" data-testid="cleanlab-save"
                disabled={Boolean(navigationRetry) || !draftDecision || !draftDirty || saving || imageError || !imageLoaded || !evidence || (draftDecision === "relabel" && !draftLabel)}
                onClick={() => void saveDecision()}>{saving ? t("Saving…", "儲存中…") : t("Save decision", "儲存決定")}</button>
              <button type="button" className="workspace-secondary" disabled={Boolean(navigationRetry) || !draftDecision || !draftDirty || saving || imageError || !imageLoaded || !evidence || (draftDecision === "relabel" && !draftLabel)}
                onClick={() => void saveDecision(true)}>{t("Save and next unreviewed", "儲存並前往下一筆未覆核")}</button>
              <button type="button" className="workspace-secondary" onClick={() => setKeyboardHelp((value) => !value)}>{t("Keyboard shortcuts", "鍵盤快捷鍵")}</button>
            </div>
          </section>
          <CleanLabEvidencePanel key={candidate.record_id} runId={runId} evidence={evidence} error={evidenceError}
            retry={() => setEvidenceAttempt(value => value + 1)} />
        </div>

        <nav className="cleanlab-navigation" aria-label={t("Candidate navigation", "候選導覽")}>
          <button type="button" className="workspace-secondary" disabled={activeOffset <= 0 || saving}
            onClick={() => requestNavigation("previous")}>{t("Previous", "上一筆")}</button>
          <span>{outside ? "—" : currentNumber} / {page.total}</span>
          <button type="button" className="workspace-secondary" disabled={activeOffset >= page.total - (outside ? 0 : 1) || saving}
            onClick={() => requestNavigation("next")}>{t("Next", "下一筆")}</button>
        </nav>
        <div className="cleanlab-jump-controls">
          <label>{t("Jump to result", "跳至結果")}
            <input type="number" min={1} max={page.total} value={jumpTarget}
              onChange={(event) => setJumpTarget(event.target.value)} />
          </label>
          <button type="button" className="workspace-secondary" disabled={saving || !Number.isInteger(Number(jumpTarget)) || Number(jumpTarget) < 1 || Number(jumpTarget) > page.total}
            onClick={() => { const target = Number(jumpTarget); if (target >= 1 && target <= page.total) requestNavigation(target - 1); }}>
            {t("Go", "前往")}
          </button>
          <button type="button" className="workspace-secondary" onClick={() => void loadReviewHistory(0, candidate.record_id)}>{t("History for this record", "查看此筆歷史")}</button>
        </div>
        {keyboardHelp && <p className="cleanlab-keyboard-help" role="status">
          {t("1–5 choose a decision · [ / ] move · Ctrl/Cmd+Enter saves · Shift+Ctrl/Cmd+Enter saves and opens the next unreviewed candidate · ? toggles this help.",
            "1–5 選擇決定 · [ / ] 切換候選 · Ctrl/Cmd+Enter 儲存 · Shift+Ctrl/Cmd+Enter 儲存並前往下一筆未覆核 · ? 顯示或關閉說明。")}
        </p>}
      </>}

      {pendingNavigation !== null && <div className="cleanlab-guard-backdrop">
        <section className="cleanlab-guard" role="alertdialog" aria-modal="true" aria-labelledby="cleanlab-guard-title">
          <h3 id="cleanlab-guard-title">{t("Unsaved decision", "決定尚未儲存")}</h3>
          <p>{(pendingNavigation === "list" || pendingNavigation === "mode") && selectedIds.size
            ? t("Leaving clears the selection and any unsaved draft.", "離開將清除批次選取與尚未儲存的草稿。")
            : t("Keep reviewing this candidate or discard the draft before leaving.", "你可以繼續覆核，或捨棄草稿後離開。")}</p>
          <div>
            <button type="button" className="workspace-secondary" autoFocus onClick={() => { setPendingNavigation(null); position.current?.focus(); }}>{t("Continue reviewing", "繼續覆核")}</button>
            <button type="button" className="primary-action" onClick={discardAndContinue}>{t("Discard draft", "捨棄草稿")}</button>
          </div>
        </section>
      </div>}
    </section>
  );
}

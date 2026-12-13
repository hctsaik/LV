import { useEffect, useRef, useState } from "react";
import { useUiLanguage } from "./UiLanguage";
import {
  api,
  type CleanLabCandidate,
  type CleanLabCandidatePage,
  type CleanLabDecision,
} from "./api";
import SourceImagePreview from "./SourceImagePreview";
import "./cleanlabWorkspace.css";

type Props = {
  runId: string;
  modelId: string;
  initialOffset?: number;
  startAtFirstUnreviewed?: boolean;
  onReturnToList: () => void;
};

type Navigation = "previous" | "next" | "list";
const PAGE_SIZE = 30;

function operationId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") return crypto.randomUUID();
  return `${Date.now().toString(16)}-${Math.random().toString(16).slice(2)}-${Math.random().toString(16).slice(2)}`;
}

function decisionText(decision: CleanLabDecision | null | undefined, t: (en: string, zh: string) => string) {
  if (decision === "accept_suggestion") return t("Accepted suggestion", "接受建議");
  if (decision === "keep_original") return t("Kept original label", "保留原標籤");
  if (decision === "relabel") return t("Relabeled", "改標");
  if (decision === "defer") return t("Deferred for review", "留待覆核");
  return t("Not reviewed", "未覆核");
}

export default function CleanLabWorkspace({
  runId,
  modelId,
  initialOffset = 0,
  startAtFirstUnreviewed = false,
  onReturnToList,
}: Props) {
  const { t } = useUiLanguage();
  const [page, setPage] = useState<CleanLabCandidatePage | null>(null);
  const [candidate, setCandidate] = useState<CleanLabCandidate | null>(null);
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
  const initialized = useRef(false);
  const title = useRef<HTMLHeadingElement>(null);

  function installPage(nextPage: CleanLabCandidatePage, absoluteOffset: number) {
    const indexInPage = absoluteOffset - nextPage.offset;
    const selected = nextPage.candidates[indexInPage] || null;
    setPage(nextPage);
    setCandidate(selected);
    setActiveOffset(selected ? absoluteOffset : null);
    setDraftDecision(selected?.review?.decision || "");
    setDraftLabel(selected?.review?.resolved_label || "");
    setImageLoaded(false);
    setImageError(false);
    setSaveStatus("");
    setErrorAction(null);
    pendingOperation.current = null;
    if (selected) window.requestAnimationFrame(() => title.current?.focus());
  }

  async function loadOffset(absoluteOffset: number) {
    const request = ++requestId.current;
    setLoading(true);
    setCandidate(null);
    setPage(null);
    setActiveOffset(absoluteOffset);
    setError("");
    setErrorAction(null);
    setSaveStatus("");
    setImageLoaded(false);
    setImageError(false);
    try {
      const pageOffset = Math.floor(absoluteOffset / PAGE_SIZE) * PAGE_SIZE;
      const result = await api.cleanlabCandidates(runId, modelId, pageOffset, PAGE_SIZE);
      if (request !== requestId.current) return;
      if (result.total === 0) {
        setPage(result);
        setActiveOffset(null);
        return;
      }
      const bounded = Math.max(0, Math.min(absoluteOffset, result.total - 1));
      if (bounded !== absoluteOffset) {
        setLoading(false);
        void loadOffset(bounded);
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
    api.cleanlabCandidates(runId, modelId, 0, PAGE_SIZE).then(async (firstPage) => {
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
        : await api.cleanlabCandidates(runId, modelId, pageOffset, PAGE_SIZE);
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
  }, [runId, modelId, initialOffset, startAtFirstUnreviewed]);

  const savedDecision = candidate?.review?.decision || "";
  const draftDirty = Boolean(candidate && (
    draftDecision !== savedDecision
    || (draftDecision === "relabel" && draftLabel !== (candidate.review?.resolved_label || ""))
  ));

  function performNavigation(action: Navigation) {
    setPendingNavigation(null);
    if (action === "list") {
      onReturnToList();
      return;
    }
    if (activeOffset === null || !page) return;
    const next = activeOffset + (action === "previous" ? -1 : 1);
    if (next >= 0 && next < page.total) void loadOffset(next);
  }

  function requestNavigation(action: Navigation) {
    if (saving) return;
    if (draftDirty) setPendingNavigation(action);
    else performNavigation(action);
  }

  function discardAndContinue() {
    const action = pendingNavigation;
    setDraftDecision(candidate?.review?.decision || "");
    setDraftLabel(candidate?.review?.resolved_label || "");
    if (action) performNavigation(action);
  }

  async function saveDecision() {
    if (!candidate || !page || !draftDecision || saving || imageError || !imageLoaded) return;
    if (draftDecision === "relabel" && (!draftLabel || draftLabel === candidate.own || !page.classes.includes(draftLabel))) {
      setError(t("Choose a valid class different from the current label.", "請選擇有效且不同於目前類別的類別。"));
      setErrorAction(null);
      return;
    }
    setSaving(true);
    setError("");
    setErrorAction(null);
    setSaveStatus(t("Saving decision…", "正在儲存決定…"));
    try {
      const intentKey = JSON.stringify([page.snapshot_id, candidate.record_id, candidate.review?.revision || 0, draftDecision, draftLabel]);
      if (!pendingOperation.current || pendingOperation.current.key !== intentKey) {
        pendingOperation.current = { key: intentKey, id: operationId() };
      }
      const input = {
        model_id: modelId,
        snapshot_id: page.snapshot_id,
        expected_revision: candidate.review?.revision || 0,
        operation_id: pendingOperation.current.id,
        decision: draftDecision,
        suggested_label: candidate.suggested,
        ...(draftDecision === "relabel" ? { label: draftLabel } : {}),
      };
      const result = await api.saveCleanlabReview(runId, candidate.record_id, input);
      setCandidate((current) => current ? { ...current, review: result.review } : current);
      pendingOperation.current = null;
      setDraftDecision(result.review.decision);
      setDraftLabel(result.review.resolved_label || "");
      setSaveStatus(t("Decision saved.", "決定已儲存。"));
    } catch (reason) {
      setSaveStatus("");
      setError(reason instanceof Error ? reason.message : t("Could not save the decision. Retry without losing the draft.", "無法儲存決定。草稿已保留，請重試。"));
      const status = (reason as Error & { status?: number }).status;
      setErrorAction(status === 409 ? "reload" : status === undefined || status >= 500 ? "save" : null);
    } finally {
      setSaving(false);
    }
  }

  async function retryLoad() {
    if (activeOffset !== null) {
      await loadOffset(activeOffset);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const first = await api.cleanlabCandidates(runId, modelId, 0, PAGE_SIZE);
      if (!first.total) {
        setPage(first);
        return;
      }
      const preferred = startAtFirstUnreviewed ? first.first_unreviewed_offset ?? 0 : initialOffset;
      await loadOffset(preferred);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not load review candidates.", "無法載入覆核候選。"));
    } finally {
      setLoading(false);
    }
  }

  const currentNumber = activeOffset === null ? 0 : activeOffset + 1;
  const lastSaved = candidate?.review;

  return (
    <section className="cleanlab-workspace" data-testid="cleanlab-workspace" aria-labelledby="cleanlab-title">
      <header className="cleanlab-header">
        <div>
          <div className="eyebrow">{t("VISUALIZE · LABEL REVIEW", "資料探索 · 標籤覆核")}</div>
          <h2 id="cleanlab-title" ref={title} tabIndex={-1}>{t("CleanLab label review", "CleanLab 標籤覆核")}</h2>
          <p>{t("Review each candidate against its source image and save a decision.", "對照來源原圖逐筆檢查候選並儲存決定。")}</p>
        </div>
        <button type="button" className="secondary-action" onClick={() => requestNavigation("list")} disabled={saving}>
          {t("Return to suspected labels", "返回疑似標錯清單")}
        </button>
      </header>

      {(loading || error || saveStatus) && <div className="cleanlab-status" role={error ? "alert" : "status"}>
        {loading ? t("Loading candidate…", "正在載入候選…") : error || saveStatus}
        {error && !loading && errorAction && <button type="button" className="workspace-secondary"
          onClick={() => errorAction === "save" ? void saveDecision() : void retryLoad()}>
          {errorAction === "save" ? t("Retry save", "重試儲存") : errorAction === "reload" ? t("Reload current decision", "重新讀取目前決定") : t("Retry", "重試")}
        </button>}
      </div>}

      {!loading && !error && page?.total === 0 && <p className="label-quality-notice" data-testid="cleanlab-empty">
        {t("There are no suspected label candidates to review.", "目前沒有疑似標錯候選可覆核。")}
      </p>}

      {candidate && page && activeOffset !== null && <>
        <div className="cleanlab-position" data-testid="cleanlab-position">
          <span>{t(`Candidate ${currentNumber} of ${page.total}`, `第 ${currentNumber} 筆，共 ${page.total} 筆`)}</span>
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
                <img src={api.runImageUrl(runId, candidate.index)} alt={candidate.filename}
                  onLoad={() => { setImageError(false); setImageLoaded(true); }}
                  onError={() => { setImageLoaded(false); setImageError(true); }} />
                {candidate.bbox && <svg data-testid="cleanlab-target-box" aria-label={t("Target object bounding box", "目標物件框")} viewBox="0 0 1 1" preserveAspectRatio="none">
                  <rect x={candidate.bbox[0] - candidate.bbox[2] / 2} y={candidate.bbox[1] - candidate.bbox[3] / 2}
                    width={candidate.bbox[2]} height={candidate.bbox[3]} />
                </svg>}
              </div>}
            </div>
            <small>{t("The box marks only this candidate. Resize the window or open the full-size image to inspect alignment.", "框線只標示目前候選。調整視窗或放大原圖檢查對齊。")}</small>
            <SourceImagePreview src={api.runImageUrl(runId, candidate.index)} filename={candidate.filename} box={candidate.bbox} />
          </figure>

          <section className="cleanlab-decision-panel" aria-label={t("Review decision", "覆核決定")}>
            <div className="cleanlab-label-pair">
              <div><span>{t("Current label", "目前類別")}</span><strong data-testid="cleanlab-current-label">{candidate.own}</strong></div>
              <div><span>{t("Suggested class", "建議類別")}</span><strong data-testid="cleanlab-suggested-label">{candidate.suggested}</strong></div>
            </div>
            <p className="cleanlab-neighbor-ratio">{t("Neighbor share", "近鄰比例")} · {candidate.suggested} {(candidate.suggested_frac * 100).toFixed(0)}% · {candidate.own} {(candidate.own_frac * 100).toFixed(0)}%</p>

            {lastSaved && <p className="cleanlab-saved-decision" data-testid="cleanlab-saved-decision">
              {t("Saved decision", "已儲存決定")}: <strong>{decisionText(lastSaved.decision, t)}</strong>
              {lastSaved.resolved_label ? ` · ${lastSaved.resolved_label}` : ""}
              {lastSaved.model_id !== modelId || lastSaved.suggested_label !== candidate.suggested
                ? <small>{t(`Saved under ${lastSaved.model_id}: ${lastSaved.suggested_label} was suggested`, `儲存時模型 ${lastSaved.model_id} 的建議類別為 ${lastSaved.suggested_label}`)}</small>
                : null}
            </p>}

            <fieldset className="cleanlab-decisions" disabled={saving || imageError}>
              <legend>{t("Choose a decision", "選擇覆核決定")}</legend>
              {([
                ["accept_suggestion", t("Accept suggestion", "接受建議")],
                ["keep_original", t("Keep original label", "保留原標籤")],
                ["relabel", t("Relabel", "改標")],
                ["defer", t("Defer for review", "留待覆核")],
              ] as Array<[CleanLabDecision, string]>).map(([value, label]) => <label key={value}>
                <input type="radio" name="cleanlab-decision" value={value} checked={draftDecision === value}
                  onChange={() => setDraftDecision(value)} />
                <span>{label}</span>
              </label>)}
            </fieldset>
            {draftDecision === "relabel" && <label className="cleanlab-relabel-label">
              {t("New class", "新類別")}
              <select aria-label={t("New class", "新類別")} value={draftLabel} disabled={saving || imageError}
                onChange={(event) => setDraftLabel(event.target.value)}>
                <option value="">{t("Choose a class", "選擇類別")}</option>
                {page.classes.filter((label) => label !== candidate.own).map((label) => <option value={label} key={label}>{label}</option>)}
              </select>
            </label>}
            <button type="button" className="primary-action" data-testid="cleanlab-save"
              disabled={!draftDecision || saving || imageError || !imageLoaded || (draftDecision === "relabel" && !draftLabel)}
              onClick={() => void saveDecision()}>{saving ? t("Saving…", "儲存中…") : t("Save decision", "儲存決定")}</button>
          </section>
        </div>

        <nav className="cleanlab-navigation" aria-label={t("Candidate navigation", "候選導覽")}>
          <button type="button" className="workspace-secondary" disabled={activeOffset <= 0 || saving}
            onClick={() => requestNavigation("previous")}>{t("Previous", "上一筆")}</button>
          <span>{currentNumber} / {page.total}</span>
          <button type="button" className="workspace-secondary" disabled={activeOffset >= page.total - 1 || saving}
            onClick={() => requestNavigation("next")}>{t("Next", "下一筆")}</button>
        </nav>
      </>}

      {pendingNavigation && <div className="cleanlab-guard-backdrop">
        <section className="cleanlab-guard" role="alertdialog" aria-modal="true" aria-labelledby="cleanlab-guard-title">
          <h3 id="cleanlab-guard-title">{t("Unsaved decision", "決定尚未儲存")}</h3>
          <p>{t("Keep reviewing this candidate or discard the draft before leaving.", "你可以繼續覆核，或捨棄草稿後離開。")}</p>
          <div>
            <button type="button" className="workspace-secondary" autoFocus onClick={() => setPendingNavigation(null)}>{t("Continue reviewing", "繼續覆核")}</button>
            <button type="button" className="primary-action" onClick={discardAndContinue}>{t("Discard draft", "捨棄草稿")}</button>
          </div>
        </section>
      </div>}
    </section>
  );
}

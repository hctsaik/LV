import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { api } from "./api";
import {
  detectorAttributionBatchApi as batchApi,
  type DetectorAttributionBatchContext,
  type DetectorAttributionBatchRecord,
  type DetectorBatchTarget,
  type DetectorCohortDeclaration,
  type DetectorCohortRole,
} from "./detectorAttributionBatchApi";
import { useUiLanguage } from "./UiLanguage";

type Props = { caseId: string; initialRegionId?: string; onCaseRevision?: (revision: number) => void };

const fractions = { standard: [0.1, 0.25, 0.5], small: [0.02, 0.05, 0.1] };
const activeStates = new Set(["queued", "running"]);
const retryStates = new Set(["failed", "interrupted", "cancelled"]);
const roles: DetectorCohortRole[] = ["normal", "true_defect", "false_positive"];

function errorText(reason: unknown, fallback: string) {
  return reason instanceof Error ? reason.message : fallback;
}

function batchIsActive(batch?: DetectorAttributionBatchRecord) {
  return Boolean(batch && (activeStates.has(batch.state) || batch.items.some((item) => activeStates.has(item.status))));
}

function replaceBatch(previous: DetectorAttributionBatchContext, batch: DetectorAttributionBatchRecord) {
  const batches = previous.batches.some((entry) => entry.id === batch.id)
    ? previous.batches.map((entry) => entry.id === batch.id ? batch : entry)
    : [batch, ...previous.batches];
  return { ...previous, batches };
}

function formatScore(value: number | null) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(5) : "—";
}

function short(value: string) {
  return value.length > 12 ? `${value.slice(0, 12)}…` : value;
}

function CohortEditor({ target, busy, save }: {
  target: DetectorBatchTarget;
  busy: boolean;
  save: (draft: DetectorCohortDeclaration) => Promise<void>;
}) {
  const { t } = useUiLanguage();
  const [draft, setDraft] = useState<DetectorCohortDeclaration>({
    group_id: target.cohort?.group_id ?? "",
    role: target.cohort?.role ?? "normal",
    reviewer: target.cohort?.reviewer ?? "",
    reason: target.cohort?.reason ?? "",
    verified: target.cohort?.verified === true,
  });
  const roleLabel = {
    normal: t("Normal sample", "正常樣本"),
    true_defect: t("Confirmed defect", "確認瑕疵"),
    false_positive: t("Confirmed false positive", "確認誤逮"),
  };
  const complete = Boolean(draft.group_id.trim() && draft.reviewer.trim() && draft.reason.trim());

  return <form onSubmit={(event) => { event.preventDefault(); void save(draft); }}>
    {target.cohort?.validation_reason && <p role="status">{target.cohort.validation_reason}</p>}
    <div className="diagnostic-explanation-controls">
      <label>{t("Production batch or group", "獨立批次／群組")}
        <input maxLength={256} value={draft.group_id} disabled={busy} onChange={(event) => setDraft({ ...draft, group_id: event.target.value })} />
      </label>
      <label>{t("Reviewed sample role", "已核對樣本角色")}
        <select value={draft.role} disabled={busy} onChange={(event) => setDraft({ ...draft, role: event.target.value as DetectorCohortRole })}>
          {roles.map((role) => <option key={role} value={role}>{roleLabel[role]}</option>)}
        </select>
      </label>
      <label>{t("Batch reviewer", "批次資料覆核者")}
        <input maxLength={256} value={draft.reviewer} disabled={busy} onChange={(event) => setDraft({ ...draft, reviewer: event.target.value })} />
      </label>
      <label>{t("Basis for role and group", "角色與群組依據")}
        <input maxLength={4000} value={draft.reason} disabled={busy} onChange={(event) => setDraft({ ...draft, reason: event.target.value })} />
      </label>
    </div>
    <p><label><input type="checkbox" checked={draft.verified} disabled={busy}
      onChange={(event) => setDraft({ ...draft, verified: event.target.checked })} />
      {t("I reviewed the role and group against the saved human region review", "我已依保存的人工區域覆核，核實角色與群組")}</label></p>
    <button type="submit" className="secondary-action" disabled={busy || (draft.verified && !complete)}>
      {t("Save cohort declaration", "保存批次核對資料")}
    </button>
  </form>;
}

export function BatchMetrics({ batch }: { batch: DetectorAttributionBatchRecord }) {
  const { t } = useUiLanguage();
  const summary = batch.summary;
  const cohort = batch.cohort_summary;
  const measurements = Object.entries(summary?.fractions ?? {});
  const roleRows = cohort?.partitions?.flatMap((partition) => roles.flatMap((role) => {
    const counts = partition.roles?.[role];
    return counts ? [{ partition: partition.identity_key, role, ...counts }] : [];
  })) ?? [];
  const contrasts = cohort?.partitions?.flatMap((partition) => (partition.contrasts?.rows ?? [])
    .map((row) => ({ partition: partition.identity_key, ...row }))) ?? [];
  const localization = Object.entries(batch.localization_groups ?? {});
  const correspondence = batch.correspondence_support;
  const rolesText = {
    normal: t("Normal sample", "正常樣本"),
    true_defect: t("Confirmed defect", "確認瑕疵"),
    false_positive: t("Confirmed false positive", "確認誤逮"),
  };
  const fill = (value?: string) => value === "constant" ? t("Constant", "固定值")
    : value === "blur" ? t("Blur", "模糊") : value || "—";

  return <>
    {correspondence && <p data-testid="detector-batch-correspondence">
      {t(`Matched ${correspondence.matched_targets}/${correspondence.requested_targets} targets across ${correspondence.unique_images} distinct images.`,
        `符合模型對應條件 ${correspondence.matched_targets}／${correspondence.requested_targets} 個目標，涵蓋 ${correspondence.unique_images} 張不同影像。`)}
    </p>}
    {summary && <div>
      <h3>{t("Occlusion observations", "遮擋驗證結果")}</h3>
      <p>{t(`${summary.unique_images} distinct images support these observations.`, `有效結果涵蓋 ${summary.unique_images} 張不同影像。`)}</p>
      {measurements.length > 0 && <div className="fp-ext-table-wrap"><table className="fp-ext-table">
        <thead><tr><th>{t("Fraction", "比例")}</th><th>{t("Fill", "填補")}</th><th>{t("Model SHA-256", "模型 SHA-256")}</th>
          <th>{t("Runtime / head", "執行版本／head")}</th><th>{t("Targets", "目標數")}</th>
          <th>{t("Score drop over control", "熱區減分－控制平均")}</th><th>{t("Std. dev.", "標準差")}</th></tr></thead>
        <tbody>{measurements.map(([key, row]) => <tr key={key}>
          <td>{row.identity?.fraction == null ? "—" : `${Math.round(row.identity.fraction * 100)}%`}</td>
          <td>{fill(row.identity?.fill_method)}</td>
          <td title={row.identity?.model_sha256}>{row.identity?.model_sha256 ? short(row.identity.model_sha256) : "—"}</td>
          <td>{row.identity?.execution?.runtime_id || "—"} · {row.identity?.execution?.head_path || "—"}</td>
          <td>{row.support}</td><td>{formatScore(row.mean)}</td><td>{formatScore(row.std)}</td>
        </tr>)}</tbody>
      </table></div>}
      {summary.limitation && <p className="field-note">{summary.limitation}</p>}
    </div>}
    {cohort && <details className="diagnostic-warnings" open>
      <summary>{t("Reviewed groups", "跨批次群組核對")}</summary>
      <p>{t(`${cohort.unique_images} distinct images · ${cohort.verified_images} verified images · ${cohort.unique_groups} declared groups`,
        `不同影像 ${cohort.unique_images} 張 · 已核實 ${cohort.verified_images} 張 · 人工宣告 ${cohort.unique_groups} 組`)}</p>
      <p>{t("Groups describe the saved samples. The analysis separates model versions, heads, methods, and controls.", "人工宣告的群組用於描述已保存的樣本。分析依模型版本、head、方法與控制條件分開核對。")}</p>
      {(cohort.excluded?.length ?? 0) > 0 && <p>{t(`${cohort.excluded?.length} targets were excluded from group comparisons.`, `${cohort.excluded?.length} 個目標未納入群組比較。`)}</p>}
      {roleRows.length > 0 && <div className="fp-ext-table-wrap"><table className="fp-ext-table">
        <thead><tr><th>{t("Execution group", "執行組別")}</th><th>{t("Sample role", "樣本角色")}</th>
          <th>{t("Distinct images", "不同影像")}</th><th>{t("Declared groups", "人工群組")}</th></tr></thead>
        <tbody>{roleRows.map((row) => <tr key={`${row.partition}:${row.role}`}>
          <td title={row.partition}>{short(row.partition)}</td><td>{rolesText[row.role]}</td><td>{row.unique_images}</td><td>{row.unique_groups}</td>
        </tr>)}</tbody>
      </table></div>}
      {contrasts.length > 0 && <div className="fp-ext-table-wrap"><table className="fp-ext-table">
        <thead><tr><th>{t("Execution group", "執行組別")}</th><th>{t("Sample role", "樣本角色")}</th><th>{t("Fraction", "比例")}</th>
          <th>{t("Fill", "填補")}</th><th>{t("Distinct images", "不同影像")}</th><th>{t("Declared groups", "人工群組")}</th>
          <th>{t("Mean excess score drop by group", "群組平均相對減分")}</th></tr></thead>
        <tbody>{contrasts.map((row, index) => <tr key={index}>
          <td title={row.partition}>{short(row.partition)}</td><td>{rolesText[row.role]}</td><td>{Math.round(row.fraction * 100)}%</td>
          <td>{fill(row.fill_method)}</td><td>{row.unique_images}</td><td>{row.unique_groups}</td><td>{formatScore(row.mean_group_excess_drop)}</td>
        </tr>)}</tbody>
      </table></div>}
    </details>}
    {localization.length > 0 && <details className="diagnostic-warnings">
      <summary>{t("Localization by label and target size", "依類別與目標面積分組的定位檢查")}</summary>
      <div className="fp-ext-table-wrap"><table className="fp-ext-table">
        <thead><tr><th>{t("Group", "群組")}</th><th>{t("Targets", "目標數")}</th>
          <th>{t("With ground-truth mask", "有定位真值")}</th><th>{t("Pointing hits", "熱點命中")}</th></tr></thead>
        <tbody>{localization.map(([key, row]) => <tr key={key}>
          <td>{key}</td><td>{row.targets}</td><td>{row.localized_targets}</td><td>{row.pointing_hits}</td>
        </tr>)}</tbody>
      </table></div>
      <p>{t("Localization pass and fail counts include targets with valid masks.", "定位檢查只計入有有效真值遮罩的目標。")}</p>
    </details>}
  </>;
}

export default function DetectorAttributionBatch({ caseId, initialRegionId, onCaseRevision }: Props) {
  const { t } = useUiLanguage();
  const headingId = useId();
  const [context, setContext] = useState<DetectorAttributionBatchContext>();
  const [selected, setSelected] = useState<string[]>(initialRegionId ? [initialRegionId] : []);
  const [cohortId, setCohortId] = useState(initialRegionId ?? "");
  const [batchId, setBatchId] = useState("");
  const [preset, setPreset] = useState<keyof typeof fractions>("standard");
  const [refresh, setRefresh] = useState(0);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [pollFailed, setPollFailed] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const revisionCallback = useRef(onCaseRevision);

  const targets = context?.targets ?? [];
  const eligible = targets.filter((target) => target.available && selected.includes(target.item_id));
  const cohortTarget = targets.find((target) => target.item_id === cohortId) ?? targets[0];
  const batch = context?.batches.find((entry) => entry.id === batchId);
  const active = batchIsActive(batch);
  const canRetry = batch?.items.some((item) => retryStates.has(item.status));
  const complete = batch?.items.filter((item) => item.status === "succeeded") ?? [];
  const publishable = complete.filter((item) => item.job_id && !item.published_evidence_id);
  const labels: Record<DetectorAttributionBatchRecord["state"], string> = {
    queued: t("Queued", "等待執行"), running: t("Running", "執行中"), succeeded: t("Completed", "已完成"),
    failed: t("Failed", "失敗"), cancelled: t("Cancelled", "已取消"), interrupted: t("Interrupted", "已中斷"),
    partial: t("Partially completed", "部分完成"),
  };

  function targetName(target: DetectorBatchTarget) {
    return `${target.label || t("Unnamed region", "未命名區域")} · ${target.source_name || short(target.source_id)} · ${short(target.item_id)}`;
  }

  useEffect(() => { revisionCallback.current = onCaseRevision; }, [onCaseRevision]);

  useEffect(() => {
    const controller = new AbortController();
    batchApi.context(caseId, controller.signal).then((response) => {
      if (controller.signal.aborted) return;
      setContext(response);
      setBatchId((id) => response.batches.some((item) => item.id === id) ? id : response.batches[0]?.id ?? "");
      revisionCallback.current?.(response.case_revision);
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(errorText(reason, t("Could not load batch analyses.", "無法載入批次分析。")));
    }).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [caseId, refresh, t]);

  useEffect(() => {
    if (!batchId || !active || busy || pollFailed) return;
    const controller = new AbortController();
    let timer: number | undefined;
    async function poll() {
      try {
        const result = await batchApi.detail(caseId, batchId, controller.signal);
        if (controller.signal.aborted) return;
        setContext((current) => current ? replaceBatch(current, result) : current);
        if (batchIsActive(result)) timer = window.setTimeout(() => void poll(), 750);
      } catch {
        if (!controller.signal.aborted) setPollFailed(true);
      }
    }
    timer = window.setTimeout(() => void poll(), 750);
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [caseId, batchId, active, busy, pollFailed]);

  function reload() {
    setLoading(true);
    setPollFailed(false);
    setRefresh((value) => value + 1);
  }

  async function act(action: () => Promise<void>) {
    setError("");
    setNotice("");
    setBusy(true);
    try { await action(); }
    catch (reason) { setError(errorText(reason, t("The batch operation failed.", "批次操作失敗。"))); }
    finally { setBusy(false); }
  }

  function remember(record: DetectorAttributionBatchRecord) {
    setContext((current) => current ? replaceBatch(current, record) : current);
    setBatchId(record.id);
    setPollFailed(false);
  }

  function start(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!context || !eligible.length) return;
    void act(async () => remember(await batchApi.start(caseId, {
      expected_revision: context.case_revision,
      item_ids: eligible.map((target) => target.item_id),
      fractions: fractions[preset],
    })));
  }

  async function publishCompleted() {
    if (!context) return;
    await act(async () => {
      let revision = context.case_revision;
      const failures: string[] = [];
      let saved = 0;
      for (const item of publishable) {
        if (!item.job_id) continue;
        try {
          const result = await api.publishDetectorAttribution(caseId, item.item_id, item.job_id, revision);
          revision = result.case.revision;
          saved += 1;
        } catch (reason) {
          failures.push(`${item.label || short(item.item_id)} · ${errorText(reason, t("Could not save evidence.", "無法保存證據。"))}`);
        }
      }
      reload();
      if (saved) setNotice(t(`${saved} saved to case evidence.`, `已將 ${saved} 個目標加入案件證據。`));
      if (failures.length) setError(failures.join("\n"));
    });
  }

  return <section className="diagnostic-explanation-panel" aria-labelledby={headingId} data-testid="detector-attribution-batch">
    <h2 id={headingId}>{t("Batch detector attribution", "批次偵測框歸因")}</h2>
    {loading && <p role="status">{t("Loading saved batch analyses…", "正在載入批次分析…")}</p>}
    {error && <div className="alert alert-error" role="alert">
      {error.split("\n").map((message, index) => <p key={index}>{message}</p>)}
      <button type="button" className="secondary-action" disabled={busy || loading} onClick={() => { setError(""); reload(); }}>
        {t("Reload case and batch status", "重新載入案件與批次狀態")}
      </button>
    </div>}
    {notice && <p role="status">{notice}</p>}
    {context && <>
      {targets.length === 0 ? <p>{t("Save detector regions to select them for this batch.", "請先保存偵測框，再選取要批次分析的目標。")}</p> : <>
        <form onSubmit={start}>
          <fieldset>
            <legend>{t("Batch analysis targets", "批次分析目標")}</legend>
            <div className="diagnostic-explanation-controls">{targets.map((target) => <div key={target.item_id}>
              <label><input type="checkbox" value={target.item_id} checked={eligible.some((entry) => entry.item_id === target.item_id)}
                disabled={busy || loading || !target.available} onChange={(event) => setSelected((current) => event.target.checked
                  ? [...current, target.item_id] : current.filter((id) => id !== target.item_id))} />{targetName(target)}</label>
              {target.message && !target.available && <p className="field-note">{target.message}</p>}
            </div>)}</div>
          </fieldset>
          <div className="diagnostic-explanation-controls"><label>{t("Batch occlusion fractions", "批次遮擋比例")}
            <select value={preset} disabled={busy || loading} onChange={(event) => setPreset(event.target.value === "small" ? "small" : "standard")}>
              <option value="standard">{t("Standard · 10%, 25%, 50%", "標準 10%、25%、50%")}</option>
              <option value="small">{t("Smaller · 2%, 5%, 10%", "較小 2%、5%、10%")}</option>
            </select>
          </label></div>
          <p className="field-note">{t("Each target uses positive Grad-CAM and three random controls per occlusion fraction.", "每個目標使用正向 Grad-CAM，每個遮擋比例使用 3 個隨機對照。")}</p>
          <button type="submit" className="run-button" disabled={busy || loading || !eligible.length || eligible.length > 200}>
            {t("Run batch heatmaps and occlusion checks", "執行批次熱圖與遮擋驗證")} · {eligible.length}
          </button>
          {eligible.length > 200 && <p role="status">{t("Select at most 200 targets per batch.", "每批最多選取 200 個目標。")}</p>}
        </form>
        {cohortTarget && <details className="diagnostic-warnings">
          <summary>{t("Review batch groups and sample roles", "核對批次群組與樣本角色")}</summary>
          <p>{t("Verified groups use human region reviews. Several boxes on one image count as one image for group support.", "已核實的群組以人工區域覆核為依據。同一張影像的多個框在群組統計中只算一張。")}</p>
          <label>{t("Target to review", "設定批次核對資料的目標")}
            <select value={cohortTarget.item_id} disabled={busy || loading} onChange={(event) => setCohortId(event.target.value)}>
              {targets.map((target) => <option key={target.item_id} value={target.item_id}>{targetName(target)}</option>)}
            </select>
          </label>
          <CohortEditor key={`${cohortTarget.item_id}:${context.case_revision}`} target={cohortTarget} busy={busy || loading} save={(draft) => act(async () => {
            await batchApi.saveCohort(caseId, cohortTarget.item_id, { expected_revision: context.case_revision, ...draft });
            setNotice(t("Saved the human cohort declaration.", "已保存人工批次核對資料。"));
            reload();
          })} />
        </details>}
      </>}
      {context.batches.length > 0 && <label>{t("Saved batch jobs", "已保存的批次工作")}
        <select value={batchId} onChange={(event) => { setBatchId(event.target.value); setPollFailed(false); }}>
          {context.batches.map((record) => <option key={record.id} value={record.id}>
            {record.created_at?.slice(0, 19).replace("T", " ") || short(record.id)} · {labels[record.state]} · {record.items.length}
          </option>)}
        </select>
      </label>}
      {batch && <section className="diagnostic-explanation-result">
        <h3>{t("Batch progress and saved results", "批次進度與已保存結果")}</h3>
        <p role="status" data-testid="detector-batch-status">
          {labels[batch.state]} · {t(`${complete.length}/${batch.items.length} targets completed`, `完成 ${complete.length}／${batch.items.length} 個目標`)}
          {batch.mixed_settings ? " · 每個目標保留原有設定" : batch.settings.fractions.length > 0 && ` · ${batch.settings.fractions.map((value) => `${Math.round(value * 100)}%`).join(" / ")}`}
        </p>
        {batch.error && <p role="alert">{batch.error}</p>}
        {active && <progress aria-label={t("Batch progress", "批次進度")} value={Math.max(0, Math.min(1, batch.progress))} max={1} />}
        {pollFailed && <div role="alert">{t("Could not refresh the batch progress.", "無法更新批次進度。")}
          <button type="button" className="secondary-action" onClick={() => setPollFailed(false)}>{t("Retry status", "重試讀取進度")}</button>
        </div>}
        <div className="fp-ext-table-wrap"><table className="fp-ext-table">
          <thead><tr><th>{t("Target", "目標")}</th><th>{t("Status", "狀態")}</th><th>{t("Details", "明細")}</th></tr></thead>
          <tbody>{batch.items.map((item) => <tr key={item.item_id} data-testid="detector-batch-item">
            <td>{item.label || targets.find((target) => target.item_id === item.item_id)?.label || short(item.item_id)}</td><td>{labels[item.status]}</td>
            <td>{item.error || (item.published_evidence_id ? t("Saved to case evidence", "已保存為案件證據")
              : item.status === "succeeded" && !item.matched ? t("Model correspondence unverified", "尚未確認模型對應") : "—")}</td>
          </tr>)}</tbody>
        </table></div>
        <div className="diagnostics-actions">
          {active && <button type="button" className="secondary-action" disabled={busy} onClick={() => void act(async () => {
            remember(await batchApi.cancel(caseId, batch.id));
          })}>{t("Cancel unfinished targets", "取消尚未完成的批次目標")}</button>}
          {canRetry && <button type="button" className="secondary-action" disabled={busy} onClick={() => void act(async () => {
            remember(await batchApi.retry(caseId, batch.id));
          })}>{t("Retry incomplete targets", "只重試未完成的目標")}</button>}
          {publishable.length > 0 && <button type="button" className="secondary-action" disabled={busy || loading}
            onClick={() => void publishCompleted()}>{t("Save completed targets to case evidence", "將完成的目標逐筆加入案件")}</button>}
          {batch.cohort_summary && !active && (batch.published_evidence_id
            ? <span role="status">{t("Cohort summary saved as case evidence", "已保存跨批次核對摘要")}</span>
            : <button type="button" className="secondary-action" disabled={busy || loading} onClick={() => void act(async () => {
              const saved = await batchApi.saveSummary(caseId, batch.id, context.case_revision);
              remember({ ...batch, published_evidence_id: saved.evidence_id });
              setNotice(t("Saved the historical cohort summary to the case.", "已保存歷史批次證據，可在回覆中選取引用。"));
              reload();
            })}>{t("Save cohort summary to case evidence", "保存跨批次核對摘要")}</button>)}
        </div>
        <BatchMetrics batch={batch} />
      </section>}
    </>}
  </section>;
}

import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ActiveLearningRound, CurationItem, CurationSubsetExport, CurationSubsetOptions, CurationSubsetPreview, LabelingHandoff, LearningCurveAdvice, ReadbackAuditResponse, VisualizationRun } from "./api";
import { useChartWidth } from "./useChartWidth";
import { projectionAxis } from "./visualizeChartPresentation";
import { useUiLanguage } from "./UiLanguage";

type Props = {
  view?: "curation" | "feedback";
  onOpenVisualize: () => void;
  onCountChange: (count: number) => void;
  currentRunId: string | null;
  onRunUpdated: (run: VisualizationRun) => void;
  feedbackRequest: number;
};

const auditPageSize = 20;

const subsetIssueReasons: Record<string, [string, string]> = {
  "symlink-permission": ["Permission denied when creating the symlink. Try copying the image.", "沒有權限建立符號連結。請改用複製影像。"],
  "symlink-write": ["The symlink could not be created. Check the destination or use image copying.", "無法建立符號連結。請檢查目的地或改用複製影像。"],
  "copy-permission": ["Permission denied when copying the image.", "沒有權限複製影像。"],
  "copy-write": ["The image could not be copied to the destination.", "無法將影像複製到目的地。"],
  "annotation-copy": ["The original annotation file could not be copied.", "無法複製原始標註檔。"],
  "label-parse": ["A malformed YOLO annotation row was omitted.", "YOLO 標註列格式有誤，該列已略過。"],
  "unknown-class-id": ["A YOLO class ID is missing from the source class list.", "YOLO 標註內的類別編號未列在來源的類別清單。"],
  "coord-out-of-range": ["A YOLO annotation coordinate is outside the 0–1 range.", "YOLO 標註的座標超出 0–1 範圍。"],
  "sidecar-renamed": ["The annotation filename changed but its embedded image reference did not.", "標註檔已重新命名，檔內的影像名稱仍沿用原值。"],
  "coco-filter": ["Some COCO annotations could not be read or matched to a category.", "部分 COCO 標註無法讀取或對應到類別。"],
  "ndjson-filter": ["The NDJSON annotations could not be read.", "無法讀取 NDJSON 標註。"],
  "image-missing": ["The source image is missing.", "找不到來源影像。"],
  "image-unreadable": ["The source image could not be read.", "無法讀取來源影像。"],
  "image-corrupt": ["The source image is damaged or unreadable.", "來源影像已損壞或無法讀取。"],
  "destination-exists": ["The destination already contains this file. The export skipped it.", "目的地已有同名檔案，匯出時已略過。"],
};

function SubsetExportIssues({ report }: { report: CurationSubsetExport }) {
  const { t } = useUiLanguage();
  const issuesDetails = useRef<HTMLDetailsElement>(null);
  const hasImportantIssues = report.errors > 0 || report.unresolved > 0 || report.corrupt > 0;
  useEffect(() => {
    if (hasImportantIssues && issuesDetails.current) issuesDetails.current.open = true;
  }, [hasImportantIssues, report]);
  if (!report.issues?.length) return null;
  const count = report.errors + report.warnings + report.unresolved + report.corrupt + report.skipped;
  const severityNames = {
    error: t("Error", "錯誤"), warning: t("Warning", "警示"), unresolved: t("Unresolved", "無法解析"),
    corrupt: t("Damaged", "損壞"), skipped: t("Skipped", "略過"),
  };
  return <details ref={issuesDetails} className="curation-subset-preview" data-testid="curation-subset-issues">
    <summary>{t(`View export issues (${count})`, `查看匯出問題（${count}）`)}</summary>
    <ul>
      {report.issues.map((issue, index) => {
        const reason = subsetIssueReasons[issue.code] ?? ["Check the export settings and source files.", "請檢查匯出設定和來源檔案。"];
        return <li key={`${issue.code}-${index}`}>
          <strong>{severityNames[issue.severity]}</strong>{issue.filename && <> · {issue.filename}</>}
          {issue.line !== undefined && <> · {t(`Line ${issue.line}`, `第 ${issue.line} 列`)}</>} · {t(...reason)}
        </li>;
      })}
    </ul>
    {report.issues.length < count && <p>{t(`Showing ${report.issues.length} of ${count} issues.`, `顯示 ${report.issues.length}／${count} 筆問題。`)}</p>}
  </details>;
}

function ReadbackChangesTable({ events }: { events: ReadbackAuditResponse["events"] }) {
  const { t } = useUiLanguage();
  return (
    <div className="labeling-readback-audit-table-wrap" tabIndex={0} role="region" aria-label={t("Label changes", "標籤變更")}>
      <table className="labeling-readback-audit-table">
        <thead><tr>
          <th scope="col">{t("Image", "影像")}</th>
          <th scope="col">{t("Old label", "原標註")}</th>
          <th scope="col">{t("New label", "新標註")}</th>
          <th scope="col">{t("Annotator", "標註者")}</th>
          <th scope="col">{t("Round", "回合")}</th>
          <th scope="col">{t("Time", "時間")}</th>
        </tr></thead>
        <tbody>
          {events.map((event, index) => (
            <tr key={`${event.ts}-${event.sha256}-${index}`}>
              <td title={event.sha256}>{event.filename}</td><td>{event.old_label || "—"}</td>
              <td>{event.new_label}</td><td>{event.annotator || "—"}</td><td>{event.round_id || "—"}</td>
              <td>{event.ts ? <time dateTime={event.ts}>{event.ts}</time> : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function LearningCurve({ metric, points }: { metric: string; points: { x: number; y: number; roundId: string }[] }) {
  const { t } = useUiLanguage();
  const { ref, width } = useChartWidth(720);
  const height = 255;
  const plotWidth = Math.max(250, width);
  const left = 56;
  const right = plotWidth - 14;
  const top = 14;
  const bottom = 211;
  const xAxis = projectionAxis(points.map(({ x }) => x), width < 440 ? 4 : 7);
  const yAxis = projectionAxis(points.map(({ y }) => y));
  const xTicks = xAxis.ticks.filter((tick) => tick >= 0 && Number.isInteger(tick));
  const xAt = (x: number) => left + (x - xAxis.min) / (xAxis.max - xAxis.min) * (right - left);
  const yAt = (y: number) => bottom - (y - yAxis.min) / (yAxis.max - yAxis.min) * (bottom - top);

  return <>
    <svg ref={ref} className="active-learning-curve-chart" data-testid="active-learning-curve-chart"
      viewBox={`0 0 ${plotWidth} ${height}`} role="img" aria-label={t(`${metric} by cumulative labeled images`, `依累計標註影像數顯示 ${metric}`)}>
      <rect className="learning-curve-grid-background" x={left} y={top} width={right - left} height={bottom - top} />
      {xTicks.map((tick) => <g key={tick} aria-hidden="true">
        <line x1={xAt(tick)} x2={xAt(tick)} y1={top} y2={bottom} />
        <text x={xAt(tick)} y={bottom + 16} data-axis-tick="x">{xAxis.format(tick)}</text>
      </g>)}
      {yAxis.ticks.map((tick) => <g key={tick} aria-hidden="true">
        <line x1={left} x2={right} y1={yAt(tick)} y2={yAt(tick)} />
        <text x={left - 6} y={yAt(tick) + 4} className="learning-chart-y-tick" data-axis-tick="y">{yAxis.format(tick)}</text>
      </g>)}
      <polyline points={points.map(({ x, y }) => `${xAt(x)},${yAt(y)}`).join(" ")} />
      {points.map(({ x, y, roundId }) => <circle key={roundId} cx={xAt(x)} cy={yAt(y)} r={5}>
        <title>{t(`${roundId} · ${x} labeled · ${metric}=${y}`, `${roundId}・已標註 ${x} 張・${metric}=${y}`)}</title>
      </circle>)}
      <text className="learning-curve-axis-title" x={(left + right) / 2} y={height - 5}>{t("Cumulative labeled images", "累計標註影像數")}</text>
      <text className="learning-curve-axis-title" x={13} y={(top + bottom) / 2} transform={`rotate(-90 13 ${(top + bottom) / 2})`}>{metric}</text>
    </svg>
    <details className="learning-curve-values">
      <summary>{t("View chart values", "查看數值表")}</summary>
      <table><thead><tr><th scope="col">{t("Round", "回合")}</th><th scope="col">{t("Cumulative labeled images", "累計標註影像數")}</th><th scope="col">{metric}</th></tr></thead>
        <tbody>{points.map(({ roundId, x, y }) => <tr key={roundId}><th scope="row">{roundId}</th><td>{x.toLocaleString()}</td><td>{y}</td></tr>)}</tbody>
      </table>
    </details>
  </>;
}

const curationSourceLabels: Record<string, string> = {
  manual: "手選", search: "以文搜圖", text: "以文搜圖", similar: "以圖搜圖",
  duplicate: "重複/洩漏", sampling: "多樣性選樣", outlier: "離群", disagreement: "標籤分歧",
  sparse: "稀疏盲區", gap_filler: "補洞候選", gray: "灰帶", quiz: "考卷爭議",
  quiz_disputed: "考卷低一致", coverage: "完整度熱力圖", compare: "分布比較",
  groupdiff: "差異探索", fewshot: "以樣搜樣", anomaly: "瑕疵偵測", class_similarity: "類別相似度",
};

export default function CurationWorkspace({ view = "curation", onCountChange, currentRunId, onRunUpdated, onOpenVisualize, feedbackRequest }: Props) {
  const { t } = useUiLanguage();
  const isCurationView = view === "curation";
  const headingId = isCurationView ? "curation-heading" : "labeling-feedback-heading";
  const feedbackTitle = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    if (!feedbackRequest || view !== "feedback") return;
    feedbackTitle.current?.focus();
    feedbackTitle.current?.scrollIntoView({ block: "start" });
  }, [feedbackRequest, view]);
  const [items, setItems] = useState<CurationItem[]>([]);
  const [sourceFilter, setSourceFilter] = useState("all");
  const [subsetDestination, setSubsetDestination] = useState("");
  const [subsetDestinationGrantId, setSubsetDestinationGrantId] = useState<string | null>(null);
  const [subsetMode, setSubsetMode] = useState<CurationSubsetOptions["mode"]>("copy");
  const [subsetOnExists, setSubsetOnExists] = useState<CurationSubsetOptions["on_exists"]>("skip");
  const [subsetPreviewState, setSubsetPreviewState] = useState<{ key: string; preview: CurationSubsetPreview } | null>(null);
  const [subsetPreviewLoading, setSubsetPreviewLoading] = useState(false);
  const [subsetPreviewError, setSubsetPreviewError] = useState("");
  const [subsetReport, setSubsetReport] = useState<CurationSubsetExport | null>(null);
  const [rounds, setRounds] = useState<ActiveLearningRound[]>([]);
  const [orphanEventCount, setOrphanEventCount] = useState(0);
  const [imageIssues, setImageIssues] = useState<Record<string, { thumbnail: string | null; original: string | null }>>({});
  const [handoffs, setHandoffs] = useState<LabelingHandoff[]>([]);
  const [selectedReadbackId, setSelectedReadbackId] = useState("");
  const [readbackAudit, setReadbackAudit] = useState<ReadbackAuditResponse | null>(null);
  const [inboxStatus, setInboxStatus] = useState<"loading" | "ready" | "error">("loading");
  const inboxLoading = view === "feedback" && inboxStatus === "loading";
  const [batchHistoryId, setBatchHistoryId] = useState("");
  const [visibleAuditCount, setVisibleAuditCount] = useState(auditPageSize);
  const [readbackBusyId, setReadbackBusyId] = useState("");
  const [curveMetric, setCurveMetric] = useState("");
  const [curveAdvice, setCurveAdvice] = useState<LearningCurveAdvice["advice"] | null>(null);
  const [metricDrafts, setMetricDrafts] = useState<Record<string, { name: string; value: string }>>({});
  const [probeBusyRoundId, setProbeBusyRoundId] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const refresh = useCallback(async () => {
    setError("");
    const response = await api.curationItems(true);
    setItems(response.items);
    setImageIssues(response.image_issues ?? {});
    onCountChange(response.total);
    return response;
  }, [onCountChange]);

  useEffect(() => {
    if (view !== "curation") {
      setLoading(false);
      return;
    }
    setLoading(true);
    let active = true;
    api.curationItems(true).then((response) => {
      if (!active) return;
      setItems(response.items);
      setImageIssues(response.image_issues ?? {});
      onCountChange(response.total);
    }).catch((reason: unknown) => {
      if (active) setError(reason instanceof Error ? reason.message : "Could not load the curation list.");
    }).finally(() => active && setLoading(false));
    return () => { active = false; };
  }, [view, onCountChange]);

  const sources = useMemo(() => {
    const available = new Set(items.map((item) => item.source || "manual"));
    if (sourceFilter !== "all") available.add(sourceFilter);
    return [...available].sort();
  }, [items, sourceFilter]);
  const visibleItems = useMemo(
    () => sourceFilter === "all" ? items : items.filter((item) => (item.source || "manual") === sourceFilter),
    [items, sourceFilter],
  );
  const subsetRequest = useMemo<CurationSubsetOptions>(() => ({
    source: sourceFilter,
    destination: subsetDestination.trim(),
    destination_folder_grant_id: subsetDestinationGrantId,
    mode: subsetMode,
    on_exists: subsetOnExists,
  }), [sourceFilter, subsetDestination, subsetDestinationGrantId, subsetMode, subsetOnExists]);
  const auditEvents = useMemo(() => [...(readbackAudit?.events ?? [])].reverse(), [readbackAudit]);
  const batchesWithChanges = useMemo(() => new Set(auditEvents.map((event) => event.batch_id)), [auditEvents]);
  const batchChanges = useMemo(() => (
    batchHistoryId ? auditEvents.filter((event) => event.batch_id === batchHistoryId) : []
  ), [auditEvents, batchHistoryId]);
  const readbackBatches = useMemo(() => handoffs.filter((handoff) => handoff.status !== "read_back"), [handoffs]);
  const selectedReadback = readbackBatches.find((handoff) => handoff.handoff_id === selectedReadbackId) ?? readbackBatches[0] ?? null;
  const visibleItemIds = useMemo(() => visibleItems.map((item) => item.id), [visibleItems]);
  const visibleItemKey = useMemo(() => JSON.stringify(visibleItemIds), [visibleItemIds]);
  const subsetPreviewKey = useMemo(() => JSON.stringify([visibleItemKey, subsetRequest]), [visibleItemKey, subsetRequest]);
  const subsetPreview = subsetPreviewState?.key === subsetPreviewKey ? subsetPreviewState.preview : null;
  const metricNames = useMemo(() => [...new Set(
    rounds.flatMap((round) => round.metrics.map((metric) => metric.name).filter(Boolean)),
  )].sort(), [rounds]);
  const activeCurveMetric = metricNames.includes(curveMetric) ? curveMetric : metricNames[0] || "";
  const curvePoints = useMemo(() => {
    let cumulative = 0;
    return [...rounds].sort((a, b) => a.ts.localeCompare(b.ts)).flatMap((round) => {
      cumulative += round.n_labeled || 0;
      const metric = [...round.metrics].reverse().find((row) => row.name === activeCurveMetric && row.value !== null);
      return metric ? [{ x: cumulative, y: Number(metric.value), roundId: round.round_id }] : [];
    });
  }, [rounds, activeCurveMetric]);

  useEffect(() => {
    if (view !== "curation" || !visibleItemIds.length || !subsetRequest.destination) {
      setSubsetPreviewState(null);
      setSubsetPreviewError("");
      setSubsetPreviewLoading(false);
      return;
    }
    const controller = new AbortController();
    setSubsetPreviewState(null);
    setSubsetPreviewError("");
    setSubsetPreviewLoading(true);
    api.curationSubsetPreview(subsetRequest, controller.signal)
      .then((preview) => setSubsetPreviewState({ key: subsetPreviewKey, preview }))
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setSubsetPreviewError(reason instanceof Error ? reason.message
          : t("Could not check the subset export.", "無法檢查子集匯出內容。"));
      })
      .finally(() => { if (!controller.signal.aborted) setSubsetPreviewLoading(false); });
    return () => controller.abort();
  }, [view, visibleItemKey, subsetPreviewKey, subsetRequest, t]);

  useEffect(() => {
    if (view !== "feedback") return;
    let active = true;
    api.activeLearningRounds().then((response) => {
      if (!active) return;
      setRounds(response.rounds);
      setOrphanEventCount(response.orphan_events?.length ?? 0);
    }).catch((reason: unknown) => {
      if (active) setError(reason instanceof Error ? reason.message : "Could not load the active-learning rounds.");
    });
    return () => { active = false; };
  }, [view]);

  useEffect(() => {
    if (view === "feedback") setInboxStatus("loading");
  }, [view, feedbackRequest]);

  useEffect(() => {
    if (view !== "feedback" || !activeCurveMetric) {
      setCurveAdvice(null);
      return;
    }
    let active = true;
    api.activeLearningCurveAdvice(activeCurveMetric)
      .then((response) => active && setCurveAdvice(response.advice))
      .catch((reason: unknown) => active && setError(reason instanceof Error ? reason.message : "Could not calculate the learning-curve advice."));
    return () => { active = false; };
  }, [view, activeCurveMetric, rounds]);

  useEffect(() => {
    if (view !== "feedback" || !inboxLoading) return;
    let active = true;
    Promise.all([api.labelingHandoffs(), api.readbackAudit()]).then(([pending, audit]) => {
      if (!active) return;
      setHandoffs(pending.items);
      setReadbackAudit(audit);
      setInboxStatus("ready");
    }).catch(() => {
      if (active) setInboxStatus("error");
    });
    return () => { active = false; };
  }, [view, inboxLoading]);

  useEffect(() => {
    setError("");
    setNotice("");
  }, [view]);

  async function exportSubset() {
    if (!visibleItems.length || !subsetRequest.destination || !subsetPreview) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const preview = await api.curationSubsetPreview(subsetRequest);
      const response = await api.curationSubsetExport({
        ...subsetRequest,
        preview_token: preview.preview_token,
      });
      setSubsetReport(response);
      const hasIssues = response.partial || response.warnings > 0;
      setNotice(t(
        `${hasIssues ? "Export completed with issues" : "YOLO subset exported"}: `
        + `${response.exported} image(s), ${response.deduplicated} duplicate(s), `
        + `${response.unresolved} unresolved, ${response.skipped} skipped, `
        + `${response.corrupt} corrupt, ${response.errors} error(s), ${response.warnings} warning(s), `
        + `${response.annotations_preserved} original-format annotation(s) preserved. `
        + response.training_warning,
        `${hasIssues ? "匯出完成，部分項目待確認" : "已匯出 YOLO 子集"}。共 ${response.exported} 張影像，`
        + `重複 ${response.deduplicated} 筆，無法解析 ${response.unresolved} 筆，略過 ${response.skipped} 筆，`
        + `損壞 ${response.corrupt} 筆，錯誤 ${response.errors} 筆，警示 ${response.warnings} 筆。`
        + `保留 ${response.annotations_preserved} 筆原始格式標註。正式評估請使用獨立保留集。`,
      ));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not export the YOLO subset.", "無法匯出 YOLO 子集。"));
    } finally {
      setBusy(false);
    }
  }

  async function chooseSubsetDestination() {
    setError("");
    setNotice("");
    if (!window.cimHost?.chooseFile) {
      setNotice(t("Enter a local destination folder path below.", "請在下方輸入本機目的資料夾路徑。"));
      return;
    }
    try {
      const paths = await api.chooseNativeFolders();
      if (!paths.length) return;
      if (paths.length !== 1) throw new Error(t("Choose one destination folder at a time.", "請一次選擇一個目的資料夾。"));
      const grantId = api.folderGrantIds(paths)[0];
      setSubsetDestination(paths[0]);
      setSubsetDestinationGrantId(grantId);
      setNotice(grantId
        ? t("Output folder selected. NativeApp will verify its folder permission before export.", "已選取輸出資料夾。NativeApp 會在匯出前確認授權。")
        : t("Output folder selected.", "已選取輸出資料夾。"));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("The folder picker failed.", "無法開啟資料夾選擇視窗。"));
    }
  }

  async function refreshRounds() {
    const response = await api.activeLearningRounds();
    setRounds(response.rounds);
    setOrphanEventCount(response.orphan_events?.length ?? 0);
    return response.rounds;
  }

  async function refreshHandoffs() {
    const response = await api.labelingHandoffs();
    setHandoffs(response.items);
    return response.items;
  }

  async function refreshReadbackAudit() {
    const response = await api.readbackAudit();
    setReadbackAudit(response);
    return response;
  }

  async function addRoundMetric(roundId: string) {
    const draft = metricDrafts[roundId] ?? { name: "", value: "0" };
    if (!draft.name.trim()) return;
    const value = Number(draft.value);
    if (!Number.isFinite(value)) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await api.attachRoundMetric(roundId, { name: draft.name.trim(), value, source: "manual" });
      await refreshRounds();
      setNotice(`Added ${draft.name.trim()} to round ${roundId}.`);
      setMetricDrafts((current) => ({ ...current, [roundId]: { ...draft, name: "" } }));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not add the round metric.");
    } finally {
      setBusy(false);
    }
  }

  async function runProbe(roundId: string) {
    if (!currentRunId) return;
    setProbeBusyRoundId(roundId);
    setError("");
    setNotice("");
    try {
      const response = await api.runRoundProbe(roundId, currentRunId);
      await refreshRounds();
      setNotice(
        `Probe complete (${response.model_id}): probe_acc=${response.acc.toFixed(3)} · `
        + `macro-F1=${response.macro_f1.toFixed(3)} · train ${response.n_train} / test ${response.n_test} `
        + `· ${response.classes.length} classes.`,
      );
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Probe unavailable for this run.");
    } finally {
      setProbeBusyRoundId("");
    }
  }

  async function applyReadback(handoff: LabelingHandoff) {
    if (!currentRunId || !handoff.n_annotated || handoff.status === "read_back") return;
    setReadbackBusyId(handoff.handoff_id);
    setError("");
    setNotice("");
    try {
      const response = await api.applyLabelingReadback(handoff.handoff_id, currentRunId);
      if (response.n_changed) onRunUpdated(await api.run(currentRunId));
      await Promise.all([refreshHandoffs(), refreshReadbackAudit(), refreshRounds()]);
      setInboxStatus("ready");
      setBatchHistoryId(handoff.handoff_id);
      setNotice(
        `Applied ${response.n_labeled} labeled image(s) from ${handoff.handoff_id}; `
        + `${response.n_changed} label change(s)${response.complete ? " · batch complete" : " · partial read-back"}`
        + `${response.annotator ? ` · annotator ${response.annotator}` : ""}`
        + (response.orphan_round ? " · no matching round; this handoff remains outside the round timeline" : ""),
      );
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not apply Labeling read-back.");
    } finally {
      setReadbackBusyId("");
    }
  }

  async function recoverReadbackRound(handoffId: string) {
    setReadbackBusyId(handoffId);
    setError("");
    setNotice("");
    try {
      const { round_id: roundId } = await api.recoverLabelingRound(handoffId);
      await Promise.all([refreshHandoffs(), refreshRounds()]);
      setNotice(t(`Read-back linked to round ${roundId}.`, `已將標註回饋補掛至回合 ${roundId}。`));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not recover the round.", "無法補掛回合。"));
    } finally {
      setReadbackBusyId("");
    }
  }

  async function exportReadbackAudit(createVersion = false) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const blob = await (createVersion ? api.createReadbackVersion() : api.readbackAuditCsv());
      const href = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = href;
      anchor.download = createVersion ? "labeling_readback_version.csv" : "labeling_readback_corrections.csv";
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(href);
      setNotice(createVersion ? t("Saved and exported the correction version.", "已儲存並匯出標註修正版本。")
        : t("Exported the Labeling correction audit as CSV.", "已匯出標註修正 CSV。"));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not export the read-back audit.");
    } finally {
      setBusy(false);
    }
  }

  async function retryLoad() {
    setLoading(true);
    setError("");
    try {
      await refresh();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not load the curation list.");
    } finally {
      setLoading(false);
    }
  }

  async function removeItem(itemId: string) {
    setBusy(true);
    setError("");
    try {
      const response = await api.removeCurationItem(itemId);
      setItems(response.items);
      onCountChange(response.total);
      setNotice(t("Removed 1 item from the curation list.", "已從策展清單移除 1 筆。"));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not remove the curation item.", "無法移除策展項目。"));
    } finally {
      setBusy(false);
    }
  }

  async function retryFeedback() {
    setError("");
    setInboxStatus("loading");
    try {
      await refreshRounds();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not load the active-learning rounds.");
    }
  }

  return (
    <main className={`curation-workspace${isCurationView ? "" : " labeling-feedback-workspace"}`} data-testid={isCurationView ? "curation-workspace" : "labeling-feedback-workspace"} aria-labelledby={headingId}>
      <header className="curation-header">
        <div>
          <h1 id={headingId}>{isCurationView ? t("Export", "匯出") : t("Labeling feedback", "標註回饋")}</h1>
          <p>{isCurationView
            ? t("Collect images selected across tools and export them as a dataset subset to a new folder. Source data stays unchanged.", "把各工具加入匯出清單的影像整理成資料子集，輸出到指定的新資料夾；不會修改來源資料。")
            : t("Review returned annotations, apply them to the matching dataset, and track labeling rounds.", "查看標註回傳結果、套用至對應資料集，並追蹤標註回合。")}</p>
        </div>
      </header>

      {error && <div className="alert alert-error" role="alert">{error}<button type="button" onClick={() => void (isCurationView ? retryLoad() : retryFeedback())}>{t("Retry", "重試")}</button></div>}
      {notice && <div className="alert alert-info" role="status">{notice}</div>}

      {isCurationView && <>
      {items.some((item) => imageIssues[item.id]) && <p className="alert alert-warning" role="status">{t("Some source images are missing or unreadable. They will be skipped when exporting the image subset.", "部分來源影像缺檔或無法讀取，匯出影像子集時會略過。")}</p>}
      <section className="curation-controls" aria-label={t("Curation list controls", "策展清單操作")}>
        <label>
          <span>{t("Filter by source", "來源篩選")}</span>
          <select aria-label={t("Filter curation by source", "依來源篩選策展清單")} value={sourceFilter} onChange={(event) => setSourceFilter(event.target.value)}>
            <option value="all">{t(`All sources (${items.length})`, `所有來源（${items.length}）`)}</option>
            {sources.map((source) => <option key={source} value={source}>{t(source, curationSourceLabels[source] ?? source)} ({items.filter((item) => (item.source || "manual") === source).length})</option>)}
          </select>
        </label>
      </section>

      <section className="curation-queue" aria-labelledby="curation-queue-title">
        <div className="curation-queue-heading"><h2 id="curation-queue-title">{t("Collected samples", "策展樣本")}</h2><span>{t(`${visibleItems.length} of ${items.length} shown`, `顯示 ${visibleItems.length}／${items.length} 筆`)}</span></div>
        {loading ? <div className="curation-empty" role="status">{t("Loading the saved curation list…", "正在載入已儲存的策展清單…")}</div> : visibleItems.length === 0 ? (
          <div className="curation-empty" data-testid="curation-empty">
            {items.length ? <><strong>{t("No samples match this source.", "此來源沒有符合的樣本。")}</strong>
              <button type="button" className="workspace-secondary" onClick={() => setSourceFilter("all")}>{t("Show all sources", "顯示所有來源")}</button></>
              : <><strong>{t("No samples collected yet", "目前沒有策展樣本")}</strong><p>{t("Add samples from Visualize, Coverage, Anomaly detection, and other tools to collect them here.", "可從資料探索、完整度、瑕疵偵測等工具加入樣本，在此集中整理。")}</p>
                <button type="button" className="workspace-secondary" onClick={onOpenVisualize}>{t("Find images in Visualize", "到資料探索選圖")}</button></>}
          </div>
        ) : (
          <>
          <div className="curation-grid-scroll">
          <section className="curation-grid" aria-label={t("Curated images", "策展影像")}>
            {visibleItems.map((item) => (
              <article className="curation-item" key={item.id} data-testid="curation-item" data-item-id={item.id}>
                <img src={api.curationThumbnailUrl(item.id)} alt={item.filename} loading="lazy" />
                <div className="curation-item-content">
                  <div className="curation-item-heading"><strong title={item.filename}>{item.filename}</strong>
                    {isCurationView && <button type="button" disabled={busy} aria-label={t(`Remove ${item.filename}`, `移除 ${item.filename}`)}
                      onClick={() => void removeItem(item.id)}>{t("Remove", "移除")}</button>}
                  </div>
                  <div className="curation-item-meta">{item.label || t("Unlabelled", "未標註")} · {item.split || t("Unsplit", "未分割")} · {t(item.source || "manual", curationSourceLabels[item.source || "manual"] ?? item.source)}
                    {item.level === "object" && ` · ${t("object", "物件")} ${(item.obj_index ?? 0) + 1}`}
                    {item.score !== null && ` · ${t("Score", "分數")} ${item.score.toFixed(4)}`}</div>
                  <details className="curation-item-sha"><summary>{t("Source fingerprint", "來源識別碼")}</summary><code>SHA-256 {item.sha256}</code></details>
                  <p className="curation-item-reason">{item.reason || t("No reason recorded", "未記錄理由")}</p>
                </div>
              </article>
            ))}
          </section>
          </div>
          </>
        )}
      </section>

      {items.length > 0 && <>
      <section className="curation-subset-panel" aria-label={t("Export as YOLO subset", "匯出 YOLO 子集")}>
        <div className="curation-subset-heading">
          <div>
            <h2>{t("Export as YOLO subset", "匯出 YOLO 子集")}</h2>
            <p>{t("Uses the current source filter. Object selections export their original image and full annotations.", "依目前來源篩選匯出。選取物件時會匯出原始影像及完整標註。")}</p>
          </div>
          <span>{t(`${visibleItems.length} selected item(s)`, `已選 ${visibleItems.length} 筆`)}</span>
        </div>
        <div className="curation-subset-controls">
          <label className="curation-subset-destination">
            <span>{t("Destination folder", "目的資料夾")}</span>
            <input aria-label={t("Subset destination folder", "子集的目的資料夾")} data-testid="curation-subset-destination"
              value={api.folderTitle(subsetDestination)} readOnly={subsetDestination.startsWith("@nativeapp-folder:")}
              onChange={(event) => { setSubsetDestination(event.target.value); setSubsetDestinationGrantId(null); }}
              placeholder="/path/to/output" />
            <small className="curation-subset-field-note">{t("Choose a destination outside the source datasets. Existing files follow the selected policy.", "請選擇來源資料集以外的目的資料夾；目的地已有檔案時會依下方設定處理。")}</small>
          </label>
          <label>
            <span>{t("Image handling", "影像輸出方式")}</span>
            <select aria-label={t("Subset image handling", "子集的影像輸出方式")} value={subsetMode} onChange={(event) => setSubsetMode(event.target.value as CurationSubsetOptions["mode"])}>
              <option value="copy">{t("Copy images (recommended)", "複製影像（建議）")}</option>
              <option value="symlink">{t("Create symlinks", "建立符號連結")}</option>
              <option value="manifest-only">{t("Manifest only", "只匯出清單")}</option>
            </select>
            <small className="curation-subset-field-note">{subsetMode === "copy"
              ? t("Copies the images and uses additional disk space.", "會複製影像，並占用額外磁碟空間。")
              : subsetMode === "symlink"
                ? t("Saves space, but links stop working if source files move and may be blocked by folder permissions.", "可節省空間；來源檔案移動後連結會失效，也可能受資料夾權限限制。")
                : t("Writes the manifest without copying or linking image files.", "只輸出清單，不複製或連結影像檔。")}</small>
          </label>
          <label>
            <span>{t("Existing destination files", "目的地已有同名檔案時")}</span>
            <select aria-label={t("Subset collision policy", "子集同名檔處理方式")} value={subsetOnExists} onChange={(event) => setSubsetOnExists(event.target.value as CurationSubsetOptions["on_exists"])}>
              <option value="skip">{t("Skip", "略過")}</option>
              <option value="rename">{t("Rename with a number", "加上流水號")}</option>
              <option value="overwrite">{t("Overwrite", "覆寫")}</option>
            </select>
            <small className="curation-subset-field-note">{subsetOnExists === "skip"
              ? t("Existing files are left unchanged.", "保留目的地已有檔案，不覆寫。")
              : subsetOnExists === "rename"
                ? t("Add a number to each conflicting filename.", "遇到同名檔時自動加上流水號。")
                : t("Replace matching files in the destination.", "以匯出檔案取代目的地的同名檔。")}</small>
          </label>
          <div className="curation-subset-buttons">
            <button type="button" data-testid="curation-subset-choose-folder" onClick={() => void chooseSubsetDestination()}>{t("Choose output folder", "選擇輸出資料夾")}</button>
            <button type="button" className="primary" data-testid="curation-subset-export-button" disabled={busy || subsetPreviewLoading || !visibleItems.length || !subsetRequest.destination || !subsetPreview} onClick={() => void exportSubset()}>{t("Export subset", "匯出子集")}</button>
          </div>
        </div>
        <p className="curation-handoff-help">{t("Output includes images, labels, classes.txt, data.yaml and a manifest. The original dataset is not modified.", "輸出包含影像、標註、classes.txt、data.yaml 與清單；不會修改原始資料集。")}</p>
        <div className="curation-subset-preview" role="status" data-testid="curation-subset-preflight">
          {subsetPreviewLoading ? <strong>{t("Checking the export set…", "正在檢查匯出內容…")}</strong>
            : subsetPreview ? <strong>{t(
              `Will process ${subsetPreview.selected} item(s) → ${subsetPreview.available} available image(s), ${subsetPreview.unique_images} unique after SHA-256 deduplication, and ${subsetPreview.label_files} label file(s).`,
              `將處理 ${subsetPreview.selected} 筆 → ${subsetPreview.available} 張來源影像；SHA-256 去重後 ${subsetPreview.unique_images} 張、${subsetPreview.label_files} 個標註檔。`,
            )}</strong>
              : <strong>{subsetPreviewError || t("Choose a destination folder to preview this export.", "請選擇目的資料夾以預覽匯出內容。")}</strong>}
          {subsetPreviewError && <span role="alert">{t("Export preview failed:", "匯出預檢失敗：")} {subsetPreviewError}</span>}
          {subsetPreview && <span>{t(
            `${subsetPreview.deduplicated} duplicate item(s) merged · ${subsetPreview.object_items} object selection(s). Non-YOLO annotations are preserved in their original format.`,
            `合併重複項目 ${subsetPreview.deduplicated} 筆 · 物件選取 ${subsetPreview.object_items} 筆。非 YOLO 標註會保留原始格式。`,
          )}</span>}
          {subsetPreview?.missing ? <span role="alert">{t(
            `${subsetPreview.missing} source image(s) are missing or unreadable: ${subsetPreview.missing_filenames.slice(0, 5).join(", ")}${subsetPreview.missing > 5 ? "…" : ""}`,
            `${subsetPreview.missing} 張來源影像遺失或無法讀取：${subsetPreview.missing_filenames.slice(0, 5).join("、")}${subsetPreview.missing > 5 ? "…" : ""}`,
          )}</span> : null}
          {subsetPreview?.corrupt ? <span role="alert">{t(`${subsetPreview.corrupt} unreadable image(s): `, `${subsetPreview.corrupt} 張影像無法讀取：`)}{subsetPreview.corrupt_filenames.join("、")}</span> : null}
          <span>{t("This is a deliberately selected, non-random subset. Use an independent hold-out set for evaluation.", "這是刻意挑選的非隨機子集；評估請使用獨立的 hold-out 資料。")}</span>
        </div>
        {subsetReport && <SubsetExportIssues report={subsetReport} />}
      </section>

      </>}
      </>}

      {view === "feedback" && <section className="curation-subset-panel labeling-readback" aria-labelledby="labeling-feedback-inbox-heading" data-testid="labeling-readback-panel">
        <div className="curation-subset-heading">
          <div>
            <h2 id="labeling-feedback-inbox-heading" ref={feedbackTitle} tabIndex={-1}>{t("Returned annotation batches", "標註回傳批次")}</h2>
            <p>{t("Refresh after the annotator exports results. Read-back matches images by SHA-256, records corrections locally, and never edits the source dataset.", "標註人員匯出後請重新整理。LV 以 SHA-256 配對影像，並把修正記在本機。")}</p>
          </div>
          <button type="button" data-testid="refresh-labeling-inbox" className="secondary-action"
            disabled={busy || inboxLoading || !!readbackBusyId} onClick={() => setInboxStatus("loading")}>
            {inboxLoading ? t("Loading batches…", "正在載入批次…")
              : inboxStatus === "error" ? t("Retry loading batches", "重試載入批次")
                : t("Refresh inbox", "重新整理批次")}
          </button>
        </div>
        {inboxStatus === "error" && (
          <div className="labeling-readback-warning" data-testid="labeling-inbox-error" role="alert">
            {readbackAudit || handoffs.length > 0
              ? t("Could not refresh Labeling feedback. Showing the last loaded data.", "無法重新整理標註回饋。下方顯示上次載入的資料。")
              : t("Could not load Labeling feedback. Please retry.", "無法載入標註回饋，請重試。")}
          </div>
        )}
        {!currentRunId && <div className="labeling-readback-warning" role="status">{t("Load the matching dataset in Visualize before applying labels.", "請先在資料探索載入對應的資料集，再套用標註。")}</div>}
        {handoffs.length > 0 && <div className="labeling-readback-controls">
          <label htmlFor="labeling-readback-batch">{t("Returned batch", "送出批次")}
            <select id="labeling-readback-batch" data-testid="labeling-readback-batch" value={selectedReadback?.handoff_id ?? ""}
              disabled={!readbackBatches.length || inboxLoading || !!readbackBusyId}
              onChange={(event) => setSelectedReadbackId(event.target.value)}>
              {readbackBatches.map((handoff) => <option key={handoff.handoff_id} value={handoff.handoff_id}>
                {handoff.source} · {handoff.task} · {handoff.created_at} · {handoff.n_annotated ?? 0}/{handoff.n_total ?? 0}
              </option>)}
            </select>
          </label>
          <span>{t(`Labeled ${selectedReadback?.n_annotated ?? 0} / ${selectedReadback?.n_total ?? 0}`, `已標註 ${selectedReadback?.n_annotated ?? 0} / ${selectedReadback?.n_total ?? 0}`)}</span>
          <button type="button" className="workspace-primary" data-testid="labeling-readback-apply"
            disabled={!currentRunId || !selectedReadback || !selectedReadback.n_annotated || inboxLoading || !!readbackBusyId}
            onClick={() => selectedReadback && void applyReadback(selectedReadback)}>
            {readbackBusyId ? t("Applying…", "處理中…") : t("Apply read-back results", "套用讀回結果")}
          </button>
        </div>}
        {handoffs.length > 0 && !readbackBatches.length && <div className="curation-empty" role="status">{t("All returned batches have been applied.", "所有回傳批次都已套用。")}</div>}
        {handoffs.length === 0 && inboxStatus === "ready" && <div className="curation-empty labeling-readback-empty" data-testid="labeling-inbox-empty">
          <strong>{t("No Labeling batches have been sent yet.", "目前沒有任何送出紀錄。")}</strong>
          <p>{t("Send a batch to Labeling from Visualize and it will appear here.", "到資料探索選取樣本並送到 Labeling，批次就會顯示在這裡。")}</p>
          <button type="button" className="workspace-secondary" onClick={onOpenVisualize}>{t("Open Visualize", "前往資料探索")}</button>
        </div>}
        {handoffs.length > 0 && (
          <div className="labeling-handoff-list">
            {handoffs.map((handoff) => (
              <Fragment key={handoff.handoff_id}>
                <article className="labeling-handoff-row" data-testid="labeling-handoff-row">
                  <div>
                    <strong>{handoff.source} · {handoff.task}</strong>
                    <span>{handoff.created_at} · {handoff.n_annotated ?? 0}/{handoff.n_total ?? 0} {t("labeled", "已標註")} · {
                      handoff.status === "read_back" ? t(handoff.status, "已讀回")
                        : handoff.status === "exported" ? t("Exported, ready for read-back", "已匯出，待讀回")
                        : handoff.status === "annotating" ? t(handoff.status, "標註中") : t(handoff.status, "已送出")}
                      {handoff.status !== "read_back" && !!handoff.n_applied && t(
                        ` · ${handoff.n_applied} applied`, ` · 已套用 ${handoff.n_applied} 筆`,
                      )}
                    </span>
                    <code>{handoff.handoff_id}</code>
                  </div>
                  <div className="labeling-handoff-actions">
                    {(handoff.status === "read_back" || !!handoff.n_applied || batchesWithChanges.has(handoff.handoff_id)) && (
                      <button type="button" aria-expanded={batchHistoryId === handoff.handoff_id}
                        aria-controls={batchHistoryId === handoff.handoff_id ? "labeling-batch-history" : undefined}
                        onClick={() => setBatchHistoryId((selected) => selected === handoff.handoff_id ? "" : handoff.handoff_id)}>
                        {t("View batch changes", "查看批次變更")}
                      </button>
                    )}
                    {handoff.can_recover_round && <button type="button" data-testid={`labeling-recover-${handoff.handoff_id}`}
                      disabled={inboxLoading || !!readbackBusyId} onClick={() => void recoverReadbackRound(handoff.handoff_id)}>
                      {t("Recover as a new round", "補掛為新回合")}
                    </button>}
                  </div>
                </article>
                {batchHistoryId === handoff.handoff_id && (
                  <section className="labeling-readback-audit" id="labeling-batch-history" data-testid="labeling-batch-history"
                    aria-labelledby="labeling-batch-history-heading">
                    <div className="labeling-readback-audit-heading" id="labeling-batch-history-heading">
                      <strong>{t(`Batch changes · ${handoff.handoff_id}`, `批次變更 · ${handoff.handoff_id}`)}</strong>
                    </div>
                    {batchChanges.length > 0 ? <ReadbackChangesTable events={batchChanges} /> : (
                      <p>{t("There are no label changes recorded for this batch.", "這個批次沒有標籤變更紀錄。")}</p>
                    )}
                  </section>
                )}
              </Fragment>
            ))}
          </div>
        )}
      </section>}

      {view === "feedback" && <section className="active-learning-timeline" aria-labelledby="active-learning-heading" data-testid="active-learning-timeline">
        <header className="active-learning-heading">
          <div>
            <div className="eyebrow">{t("LEARNING HISTORY", "學習歷程")}</div>
            <h2 id="active-learning-heading">{t("Active-learning rounds", "主動學習回合")}</h2>
            <p>{t("Durable local history of sent batches, read-back counts, and manually recorded metrics.", "本機保存的送標批次、讀回計數與手動記錄的指標。")}</p>
          </div>
          <button type="button" className="secondary-action" disabled={busy} onClick={() => void refreshRounds()}>{t("Refresh rounds", "重新整理回合")}</button>
        </header>
        {orphanEventCount > 0 && (
          <p className="labeling-readback-warning" role="status" data-testid="active-learning-orphan-events">
            {t(`${orphanEventCount} event(s) reference a missing round.`, `有 ${orphanEventCount} 筆事件指向不存在的回合。`)}
          </p>
        )}
        {rounds.length === 0 ? (
          <div className="curation-empty" data-testid="active-learning-empty">{t("No rounds yet. Sending a Labeling batch starts one.", "目前沒有回合。送出標註批次即可建立。")}</div>
        ) : (
          <>
            {metricNames.length > 0 && (
              <div className="active-learning-curve" data-testid="active-learning-curve">
                <div className="active-learning-curve-heading">
                  <strong>{t("Learning curve · cumulative labeled images", "學習曲線 · 累計標註影像數")}</strong>
                  <label><span>{t("Metric", "指標")}</span><select aria-label={t("Learning curve metric", "學習曲線指標")} value={activeCurveMetric} onChange={(event) => setCurveMetric(event.target.value)}>{metricNames.map((name) => <option key={name} value={name}>{name}</option>)}</select></label>
                </div>
                {curvePoints.length < 2 ? <p>{t("Record this metric in at least two rounds to draw a curve.", "至少在兩個回合記錄相同指標，即可繪製曲線。")}</p>
                  : <LearningCurve metric={activeCurveMetric} points={curvePoints} />}
                {curveAdvice && <p className="active-learning-advice" data-testid="active-learning-advice"><strong>停止建議：</strong>{curveAdvice.reason}</p>}
                <p className="active-learning-curve-note">{t("Probe metrics show trends. Use an independent hold-out set to evaluate performance and decide when to stop labeling.", "探測指標僅供趨勢參考。請用獨立測試集確認成效，再決定何時停止標註。")}</p>
              </div>
            )}
            <p className="active-learning-discipline">{t("Probe results need enough labeled examples in every class. A low-sample warning does not add any metric to the ledger. Plateau advice is informational and never stops a workflow automatically.", "各類別都要有足夠的標註樣本，才能記錄探測指標。學習曲線趨緩時，系統提供建議，標註流程可繼續進行。")}</p>
            <div className="active-learning-cards">
              {[...rounds].reverse().map((round) => {
                const metricDraft = metricDrafts[round.round_id] ?? { name: "", value: "0" };
                return (
                <article className="active-learning-card" key={round.round_id} data-testid="active-learning-round">
                  <div><strong>{round.round_id}</strong><span>{t("Strategy", "策略")} · {round.strategy || "—"}</span></div>
                  <p>{t(`Sent ${round.n_sent} · Read back ${round.n_labeled} · Changed ${round.n_changed}`, `已送出 ${round.n_sent} 筆・已讀回 ${round.n_labeled} 筆・已更新 ${round.n_changed} 筆`)}</p>
                  {round.metrics.length > 0 && <p>{t("Metrics", "指標")} · {round.metrics.map((metric) => `${metric.name}=${metric.value ?? "—"}`).join(" · ")}</p>}
                  <form className="active-learning-metric-form" onSubmit={(event) => { event.preventDefault(); void addRoundMetric(round.round_id); }}>
                    <label><span>{t("Metric name", "指標名稱")}</span>
                      <input aria-label={`${t("Metric name", "指標名稱")} ${round.round_id}`} value={metricDraft.name} maxLength={128}
                        onChange={(event) => setMetricDrafts((current) => ({ ...current, [round.round_id]: { ...metricDraft, name: event.target.value } }))}
                        placeholder={t("e.g. accuracy", "例如 accuracy")} />
                    </label>
                    <label><span>{t("Value", "數值")}</span>
                      <input aria-label={`${t("Metric value", "指標數值")} ${round.round_id}`} type="number" step="any" value={metricDraft.value}
                        onChange={(event) => setMetricDrafts((current) => ({ ...current, [round.round_id]: { ...metricDraft, value: event.target.value } }))} />
                    </label>
                    <button type="submit" disabled={busy || !metricDraft.name.trim() || !Number.isFinite(Number(metricDraft.value))}>{t("Add metric", "新增指標")}</button>
                  </form>
                  {round.evaluations.map((evaluation) => (
                    <details className="active-learning-evaluation-report" data-testid="active-learning-evaluation-report" key={evaluation.evaluation_id}>
                      <summary>{t("Detection evaluation", "偵測評估")} · {(evaluation.summary.overall.recall * 100).toFixed(1)}% {t("recall", "召回率")}</summary>
                      <p>
                        {t("Precision", "精確率")} {(evaluation.summary.overall.precision * 100).toFixed(1)}% ·
                        FN {evaluation.summary.overall.fn} · FP {evaluation.summary.overall.fp} ·
                        {t("Consensus GT", "共識標註")} {evaluation.summary.consensus_gt_count ?? t("not provided", "未提供")} ·
                        {t("Gray GT", "灰帶標註")} {evaluation.summary.gray_gt_count}
                      </p>
                      <p>
                        IoU {evaluation.parameters.iou_thresh.toFixed(2)} ·
                        {t("confidence", "信心值")} ≥ {evaluation.parameters.conf_thresh.toFixed(2)} ·
                        {evaluation.parameters.class_aware ? t("class-aware", "區分類別") : t("class-agnostic", "不區分類別")} ·
                        {t(`${evaluation.summary.image_count} GT images`, `${evaluation.summary.image_count} 張標註影像`)} ·
                        {t(`${evaluation.summary.prediction_image_count} prediction images`, `${evaluation.summary.prediction_image_count} 張預測影像`)}
                      </p>
                      {evaluation.summary.per_class.length > 0 && (
                        <div className="active-learning-evaluation-table-wrap">
                          <table className="active-learning-evaluation-table">
                            <thead><tr><th>{t("Class", "類別")}</th><th>{t("Recall", "召回率")}</th><th>{t("Precision", "精確率")}</th><th>FN</th><th>FP</th></tr></thead>
                            <tbody>{evaluation.summary.per_class.map((item) => (
                              <tr key={item.class_name}>
                                <th scope="row">{item.class_name}</th>
                                <td>{(item.recall * 100).toFixed(1)}%</td>
                                <td>{(item.precision * 100).toFixed(1)}%</td>
                                <td>{item.fn}</td>
                                <td>{item.fp}</td>
                              </tr>
                            ))}</tbody>
                          </table>
                        </div>
                      )}
                      {evaluation.summary.warnings.length > 0 && <p role="note">{t("Warnings:", "提醒")} {evaluation.summary.warnings.join(", ")}</p>}
                    </details>
                  ))}
                  <button type="button" data-testid={`active-learning-probe-${round.round_id}`} disabled={!currentRunId || !!probeBusyRoundId} onClick={() => void runProbe(round.round_id)}>
                    {probeBusyRoundId === round.round_id ? t("Running probe…", "正在執行探測評估…") : t("Run probe evaluation", "執行探測評估")}
                  </button>
                </article>
              );})}
            </div>
          </>
        )}
      </section>}
      {view === "feedback" && readbackAudit && (
        <section className="labeling-readback-audit" data-testid="labeling-readback-audit">
          <div className="labeling-readback-audit-heading">
            <strong>{t(`${readbackAudit.summary.n_images} corrected image(s) · ${readbackAudit.summary.n_events} audit event(s)`, `已修正 ${readbackAudit.summary.n_images} 張影像 · ${readbackAudit.summary.n_events} 筆事件`)}</strong>
            <div className="labeling-handoff-actions">
              <button type="button" disabled={busy || !readbackAudit.summary.n_events} onClick={() => void exportReadbackAudit()}>{t("Export correction CSV", "匯出標註修正 CSV")}</button>
              <button type="button" data-testid="export-readback-version" disabled={busy || !readbackAudit.summary.n_events} onClick={() => void exportReadbackAudit(true)}>{t("Save correction version", "建立修正版本")}</button>
            </div>
          </div>
          {auditEvents.length > 0 && (
            <details className="curation-subset-preview" data-testid="labeling-correction-log">
              <summary>{t("Correction log", "變更日誌")}</summary>
              <ReadbackChangesTable events={auditEvents.slice(0, visibleAuditCount)} />
              {auditEvents.length > visibleAuditCount && (
                <div className="labeling-readback-audit-heading">
                  <span>{t(`Showing ${visibleAuditCount} of ${auditEvents.length}`, `顯示 ${visibleAuditCount}／${auditEvents.length} 筆`)}</span>
                  <button type="button" onClick={() => setVisibleAuditCount((count) => count + auditPageSize)}>
                    {t("Show older changes", "顯示較早的變更")}
                  </button>
                </div>
              )}
            </details>
          )}
        </section>
      )}
    </main>
  );
}

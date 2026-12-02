import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  api,
  type DetectorAttributionContext,
  type DetectorAttributionJob,
  type DetectorAttributionSettings,
} from "./api";
import { useUiLanguage } from "./UiLanguage";
import DetectorAttributionAssessment from "./DetectorAttributionAssessment";
import DetectorHeatmapRegion, { type HeatmapRoi } from "./DetectorHeatmapRegion";

export type DetectorCaseSection = "comparison" | "models" | "experiment";

type MaskDraft = { base64: string; sha256: string };

type OcclusionRow = {
  fraction: number;
  fill_method?: string;
  role?: string;
  control?: number;
  unavailable?: boolean;
  available_controls?: number;
  requested_controls?: number;
  fixed_scalar?: number;
  fixed_score_drop?: number;
  rematched_detection?: { class: string; score: number } | null;
  modified_image?: string;
};

type AttributionResult = {
  status?: string;
  legend?: string;
  limitation?: string;
  correspondence?: { scope?: string };
  historical_parity?: { status?: string };
  faithfulness?: { status?: string; reason?: string; baseline_scalar?: number; rows?: OcclusionRow[]; limitation?: string };
  localization?: { status?: string; reason?: string; pointing_hit?: boolean; positive_mass_in_mask?: number };
  randomization_sanity?: unknown;
  layer?: unknown;
  target?: unknown;
  compute_id?: string;
  forward_parity?: unknown;
  asset_names?: string[];
};

type DiagnosticsProps = {
  caseId: string;
  regionId?: string;
  onReturn: (sourceId?: string, section?: DetectorCaseSection, comparison?: { itemId: string; evidenceId: string }) => void;
};

const fractionPresets = { standard: [0.1, 0.25, 0.5], small: [0.02, 0.05, 0.1] };
const noFractions: number[] = [];

function activeJob(job?: DetectorAttributionJob): boolean {
  return job?.state === "queued" || job?.state === "running";
}

function putJob(jobs: DetectorAttributionJob[], job: DetectorAttributionJob) {
  return jobs.some((item) => item.id === job.id)
    ? jobs.map((item) => item.id === job.id ? job : item)
    : [job, ...jobs];
}

function errorText(reason: unknown, fallback: string): string {
  return reason instanceof Error ? reason.message : fallback;
}

async function readMask(file: File): Promise<MaskDraft> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 8192) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 8192));
  }
  return {
    base64: btoa(binary),
    sha256: Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, "0")).join(""),
  };
}

function score(value?: number) {
  return Number.isFinite(value) ? value?.toFixed(5) : "—";
}

function AttributionEvidence({ caseId, regionId, job, onSave, saving, historical }: {
  caseId: string;
  regionId: string;
  job: DetectorAttributionJob;
  onSave: () => void;
  saving: boolean;
  historical: boolean;
}) {
  const { t } = useUiLanguage();
  const [opacity, setOpacity] = useState(0.45);
  const [modifiedAsset, setModifiedAsset] = useState("");
  const result = job.result as AttributionResult;
  const paths = new Set(result.asset_names ?? []);
  const artifact = (name: string, alpha?: number) => api.detectorAttributionArtifactUrl(caseId, regionId, job.id, name, alpha);
  const measured = result.faithfulness?.status === "measured";
  const occlusions = result.faithfulness?.rows ?? [];
  const variants = occlusions.flatMap((row) => {
    const name = row.modified_image;
    return name && paths.has(name) && name.startsWith("perturbations/") ? [{ name, row }] : [];
  });
  const variant = variants.find((item) => item.name === modifiedAsset) ?? variants[0];
  const recipe = job.settings;
  const fractionText = recipe.fractions.map((portion) => `${Math.round(portion * 100)}%`).join("、");
  const parity = result.historical_parity?.status;
  const parityLabel = parity === "matched"
    ? t("Matched", "相符")
    : parity === "mismatched" ? t("Mismatch", "有差異") : t("Unverified", "尚未驗證");
  const localizationReason = result.localization?.reason === "mask 無前景或沒有正向 attribution"
    ? t("The mask has no foreground or the heatmap has no positive attribution.", "遮罩沒有前景像素，或此次熱圖沒有正向歸因。")
    : result.localization?.reason || t("A source-aligned ground-truth mask is required.", "定位驗證需要與原圖對齊的真值遮罩。");

  function methodLabel(method: string) {
    return method === "signed" ? t("Positive and negative contributions", "正負貢獻診斷")
      : t("Positive Grad-CAM contributions", "Grad-CAM 正向貢獻");
  }

  function occlusionLabel(row: OcclusionRow) {
    return row.role === "attribution" ? t("Highlighted area", "熱區") : t(`Shape-matched control ${row.control ?? ""}`, `同形狀對照 ${row.control ?? ""}`);
  }

  return <section className="diagnostic-explanation-result" aria-labelledby="detector-attribution-result-heading">
    <h2 id="detector-attribution-result-heading">{t("Analysis result", "分析結果")}</h2>
    {historical && <p className="diagnostic-reference-status diagnostic-status-stale" role="status" data-testid="detector-attribution-stale">
      {t("These results use the saved analysis settings or an earlier model revision. Run a new analysis to use the current settings.", "以下保留歷史結果。若要使用目前設定，請重新分析。")}
    </p>}
    <dl className="diagnostic-reference-details" data-testid="detector-attribution-recipe">
      <div><dt>{t("Saved heatmap method", "本次熱圖方式")}</dt><dd>{methodLabel(recipe.method)}</dd></div>
      <div><dt>{t("Target score", "解釋分數")}</dt><dd>{recipe.scalar === "class" ? t("Class score", "僅類別分數") : t("Detection confidence", "偵測框分數")}</dd></div>
      <div><dt>{t("Occlusion fractions and controls", "遮擋比例與對照數")}</dt><dd>{fractionText || t("None", "未執行")} {fractionText && `· ${recipe.controls}`}</dd></div>
      {recipe.mask_sha256 && <div><dt>{t("Ground-truth mask SHA-256", "定位真值遮罩 SHA-256")}</dt><dd><code>{recipe.mask_sha256}</code></dd></div>}
      <div><dt>{t("Weight randomization check", "權重隨機化檢查")}</dt><dd>{recipe.randomization ? t("Enabled", "已啟用") : t("Off", "未啟用")}</dd></div>
    </dl>
    {result.legend && <p>{result.legend}</p>}
    {result.status && result.status !== "ok" && <p className="diagnostic-reference-status diagnostic-status-stale" role="status">
      {result.status === "zero_gradient" ? t("The target gradient is zero.", "目標梯度為零。")
        : result.status === "no_positive_attribution" ? t("No positive attribution was found.", "沒有正向歸因。") : result.status}
    </p>}
    <div className="diagnostic-evidence-layout">
      {paths.has("model_input.png") && <figure className="diagnostic-source-preview">
        <img src={artifact("model_input.png")} alt={t("Actual model input", "實際模型輸入")} />
        <figcaption>{t("Actual model input", "實際模型輸入")}</figcaption>
      </figure>}
      {paths.has("overlay.png") && <figure className="diagnostic-source-preview">
        <img src={artifact("overlay.png", opacity)} alt={t("Detector target attribution", "指定框分數的模型歸因")} />
        <figcaption>{t("Detector target attribution", "指定框分數的模型歸因")}</figcaption>
        <label>{t("Heatmap opacity", "熱圖透明度")} <output>{opacity.toFixed(2)}</output>
          <input type="range" aria-label={t("Heatmap opacity", "熱圖透明度")} min={0} max={1} step={0.05} value={opacity} onChange={(event) => setOpacity(Number(event.target.value))} />
        </label>
      </figure>}
    </div>
    {result.limitation && <p className="field-note">{result.limitation}</p>}
    <p>{t("Paired model correspondence", "配套模型對齊")} · {result.correspondence?.scope || t("Unverified", "尚未驗證")}</p>
    <p>{t("Historical deployment replay", "歷史部署重播")} · {parityLabel}</p>
    {result.faithfulness && <details className="diagnostic-warnings" open>
      <summary>{t("Occlusion and random controls", "遮擋與隨機對照結果")}</summary>
      {measured ? <>
        <p>{t("The fixed target score tracks the original detection. Rematched boxes are shown separately.", "原目標分數追蹤分析時指定的框。重新匹配的框另列。")}</p>
        <p>{t("Baseline fixed target score", "原始固定目標分數")} · {score(result.faithfulness.baseline_scalar)}</p>
        <div className="fp-ext-table-wrap"><table className="fp-ext-table">
          <thead><tr><th>{t("Fraction", "遮擋比例")}</th><th>{t("Fill", "填補方式")}</th><th>{t("Region", "區域")}</th>
            <th>{t("Fixed target score", "原目標分數")}</th><th>{t("Score drop", "分數下降")}</th><th>{t("Rematched detection", "重新匹配框")}</th></tr></thead>
          <tbody>{occlusions.map((row, index) => <tr key={index}>
            <td>{Math.round(row.fraction * 100)}%</td><td>{row.fill_method === "constant" ? t("Constant", "固定值") : row.fill_method === "blur" ? t("Blur", "模糊") : row.fill_method || "—"}</td>
            {row.unavailable ? <td colSpan={4}>{t("Available shape-matched controls", "可用同形狀對照")} {row.available_controls ?? 0} / {row.requested_controls ?? 0}</td> : <>
              <td>{occlusionLabel(row)}</td><td>{score(row.fixed_scalar)}</td><td>{score(row.fixed_score_drop)}</td>
              <td>{row.rematched_detection ? `${row.rematched_detection.class} ${score(row.rematched_detection.score)}` : t("None found", "未找到")}</td>
            </>}
          </tr>)}</tbody>
        </table></div>
        {result.faithfulness.limitation && <p>{result.faithfulness.limitation}</p>}
        {variant && <label>{t("Inspect the modified image", "檢查實際遮擋圖片")}
          <select value={variant.name} onChange={(event) => setModifiedAsset(event.target.value)}>
            {variants.map(({ name, row }) => <option key={name} value={name}>{Math.round(row.fraction * 100)}% · {row.fill_method} · {occlusionLabel(row)}</option>)}
          </select>
          <img className="fp-ext-input-preview" src={artifact(variant.name)} alt={t("Modified image used for inference", "真正送入前處理的遮擋圖")} />
        </label>}
      </> : <p>{result.faithfulness.reason || t("No measured occlusion controls.", "尚無有效遮擋對照。")}</p>}
    </details>}
    <p data-testid="detector-attribution-localization">{t("Ground-truth mask comparison", "定位真值對照")} · {result.localization?.status === "measured" ?
      <>{t("Pointing hit", "命中定位")} {result.localization.pointing_hit ? t("Yes", "是") : t("No", "否")} · {t("Positive mass inside the mask", "遮罩內正向歸因占比")} {score(result.localization.positive_mass_in_mask)}</>
      : localizationReason}</p>
    <details className="diagnostic-warnings diagnostic-metadata">
      <summary>{t("Localization and compute parameters", "定位與計算參數")}</summary>
      <pre>{JSON.stringify({
        localization: result.localization, randomization_sanity: result.randomization_sanity,
        layer: result.layer, target: result.target, compute_id: result.compute_id, forward_parity: result.forward_parity,
      }, null, 2)}</pre>
    </details>
    <div className="diagnostic-export-actions">
      <a href={api.detectorAttributionEvidenceZipUrl(caseId, regionId, job.id)} download>{t("Download complete heatmap evidence", "下載完整熱圖證據包")}</a>
      {job.published_evidence_id ? <span role="status">{t("Saved case evidence", "已保存為案件證據")} · {job.published_evidence_id}</span>
        : <button type="button" onClick={onSave} disabled={saving}>{historical ? t("Save historical analysis to the case", "保存歷史分析為案件證據") : t("Save to case evidence", "保存為案件證據")}</button>}
    </div>
  </section>;
}

export default function DetectorDiagnosticsWorkspace({ caseId, regionId, onReturn }: DiagnosticsProps) {
  const { t } = useUiLanguage();
  const [context, setContext] = useState<DetectorAttributionContext>();
  const [jobs, setJobs] = useState<DetectorAttributionJob[]>([]);
  const [jobId, setJobId] = useState("");
  const [method, setMethod] = useState<DetectorAttributionSettings["method"]>("positive");
  const [checks, setChecks] = useState(true);
  const [preset, setPreset] = useState<keyof typeof fractionPresets>("standard");
  const [controls, setControls] = useState("3");
  const [scalar, setScalar] = useState<DetectorAttributionSettings["scalar"]>("confidence");
  const [randomization, setRandomization] = useState(false);
  const [mask, setMask] = useState<MaskDraft>();
  const [maskBusy, setMaskBusy] = useState(false);
  const [maskFailed, setMaskFailed] = useState(false);
  const maskRequest = useRef(0);
  const maskInput = useRef<HTMLInputElement>(null);
  const [mode, setMode] = useState<"detector" | "comparison">("detector");
  const [contextAttempt, setContextAttempt] = useState(0);
  const [loading, setLoading] = useState(Boolean(regionId));
  const [busy, setBusy] = useState(false);
  const [contextError, setContextError] = useState("");
  const [actionError, setActionError] = useState("");
  const [jobReadFailed, setJobReadFailed] = useState(false);
  const [pollAttempt, setPollAttempt] = useState(0);
  const job = jobs.find((item) => item.id === jobId);
  const polling = activeJob(job);
  const needsResult = job?.state === "succeeded" && !job.result;
  const selectedFractions = checks ? fractionPresets[preset] : noFractions;
  const currentControls = Number(controls);
  const validControls = Number.isInteger(currentControls) && currentControls >= 1 && currentControls <= 10;
  const historicalRevision = context?.profile?.latest_revision != null && context.profile.latest_revision !== context.profile.revision;
  const priorTarget = job?.result?.target_identity;
  const priorRun = job?.result?.run_id;
  const targetChanged = (typeof priorRun === "string" && priorRun !== context?.run_id)
    || (typeof priorTarget === "string" && context && "target_identity" in context
      && typeof context.target_identity === "string" && priorTarget !== context.target_identity);
  const historical = Boolean(job && (targetChanged || historicalRevision || job.settings.method !== method || job.settings.scalar !== scalar
    || job.settings.controls !== currentControls || job.settings.randomization !== randomization
    || job.settings.fractions.join(",") !== selectedFractions.join(",") || (job.settings.mask_sha256 ?? undefined) !== mask?.sha256));

  useEffect(() => {
    if (!regionId) return;
    let current = true;
    api.detectorAttributionContext(caseId, regionId).then((response) => {
      if (!current) return;
      setContext(response);
      setJobs(response.jobs);
      setJobId((previous) => response.jobs.some((item) => item.id === previous) ? previous : response.jobs[0]?.id ?? "");
    }).catch((reason: unknown) => {
      if (current) setContextError(errorText(reason, "無法載入外部 YOLO 診斷。"));
    }).finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, [caseId, regionId, contextAttempt]);

  useEffect(() => {
    if (!regionId || !jobId || (!polling && !needsResult) || busy) return;
    const targetRegionId = regionId;
    let current = true;
    let timer: number | undefined;
    async function poll() {
      try {
        const refreshed = await api.detectorAttributionJob(caseId, targetRegionId, jobId);
        if (!current) return;
        setJobs((items) => putJob(items, refreshed));
        setJobReadFailed(false);
        if (activeJob(refreshed)) timer = window.setTimeout(poll, 900);
      } catch {
        if (current) setJobReadFailed(true);
      }
    }
    if (needsResult) void poll();
    else timer = window.setTimeout(poll, 900);
    return () => { current = false; window.clearTimeout(timer); };
  }, [caseId, regionId, jobId, polling, needsResult, pollAttempt, busy]);

  function refreshContext() {
    setLoading(true);
    setContextError("");
    setActionError("");
    setContextAttempt((value) => value + 1);
  }

  async function changeMask(file?: File) {
    const request = ++maskRequest.current;
    setMask(undefined);
    setActionError("");
    setMaskBusy(Boolean(file));
    setMaskFailed(false);
    if (!file) return;
    try {
      const read = await readMask(file);
      if (request === maskRequest.current) setMask(read);
    } catch (reason) {
      if (request === maskRequest.current) {
        setMaskFailed(true);
        setActionError(errorText(reason, t("Could not read the mask.", "無法讀取真值遮罩。")));
      }
    } finally {
      if (request === maskRequest.current) setMaskBusy(false);
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!context || !regionId || !validControls || maskBusy || maskFailed || polling) return;
    setActionError("");
    setBusy(true);
    try {
      const started = await api.startDetectorAttribution(caseId, regionId, {
        expected_revision: context.case_revision, method, fractions: selectedFractions, controls: currentControls,
        scalar, randomization, mask_base64: mask?.base64,
      });
      setJobs((items) => putJob(items, started));
      setJobReadFailed(false);
      setJobId(started.id);
    } catch (reason) {
      setActionError(errorText(reason, t("Could not start detector attribution.", "無法啟動外部 YOLO 歸因。")));
    } finally {
      setBusy(false);
    }
  }

  async function updateJob(action: "cancel" | "retry") {
    if (!regionId || !job) return;
    setBusy(true);
    setActionError("");
    try {
      const updated = action === "cancel" ? await api.cancelDetectorAttribution(caseId, regionId, job.id)
        : await api.retryDetectorAttribution(caseId, regionId, job.id);
      setJobs((items) => putJob(items, updated));
      setJobReadFailed(false);
      setJobId(updated.id);
    } catch (reason) {
      setActionError(errorText(reason, t("Could not update the analysis job.", "無法更新分析工作。")));
    } finally {
      setBusy(false);
    }
  }

  async function saveEvidence() {
    if (!context || !regionId || !job) return;
    setBusy(true);
    setActionError("");
    try {
      const saved = await api.publishDetectorAttribution(caseId, regionId, job.id, context.case_revision);
      setContext({ ...context, case_revision: saved.case.revision });
      setJobs((items) => putJob(items, { ...job, published_evidence_id: saved.evidence_id }));
    } catch (reason) {
      setActionError(errorText(reason, t("Could not save the case evidence.", "無法保存案件證據。")));
    } finally {
      setBusy(false);
    }
  }

  async function compareHeatmapRegion(roi: HeatmapRoi | null) {
    if (!context || !regionId || !job) return;
    setBusy(true);
    try {
      const selected = await api.prepareDetectorComparisonRegion(caseId, regionId, job.id, {
        expected_revision: context.case_revision, roi,
      });
      onReturn(selected.source_id, "comparison", { itemId: selected.item_id, evidenceId: selected.attribution_evidence_id });
    } finally {
      setBusy(false);
    }
  }

  const jobLabels: Record<DetectorAttributionJob["state"], string> = {
    queued: t("Queued", "等待執行"), running: t("Running", "執行中"), succeeded: t("Completed", "已完成"),
    failed: t("Failed", "失敗"), cancelled: t("Cancelled", "已取消"), interrupted: t("Interrupted", "已中斷"),
  };
  const stage = job?.state === "running" && job.stage !== job.state
    ? (job.stage === "starting worker" ? t("Starting model worker", "正在啟動模型工作程序") : job.stage) : "";
  const source = context?.source;

  return <main className="diagnostics-workspace" aria-labelledby="detector-diagnostics-title" data-testid="detector-attribution-workspace">
    <section className="diagnostics-card">
      <h1 id="detector-diagnostics-title">{t("External YOLO model diagnostics", "外部 YOLO 模型診斷")}</h1>
      <button type="button" className="secondary-action" onClick={() => onReturn(source?.id)}>{t("Return to case", "返回原案件")}</button>
      {!regionId && <p role="status">{t("Choose a saved detection region in the case to open diagnostics.", "請回原案件選擇已保存的偵測區域。")}</p>}
      {loading && <p role="status">{t("Loading the saved target…", "正在載入已保存的目標…")}</p>}
      {contextError && <div className="alert alert-error" role="alert">
        <p>{contextError}</p><button type="button" className="secondary-action" onClick={refreshContext}>{t("Retry loading the target", "重試載入目標")}</button>
      </div>}
      {context && <>
        <p>{context.case_title} · {context.label || t("Unnamed region", "未命名區域")}</p>
        <div className="diagnostics-actions" role="group" aria-label={t("Analysis source", "分析來源")}>
          <button type="button" className="secondary-action" aria-pressed={mode === "detector"} onClick={() => setMode("detector")}>{t("YOLO model attribution", "YOLO 模型歸因")}</button>
          <button type="button" className="secondary-action" aria-pressed={mode === "comparison"} onClick={() => setMode("comparison")}>{t("LV appearance comparison", "LV 輔助對照")}</button>
        </div>
        {mode === "comparison" ? <section className="diagnostic-head-panel">
          <p>{t("LV comparison finds visually similar samples for this region. YOLO attribution uses the selected detection score.", "LV 對照以此區域尋找外觀相近的樣本。YOLO 歸因則追蹤已選偵測框的分數。")}</p>
          <button type="button" className="secondary-action" onClick={() => onReturn(source?.id, "comparison")}>{t("Find comparisons for this region", "以此區域找對照")}</button>
        </section> : <>
          {source && <figure className="diagnostic-source-preview">
            <div className="fp-ext-image-stage" style={{ aspectRatio: `${source.size[0]} / ${source.size[1]}`,
              maxWidth: `${350 * source.size[0] / source.size[1]}px`, marginInline: "auto" }}>
              <img src={api.falsePositiveSourceImageUrl(caseId, source.id)} alt={source.name} />
              <span className="fp-ext-detection-box" aria-hidden="true" style={{ left: `${context.roi[0] * 100}%`, top: `${context.roi[1] * 100}%`,
                width: `${(context.roi[2] - context.roi[0]) * 100}%`, height: `${(context.roi[3] - context.roi[1]) * 100}%` }} />
            </div>
            <figcaption>{source.kind === "screenshot" ? t("Screenshot · may contain marks or resizing", "截圖可能含標記或縮放") : t("Full original image", "完整原圖")} · {t("The box identifies the target score. The model receives the complete image.", "框標示分析目標，模型使用完整影像。")}</figcaption>
          </figure>}
          {context.profile && context.target && <dl className="diagnostic-reference-details" data-testid="detector-attribution-target">
            <div><dt>{t("Saved model profile", "歷史模型設定")}</dt><dd>{context.profile.name} · v{context.profile.revision}</dd></div>
            <div><dt>{t("Detection", "指定偵測框")}</dt><dd>{context.target.class_name} · #{context.target.output_index} · {score(context.target.score)}</dd></div>
            <div><dt>{t("Source SHA-256", "來源 SHA-256")}</dt><dd><code>{source?.sha256 || "—"}</code></dd></div>
          </dl>}
          {historicalRevision && <p className="diagnostic-reference-status diagnostic-status-stale" role="status">
            {t("This detection remains tied to its original model revision. Run inference again in the case to use the latest revision.", "此偵測框仍沿用原始模型版本。若要分析新版，請回案件重新推論並選取新版的框。")}
          </p>}
          {context.availability !== "ready" ? <div className="diagnostic-head-panel" role="status" data-testid="detector-attribution-unavailable">
            <p>{context.message || t("This target has no runnable detector attribution.", "此區域目前沒有可執行的模型歸因。")}</p>
            <button type="button" className="secondary-action" onClick={() => onReturn(source?.id, "models")}>{t("Open external models in the case", "回案件查看外部模型")}</button>
            {context.availability === "gradient_missing" && context.run_id && context.target &&
              <button type="button" className="secondary-action" onClick={() => onReturn(source?.id, "experiment")}>
                {t("Open a controlled experiment for this detection", "以此偵測框執行對照實驗")}
              </button>}
          </div> : <form className="diagnostic-explanation-panel" onSubmit={(event) => void submit(event)}>
            <h2>{t("Attribution settings", "歸因設定")}</h2>
            <div className="diagnostic-explanation-controls">
              <label>{t("Heatmap method", "熱圖方式")}<select value={method} onChange={(event) => setMethod(event.target.value === "signed" ? "signed" : "positive")}>
                <option value="positive">{t("Positive Grad-CAM contributions", "Grad-CAM 正向貢獻")}</option>
                <option value="signed">{t("Positive and negative contributions", "正負貢獻診斷")}</option>
              </select></label>
            </div>
            <label><input type="checkbox" checked={checks} onChange={(event) => setChecks(event.target.checked)} /> {t("Run multiple occlusion fractions with random controls", "同時執行多比例遮擋與隨機對照")}</label>
            <details className="diagnostic-warnings">
              <summary>{t("Localization ground truth and advanced checks", "定位真值與進階檢查")}</summary>
              <div className="diagnostic-explanation-controls">
                <label>{t("Source-aligned defect mask (optional)", "對齊原圖的瑕疵遮罩（選填）")}<input ref={maskInput} type="file" accept="image/png,.png" onChange={(event) => void changeMask(event.target.files?.[0])} /></label>
                <label>{t("Random controls", "隨機對照數")}<input type="number" min={1} max={10} step={1} required value={controls} onChange={(event) => setControls(event.target.value)} /></label>
                <label>{t("Occlusion fractions", "遮擋比例")}<select value={preset} onChange={(event) => setPreset(event.target.value === "small" ? "small" : "standard")}>
                  <option value="standard">{t("Standard · 10%, 25%, 50%", "標準 10%、25%、50%")}</option><option value="small">{t("Smaller · 2%, 5%, 10%", "較小 2%、5%、10%")}</option>
                </select></label>
                <label>{t("Target score", "解釋分數")}<select value={scalar} onChange={(event) => setScalar(event.target.value === "class" ? "class" : "confidence")}>
                  <option value="confidence">{t("Detection confidence", "偵測框分數")}</option>
                  {context.profile?.family?.toLowerCase() === "yolov5" && <option value="class">{t("Class score only", "僅類別分數（不含 objectness）")}</option>}
                </select></label>
              </div>
              {(mask || maskBusy || maskFailed) && <button type="button" className="secondary-action" onClick={() => {
                if (maskInput.current) maskInput.current.value = "";
                void changeMask();
              }}>{t("Clear mask", "清除遮罩")}</button>}
              <p>{t("The mask is optional. Localization validation requires aligned ground truth.", "可直接分析。定位驗證需要對齊原圖的真值遮罩。")}</p>
              <label><input type="checkbox" checked={randomization} onChange={(event) => setRandomization(event.target.checked)} /> {t("Check whether the heatmap depends on model weights (extra computation)", "檢查熱圖是否依賴模型權重（額外計算）")}</label>
            </details>
            <button type="submit" className="run-button diagnostic-explain-run" disabled={busy || maskBusy || maskFailed || polling || !validControls}>{t("Analyze the selected detection", "分析所選框")}</button>
          </form>}
          {actionError && <div className="alert alert-error" role="alert"><p>{actionError}</p>
            <button type="button" className="secondary-action" disabled={loading || busy} onClick={refreshContext}>{t("Reload saved case state", "重新載入案件狀態")}</button>
          </div>}
          {jobs.length > 1 && <label>{t("Saved analysis runs", "已保存的分析工作")}<select value={jobId} onChange={(event) => { setJobReadFailed(false); setJobId(event.target.value); }}>
            {jobs.map((item) => <option key={item.id} value={item.id}>{item.id} · {jobLabels[item.state]}</option>)}
          </select></label>}
          {job && <section className="diagnostic-head-panel" aria-label={t("Analysis job status", "分析工作狀態")}>
            <p role="status" data-testid="detector-attribution-job-state">{jobLabels[job.state]}{stage && ` · ${stage}`}</p>
            {job.error && <p role="alert">{job.error}</p>}
            {polling && <><progress value={Math.min(1, Math.max(0, job.progress))} max={1} />
              <button type="button" className="secondary-action" disabled={busy} onClick={() => void updateJob("cancel")}>{t("Cancel job", "取消工作")}</button></>}
            {jobReadFailed && <p role="alert">{t("Could not update the job state.", "無法更新分析進度。")} <button type="button" className="secondary-action" onClick={() => { setJobReadFailed(false); setPollAttempt((value) => value + 1); }}>{t("Retry status", "重試讀取進度")}</button></p>}
            {(job.state === "failed" || job.state === "interrupted" || job.state === "cancelled") && <button type="button" className="secondary-action" disabled={busy} onClick={() => void updateJob("retry")}>{t("Retry this job", "重試這項工作")}</button>}
          </section>}
          {job?.state === "succeeded" && job.result && regionId && <div key={job.id}>
            <AttributionEvidence caseId={caseId} regionId={regionId} job={job}
              historical={historical} saving={busy} onSave={() => void saveEvidence()} />
            <DetectorAttributionAssessment caseId={caseId} regionId={regionId} jobId={job.id}
              caseRevision={context.case_revision}
              onRevision={(revision) => setContext((state) => state && { ...state, case_revision: revision })} />
            {source && (job.result as AttributionResult).asset_names?.includes("overlay.png") &&
              <DetectorHeatmapRegion imageUrl={api.detectorAttributionArtifactUrl(caseId, regionId, job.id, "overlay.png")}
                sourceSize={source.size} disabled={busy} onCompare={compareHeatmapRegion} />}
          </div>}
        </>}
      </>}
    </section>
  </main>;
}

import { useEffect, useState, type FormEvent } from "react";
import { api, type FalsePositiveExternalRun, type FalsePositiveRegion, type FalsePositiveSource } from "./api";
import {
  falsePositiveExperimentApi,
  type ExperimentCase, type ExperimentJob, type ExperimentMode, type ExperimentRequest,
  type ExperimentResult, type ExperimentRoi, type ExperimentVariant, type PublishedExperiment,
} from "./falsePositiveExperimentApi";
import { useUiLanguage } from "./UiLanguage";
import { caseJobRunning, useCaseJob } from "./useCaseJob";
import "./falsePositiveExperiment.css";

type Props = {
  caseData: ExperimentCase;
  onCaseUpdated: (next: ExperimentCase) => void;
  preferredRunId?: string;
  preferredRegionId?: string;
};
type SliderValues = [string, string, string, string];
type Intervention = Omit<ExperimentRequest, "expected_revision" | "baseline_id" | "target_item_id">;
const operations = {
  list: falsePositiveExperimentApi.list,
  read: falsePositiveExperimentApi.read,
  publish: falsePositiveExperimentApi.publish,
  resultId: (job: ExperimentJob) => job.experiment_id,
  published: (job: ExperimentJob, result: PublishedExperiment) => ({ ...job, experiment_id: result.experiment.id }),
};

function selectedClasses(run: FalsePositiveExternalRun): string[] {
  const configured = run.contract?.class_names;
  if (Array.isArray(configured) && configured.every((entry) => typeof entry === "string")) return configured;
  return [...new Set([...Object.keys(run.prediction.scores ?? {}), ...run.prediction.detections.map((row) => row.class)])];
}

function coords(roi: ExperimentRoi) {
  return roi.map((value) => `${Number((value * 100).toFixed(4))}%`).join(" · ");
}

function EvidenceImage({ url, label }: { url: string; label: string }) {
  const { t } = useUiLanguage();
  const [failed, setFailed] = useState(false);
  return <figure>
    {failed
      ? <p className="alert alert-error" role="alert">{t(
        "The saved image could not be verified. Check the saved artifacts.",
        "無法驗證已儲存的影像。請檢查保存的影像證據。",
      )}</p>
      : <img src={url} alt={label} loading="lazy" onError={() => setFailed(true)} />}
    <figcaption>{label}</figcaption>
  </figure>;
}

function Measurement({ variant }: { variant: ExperimentVariant }) {
  const { t } = useUiLanguage();
  const { target, score_drop: drop } = variant;
  const movement = drop === null ? t("Score change cannot be interpreted", "分數變化：不可判讀")
    : drop < 0 ? t(`Score increased by ${(-drop).toFixed(5)}`, `分數上升：${(-drop).toFixed(5)}`)
      : drop > 0 ? t(`Score decreased by ${drop.toFixed(5)}`, `分數下降：${drop.toFixed(5)}`)
        : t("Score is unchanged", "分數未變");
  return <>
    <dl className="fp-experiment-measurement">
      <div><dt>{t("Target score", "目標分數")}</dt><dd>{target.score?.toFixed(5) ?? t("No matched target", "沒有匹配目標")}</dd></div>
      <div><dt>{t("Intervention bounds", "實際修改範圍")}</dt><dd>{coords(variant.intervention_roi)}</dd></div>
    </dl>
    <p>{movement}</p>
    {target.score === null && <p className="fp-boundary-note">{target.raw_available
      ? t("No same-class output matched the fixed region. This run cannot measure the target's change in score.",
        "固定區域未找到相符的同類別輸出。本次無法測量目標的分數變化。")
      : t("The final output has no matching target and the original candidate score is unavailable.",
        "最終輸出沒有匹配目標，且無法取得原始候選分數。")}</p>}
    {target.score !== null && !target.final_present && <p className="fp-boundary-note">
      {t("The score is available, while the target is absent from the final output.", "可取得目標分數，但最終輸出未保留此目標。")}
    </p>}
    <p className="fp-boundary-note">{variant.status === "single_image_sensitivity"
      ? t("Single-image sensitivity observation", "單圖敏感性觀察")
      : t("The target appearance was unconfirmed or the target could not be matched. The result is inconclusive.",
        "目標外觀未確認保留或無法匹配，結果不可判讀。")}</p>
  </>;
}

function ResultView({ result, caseId, jobId }: { result: ExperimentResult; caseId: string; jobId?: string }) {
  const { t } = useUiLanguage();
  const assetUrl = (filename: string) => falsePositiveExperimentApi.artifact(caseId, jobId ?? result.id, filename, !jobId);
  const original = result.original_image_artifact;

  function download() {
    const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${result.id}.json`;
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  }

  return <div className="fp-experiment-result" data-testid="fp-experiment-result">
    <p className="alert alert-info">{result.limitation}</p>
    {result.available_controls < result.requested_controls && <p className="alert alert-info" role="status">
      {t("The image cannot provide all the requested distinct equal-area controls.",
        "此影像範圍不足以建立所需的不同等面積對照。")}
    </p>}
    <dl className="fp-experiment-measurement">
      <div><dt>{t("Target", "固定觀察目標")}</dt><dd>{result.target_class} · {coords(result.target_roi)}</dd></div>
      <div><dt>{t("Baseline target score", "基準目標分數")}</dt><dd>{result.baseline_target.score?.toFixed(5) ?? "—"}</dd></div>
      <div><dt>{t("Available controls", "可用對照")}</dt><dd>{result.available_controls} / {result.requested_controls}</dd></div>
    </dl>
    {original && <EvidenceImage key={original} url={assetUrl(original)} label={t("Original experimental source", "修改前的原始影像")} />}
    {result.variants.map((variant, index) => <details key={index} open={variant.role === "selected"} className="fp-experiment-variant">
      <summary>{variant.role === "selected" ? t("Selected intervention", "指定修改")
        : result.mode === "brightness" ? t("Original brightness control", "原亮度對照")
          : t(`Equal-area location control ${index}`, `等面積位置對照 ${index}`)}</summary>
      <div className="fp-experiment-artifacts">
        {variant.image_artifact && <EvidenceImage key={variant.image_artifact} url={assetUrl(variant.image_artifact)}
          label={t("Edited image", "實際修改後的影像")} />}
        {variant.model_input_artifact && <EvidenceImage key={variant.model_input_artifact} url={assetUrl(variant.model_input_artifact)}
          label={t("Exact model input after preprocessing", "修改後真正送入模型的圖片")} />}
        {variant.overlay_artifact && <EvidenceImage key={variant.overlay_artifact} url={assetUrl(variant.overlay_artifact)}
          label={t("Final detections in source coordinates", "原始幾何上的最終輸出框")} />}
        {!jobId && variant.run && !variant.model_input_artifact && <EvidenceImage url={falsePositiveExperimentApi.legacyVariant(caseId, result.id, index, "model-input")}
          label={t("Exact model input after preprocessing", "修改後真正送入模型的圖片")} />}
        {!jobId && variant.run && !variant.overlay_artifact && <EvidenceImage url={falsePositiveExperimentApi.legacyVariant(caseId, result.id, index, "overlay")}
          label={t("Final detections in source coordinates", "原始幾何上的最終輸出框")} />}
      </div>
      {!variant.run && !variant.image_artifact && !variant.model_input_artifact && <p className="fp-boundary-note">
        {t("This historical experiment has no available image preview.", "此歷史實驗沒有可用的影像預覽。")}
      </p>}
      <Measurement variant={variant} />
    </details>)}
    <button className="fp-secondary-button" type="button" onClick={download}>{t("Download experiment JSON", "下載對照實驗 JSON")}</button>
  </div>;
}

function InterventionForm({ item, baseline, disabled, onStart }: {
  item: FalsePositiveRegion;
  baseline: FalsePositiveExternalRun;
  disabled: boolean;
  onStart: (input: Intervention) => void;
}) {
  const { t } = useUiLanguage();
  const [mode, setMode] = useState<ExperimentMode>("brightness");
  const [roi, setRoi] = useState<SliderValues>(() => item.roi.map((value) => String(Number((value * 100).toFixed(6)))) as SliderValues);
  const names = selectedClasses(baseline);
  const [target, setTarget] = useState(item.external_target?.class ?? (names.includes(item.label) ? item.label : names[0] ?? ""));
  const [factor, setFactor] = useState(".8");
  const [fill, setFill] = useState("114");
  const [controls, setControls] = useState("3");
  const [preserved, setPreserved] = useState(false);
  const box = roi.map((value) => Number(value) / 100) as ExperimentRoi;
  const validRoi = roi.every((value) => value.trim() !== "") && box.every((value) => value >= 0 && value <= 1)
    && box[0] < box[2] && box[1] < box[3];
  const labels = [t("Edit left %", "修改左 %"), t("Edit top %", "修改上 %"), t("Edit right %", "修改右 %"), t("Edit bottom %", "修改下 %")];

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!target || !validRoi || disabled) return;
    onStart({
      intervention_roi: box, mode, target_class: target,
      factor: mode === "brightness" ? Number(factor) : 0.8,
      fill: mode === "occlusion" ? Number(fill) : 114,
      controls: mode === "occlusion" ? Number(controls) : 3,
      seed: 42, target_preserved: preserved,
    });
  }

  return <form className="fp-experiment-settings" onSubmit={submit}>
    <p className="fp-boundary-note">{t(
      "The baseline model, its preprocessing and postprocessing, and the target location are fixed. The coordinates below locate the intervention.",
      "基準模型、前後處理與目標位置保持固定。下方座標指定要修改的影像區域。",
    )}</p>
    <div className="fp-experiment-fields">
      <label>{t("Fixed model class", "固定觀察的模型類別")}
        <select value={target} disabled={disabled || Boolean(item.external_target)}
          onChange={(event) => { setTarget(event.target.value); setPreserved(false); }}>
          {(item.external_target ? [item.external_target.class] : names).map((name) => <option key={name}>{name}</option>)}
        </select>
      </label>
      <label>{t("Experiment method", "實驗方法")}
        <select value={mode} disabled={disabled} onChange={(event) => { setMode(event.target.value as ExperimentMode); setPreserved(false); }}>
          <option value="brightness">{t("Brightness with unchanged control", "亮度對照（包含原亮度控制）")}</option>
          <option value="occlusion">{t("Occlusion with equal-area location controls", "區域遮擋（包含等面積位置對照）")}</option>
        </select>
      </label>
    </div>
    <div className="fp-experiment-coordinates">
      {roi.map((value, index) => <label key={labels[index]}>{labels[index]}
        <input required type="number" min="0" max="100" step="any" value={value} disabled={disabled}
          onChange={(event) => {
            const next = [...roi] as SliderValues;
            next[index] = event.target.value;
            setRoi(next);
            setPreserved(false);
          }} />
      </label>)}
    </div>
    <div className="fp-experiment-fields">
      {mode === "brightness" ? <label>{t("Brightness multiplier", "亮度倍數")}
        <input required type="number" step="0.1" min="0.1" max="2" value={factor} disabled={disabled}
          onChange={(event) => { setFactor(event.target.value); setPreserved(false); }} />
      </label> : <>
        <label>{t("Occlusion fill (grayscale)", "遮擋灰階填充值")}
          <input required type="number" step="1" min="0" max="255" value={fill} disabled={disabled}
            onChange={(event) => { setFill(event.target.value); setPreserved(false); }} />
        </label>
        <label>{t("Number of location controls", "遮擋位置對照數")}
          <input required type="number" step="1" min="1" max="10" value={controls} disabled={disabled}
            onChange={(event) => setControls(event.target.value)} />
        </label>
      </>}
    </div>
    <label className="fp-experiment-confirmation"><input type="checkbox" checked={preserved} disabled={disabled}
      onChange={(event) => setPreserved(event.target.checked)} />
      {t("This intervention preserves the visible target appearance. I will check the resulting images.",
        "此修改範圍與方式保留了待判斷目標的有效外觀（仍須檢查結果圖）")}
    </label>
    <button type="submit" className="run-button" disabled={disabled || !validRoi || !target} data-testid="fp-run-experiment">
      {t("Run controlled experiment", "執行對照實驗")}
    </button>
  </form>;
}

export default function FalsePositiveExperiment({ caseData, onCaseUpdated, preferredRunId, preferredRegionId }: Props) {
  const { t } = useUiLanguage();
  const [baselineId, setBaselineId] = useState("");
  const [targetId, setTargetId] = useState("");
  const [outputIndex, setOutputIndex] = useState("");
  const [historyId, setHistoryId] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<{ caseId: string; jobId: string; experiment: ExperimentResult }>();
  const [resultError, setResultError] = useState("");
  const [resultRefresh, setResultRefresh] = useState(0);
  const [notice, setNotice] = useState("");
  const workflow = useCaseJob<ExperimentJob, PublishedExperiment, never>(caseData.id, operations, ({ case: updated, experiment }) => {
    onCaseUpdated(updated);
    setHistoryId(experiment.id);
    setNotice(t("The experiment was saved to this case.", "對照實驗已加入案件。"));
  }, { autoPublish: false });
  const job = workflow.job;
  const running = Boolean(job && caseJobRunning(job));
  const locked = busy || running || workflow.publishing;
  const runs = [...caseData.external_runs].reverse().filter((run) => caseData.sources.some((source) =>
    source.id === run.source_id && source.sha256 === (run.source_context_id || run.image_sha256)));
  const baseline = runs.find((run) => run.id === baselineId) ?? runs.find((run) => run.id === preferredRunId) ?? runs[0];
  const baselineSource: FalsePositiveSource | undefined = caseData.sources.find((source) => source.id === baseline?.source_id);
  const targets = caseData.items.filter((item) => !item.withdrawn && item.source_id === baselineSource?.id
    && (!item.external_target || item.external_target.run_id === baseline?.id));
  const item = targets.find((entry) => entry.id === targetId)
    ?? targets.find((entry) => entry.id === preferredRegionId) ?? targets[0];
  const availableDetections = (baseline?.prediction.detections ?? []).filter((row): row is typeof row & { output_index: number } =>
    typeof row.output_index === "number" && Number.isInteger(row.output_index) && row.output_index >= 0);
  const chosenOutput = availableDetections[Number(outputIndex || 0)];
  const history = [...(caseData.experiments ?? [])].reverse();
  const published = history.find((row) => row.id === historyId) ?? history[0];
  const availableResult = result?.caseId === caseData.id && result.jobId === job?.id ? result.experiment : undefined;

  useEffect(() => {
    if (job?.state !== "succeeded" || job.experiment_id) return;
    const jobId = job.id;
    const caseId = caseData.id;
    let active = true;
    setResultError("");
    void falsePositiveExperimentApi.result(caseId, jobId).then(({ experiment }) => {
      if (active) setResult({ caseId, jobId, experiment });
    }).catch((reason: unknown) => {
      if (active) setResultError(reason instanceof Error ? reason.message : "無法讀取對照實驗結果。");
    });
    return () => { active = false; };
  }, [caseData.id, job?.id, job?.state, job?.experiment_id, resultRefresh]);

  function selectBaseline(id: string) {
    setBaselineId(id);
    setTargetId("");
    setOutputIndex("");
    setError("");
  }

  async function act(operation: () => Promise<void>) {
    setBusy(true);
    setError("");
    setResultError("");
    setNotice("");
    try {
      await operation();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Experiment operation failed.", "對照實驗操作失敗。"));
    } finally {
      setBusy(false);
    }
  }

  function bindTarget() {
    if (!baseline || !chosenOutput || locked) return;
    void act(async () => {
      const result = await api.bindExternalDetectorTarget(caseData.id, baseline.id, {
        expected_revision: caseData.revision,
        output_index: chosenOutput.output_index,
        class_name: chosenOutput.class,
      });
      onCaseUpdated(result.case);
      setTargetId(result.item_id);
      setNotice(t("Selected the exact output as the experiment target.", "已選定本次推論的目標框。"));
    });
  }

  function start(input: Intervention) {
    if (!baseline || !item || locked) return;
    void act(async () => {
      const { job: started } = await falsePositiveExperimentApi.start(caseData.id, {
        ...input, expected_revision: caseData.revision, baseline_id: baseline.id, target_item_id: item.id,
      });
      workflow.track(started);
    });
  }

  const stageLabels = {
    queued: t("Queued", "等待執行"), running: t("Running", "執行中"), succeeded: t("Completed", "已完成"),
    failed: t("Failed", "失敗"), cancelled: t("Cancelled", "已取消"), interrupted: t("Interrupted", "中斷"),
  };
  const modeLabel = (mode: ExperimentMode) => mode === "brightness" ? t("Brightness", "亮度對照") : t("Occlusion", "區域遮擋");
  const stage = job?.state === "running" && job.stage !== job.state
    ? (job.stage === "starting worker" ? t("Starting model worker", "正在啟動模型工作程序") : job.stage)
    : "";

  return <section className="fp-card fp-experiment" data-testid="fp-controlled-experiments" aria-label={t("Controlled experiments", "外部模型對照實驗")}>
    <h3>{t("External model controlled experiments", "外部模型對照實驗")}</h3>
    {!baseline && <p className="fp-boundary-note" role="status">{t(
      "First run baseline inference on the current image and region.",
      "先執行一筆符合目前來源／區域的基準推論。",
    )}</p>}
    {(error || workflow.error || resultError) && <p className="alert alert-error" role="alert">{error || workflow.error || resultError}</p>}
    {notice && <p className="alert alert-info" role="status">{notice}</p>}
    {baseline && <>
      <div className="fp-experiment-fields">
        <label>{t("Experiment baseline", "實驗基準紀錄")}
          <select value={baseline.id} disabled={locked} onChange={(event) => selectBaseline(event.target.value)} data-testid="fp-experiment-baseline">
            {runs.map((run) => <option key={run.id} value={run.id}>{run.at?.slice(0, 19)} · {run.profile_name || String(run.contract?.model_version ?? "")}
              {run.profile_revision ? ` v${run.profile_revision}` : ""} · {caseData.sources.find((source) => source.id === run.source_id)?.name} · {run.id}</option>)}
          </select>
        </label>
        {targets.length > 0 && <label>{t("Fixed observation region", "固定觀察的區域")}
          <select value={item?.id ?? ""} disabled={locked} onChange={(event) => setTargetId(event.target.value)} data-testid="fp-experiment-region">
            {targets.map((entry) => <option key={entry.id} value={entry.id}>{entry.label} · {coords(entry.roi)}</option>)}
          </select>
        </label>}
        {!!availableDetections.length && <div className="fp-experiment-output">
          <label>{t("Choose a target box from this output", "從本次輸出選擇目標框")}
            <select value={outputIndex || "0"} disabled={locked} onChange={(event) => setOutputIndex(event.target.value)}>
              {availableDetections.map((row, index) => <option key={index} value={index}>
                {row.class} · {row.score.toFixed(3)} · #{row.output_index} · {coords(row.box)}
              </option>)}
            </select>
          </label>
          <button type="button" className="fp-secondary-button" disabled={locked} onClick={bindTarget}>
            {t("Use this box as the experiment target", "使用此框作為實驗目標")}
          </button>
        </div>}
      </div>
      {!item && <p className="fp-boundary-note" role="status">{t(
        "Select a box from this output or draw a region on the case image.",
        "請選取本次輸出框，或在案件影像圈出要調查的區域。沒有檢出時仍可找對照與回覆。",
      )}</p>}
      {baselineSource && item && <>
        <figure className="fp-experiment-target">
          <div>
            <img src={api.falsePositiveSourceImageUrl(caseData.id, baselineSource.id)} alt={baselineSource.name} />
            <span aria-hidden="true" style={{ left: `${item.roi[0] * 100}%`, top: `${item.roi[1] * 100}%`,
              width: `${(item.roi[2] - item.roi[0]) * 100}%`, height: `${(item.roi[3] - item.roi[1]) * 100}%` }} />
          </div>
          <figcaption>{t("Baseline source and fixed region", "基準原圖與固定觀察區域")} · {baselineSource.name}</figcaption>
        </figure>
        <InterventionForm key={`${baseline.id}:${item.id}:${item.roi.join(",")}:${item.label}`} item={item} baseline={baseline}
          disabled={locked} onStart={start} />
      </>}
    </>}
    {workflow.jobs.length > 0 && <section className="fp-experiment-job" data-testid="fp-experiment-job">
      <label>{t("Experiment job", "對照實驗工作")}
        <select value={job?.id || ""} disabled={workflow.publishing} onChange={(event) => {
          setResultError("");
          workflow.select(event.target.value);
        }}>
          {workflow.jobs.map((entry) => <option key={entry.id} value={entry.id}>{entry.id} · {stageLabels[entry.state]}</option>)}
        </select>
      </label>
      {job && <>
        <p role="status">{stageLabels[job.state]}{stage && ` · ${stage}`}</p>
        {running && <><progress value={job.progress} max={1} aria-label={t("Experiment progress", "對照實驗進度")} />
          <button className="fp-secondary-button" type="button" onClick={() => void workflow.change("cancel")}>{t("Cancel experiment", "取消分析工作")}</button></>}
        {job.error && <p className="alert alert-error" role="alert">{job.error}</p>}
        {(job.state === "failed" || job.state === "cancelled" || job.state === "interrupted") &&
          <button className="fp-secondary-button" type="button" onClick={() => void workflow.change("retry")}>{t("Retry experiment", "重試分析工作")}</button>}
        {job.state === "succeeded" && job.experiment_id && <p role="status">{t("The result is saved to the case.", "分析結果已加入案件。")}</p>}
        {job.state === "succeeded" && !job.experiment_id && availableResult && <>
          <ResultView key={job.id} result={availableResult} caseId={caseData.id} jobId={job.id} />
          <button className="fp-secondary-button" type="button" disabled={workflow.publishing} onClick={() => void workflow.publish()}
            data-testid="fp-publish-experiment">{t("Add completed result to case", "將完成結果加入案件")}</button>
        </>}
      </>}
    </section>}
    {(workflow.error || resultError) && <button className="fp-secondary-button" type="button" onClick={() => {
      workflow.reload();
      setResultRefresh((value) => value + 1);
    }}>{t("Reload experiment status", "重新讀取對照實驗")}</button>}
    {published && <section className="fp-experiment-history" data-testid="fp-experiment-history">
      <label>{t("Saved experiments", "對照實驗紀錄")}
        <select value={published.id} onChange={(event) => setHistoryId(event.target.value)}>
          {history.map((entry) => <option key={entry.id} value={entry.id}>{entry.at?.slice(0, 19)} · {modeLabel(entry.mode)} · {entry.id}</option>)}
        </select>
      </label>
      <ResultView key={published.id} result={published} caseId={caseData.id} />
    </section>}
  </section>;
}

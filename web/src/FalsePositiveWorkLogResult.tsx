import { api, type FalsePositiveExternalRun, type FalsePositiveSource, type FalsePositiveWorkLogDetail } from "./api";
import { BatchMetrics } from "./DetectorAttributionBatch";
import type { DetectorAttributionBatchRecord } from "./detectorAttributionBatchApi";
import ExternalModelImagePreview from "./ExternalModelImagePreview";

export function resultRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function rows(value: unknown) {
  return Array.isArray(value) ? value.map(resultRecord) : [];
}

function text(value: unknown) {
  return typeof value === "string" ? value : "—";
}

function score(value: unknown) {
  return typeof value === "number" ? value.toFixed(4) : "—";
}

const batchState: Record<string, string> = {
  queued: "等待執行", running: "執行中", succeeded: "已完成", failed: "失敗",
  cancelled: "已取消", interrupted: "中斷", partial: "部分完成",
};

function BatchResult({ batch, onOpenJob }: { batch: DetectorAttributionBatchRecord; onOpenJob: (jobId: string) => void }) {
  const complete = batch.items.filter(({ status }) => status === "succeeded").length;
  return <>
    <p>{batchState[batch.state]}・完成 {complete}／{batch.items.length} 個目標</p>
    <div className="fp-ext-table-wrap"><table className="fp-ext-table">
      <thead><tr><th>目標</th><th>狀態</th><th>保存紀錄</th></tr></thead>
      <tbody>{batch.items.map((item) => <tr key={item.item_id}>
        <td>{item.job_id ? <button type="button" className="fp-secondary-button" onClick={() => {
          if (item.job_id) onOpenJob(item.job_id);
        }}>{item.label || item.item_id}</button> : item.label || item.item_id}</td>
        <td>{batchState[item.status]}{item.error && ` · ${item.error}`}</td>
        <td>{item.published_evidence_id ? "已加入案件" : "—"}</td>
      </tr>)}</tbody>
    </table></div>
    <BatchMetrics batch={batch} />
  </>;
}

function InferenceResult({ detail, run }: { detail: FalsePositiveWorkLogDetail; run: FalsePositiveExternalRun }) {
  const { item, artifacts } = detail;
  const source = detail.result.source as FalsePositiveSource | undefined;
  const direct = item.task === "inference" && item.case_id && source;
  const sourceUrl = direct ? api.falsePositiveSourceImageUrl(item.case_id!, source.id)
    : api.falsePositiveWorkLogArtifactUrl(item.id, "source.png");
  const inputUrl = direct ? api.externalModelInputPreviewUrl(item.case_id!, run.id)
    : api.falsePositiveWorkLogArtifactUrl(item.id, "model_input.png");
  const detections = run.prediction?.detections || [];
  const hasPreview = direct || ["source.png", "model_input.png"].every((name) => artifacts.some(({ id }) => id === name));
  return <>
    <p>{source?.name}・{run.profile_name} · v{run.profile_revision}</p>
    {hasPreview && <ExternalModelImagePreview sourceUrl={sourceUrl} inputUrl={inputUrl} size={source?.size} detections={detections} />}
    {!hasPreview && artifacts.length > 0 && <div className="fp-ext-result-grid">
      {artifacts.map(({ id, label }) => <figure key={id}>
        <img className="fp-ext-input-preview" src={api.falsePositiveWorkLogArtifactUrl(item.id, id)} alt={label} />
        <figcaption>{label}</figcaption>
      </figure>)}
    </div>}
    {run.prediction?.task === "classification"
      ? <p>分類結果 {run.prediction.class} · {score(run.prediction.score)}</p>
      : <><p>最終輸出 {detections.length} 個框</p>
        {detections.length > 0 && <div className="fp-ext-table-wrap"><table className="fp-ext-table">
          <thead><tr><th>類別</th><th>分數</th><th>偵測框座標</th></tr></thead>
          <tbody>{detections.map((detection, index) => <tr key={index}>
            <td>{detection.class}</td><td>{score(detection.score)}</td><td>{detection.box.map(score).join("、")}</td>
          </tr>)}</tbody>
        </table></div>}</>}
  </>;
}

export default function FalsePositiveWorkLogResult({ detail, onOpenJob }: {
  detail: FalsePositiveWorkLogDetail; onOpenJob: (jobId: string) => void;
}) {
  const { item, result, artifacts } = detail;
  const comparison = resultRecord(result.comparison ?? (item.task === "comparison" ? result : null));
  const groups = resultRecord(comparison.groups);
  const evaluation = resultRecord(result.evaluation);
  const baseline = resultRecord(evaluation.baseline ?? evaluation.before);
  const candidate = resultRecord(evaluation.candidate ?? evaluation.after);
  const experiment = resultRecord(result.experiment);
  const attribution = resultRecord(result.attribution);
  const inspection = resultRecord(result.inspection);
  const legacyBatch = item.task === "batch" && item.legacy ? rows(result.items) : [];

  return <section className="fp-work-log-result" aria-labelledby="fp-work-log-result-title" data-testid="fp-work-log-result">
    <h3 id="fp-work-log-result-title">工作結果</h3>
    {result.run ? <InferenceResult detail={detail} run={result.run as FalsePositiveExternalRun} />
      : artifacts.length > 0 && <div className="fp-ext-result-grid">
        {artifacts.map(({ id, label }) => <figure key={id}>
          <img className="fp-ext-input-preview" src={api.falsePositiveWorkLogArtifactUrl(item.id, id)} alt={label} loading="lazy" />
          <figcaption>{label}</figcaption>
        </figure>)}
      </div>}
    {!item.legacy && result.batch != null && <BatchResult batch={result.batch as DetectorAttributionBatchRecord} onOpenJob={onOpenJob} />}
    {legacyBatch.length > 0 && <div className="fp-ext-table-wrap"><table className="fp-ext-table">
      <thead><tr><th>舊版批次目標</th><th>狀態</th><th>保存紀錄</th></tr></thead>
      <tbody>{legacyBatch.map((row, index) => <tr key={index}>
        <td>{text(row.item_id)}</td><td>{batchState[text(row.status)] ?? "—"}</td>
        <td>{row.published ? "已加入案件" : "—"}</td>
      </tr>)}</tbody>
    </table></div>}
    {Object.keys(groups).length > 0 && <div className="fp-ext-table-wrap"><table className="fp-ext-table">
      <thead><tr><th>對照來源</th><th>候選數</th><th>候選影像</th></tr></thead>
      <tbody>{[["normal", "正常"], ["defect", "真瑕疵"], ["history", "歷史案件"]].map(([id, label]) => {
        const candidates = rows(groups[id]);
        return <tr key={id}><th scope="row">{label}</th><td>{candidates.length}</td>
          <td>{candidates.map((row) => text(row.name)).join("、") || "—"}</td></tr>;
      })}</tbody>
    </table></div>}
    {item.case_id && item.publication === "published" && typeof comparison.id === "string" &&
      <div className="fp-work-log-candidates">
        {["normal", "defect", "history"].flatMap((group) => rows(groups[group]).slice(0, 2)).map((row) =>
          typeof row.id === "string" && typeof row.name === "string" ? <figure key={row.id}>
            <img src={api.falsePositiveSearchImageUrl(item.case_id!, comparison.id as string, row.id)} alt={row.name} loading="lazy" />
            <figcaption>{row.name}</figcaption>
          </figure> : null)}
      </div>}
    {Object.keys(evaluation).length > 0 && <>
      <p>評估狀態 {text(resultRecord(evaluation.gate).status)}</p>
      <div className="fp-ext-table-wrap"><table className="fp-ext-table">
        <thead><tr><th>指標</th><th>改善前</th><th>改善後</th></tr></thead>
        <tbody>
          <tr><th scope="row">漏檢率</th><td>{score(baseline.miss_rate)}</td><td>{score(candidate.miss_rate)}</td></tr>
          <tr><th scope="row">誤報率</th><td>{score(baseline.false_alarm_rate)}</td><td>{score(candidate.false_alarm_rate)}</td></tr>
        </tbody>
      </table></div>
    </>}
    {rows(experiment.variants).length > 0 && <div className="fp-ext-table-wrap"><table className="fp-ext-table">
      <thead><tr><th>對照組</th><th>分數差</th><th>狀態</th></tr></thead>
      <tbody>{rows(experiment.variants).map((row, index) => <tr key={index}>
        <td>{row.role === "selected" ? "所選修改" : `對照 ${index}`}</td><td>{score(row.score_drop)}</td>
        <td>{text(row.status)}</td>
      </tr>)}</tbody>
    </table></div>}
    {Object.keys(attribution).length > 0 && <p>歸因方法 {text(attribution.method)}・遮擋驗證 {text(resultRecord(attribution.faithfulness).status)}</p>}
    {Object.keys(inspection).length > 0 && <p>模型檢查・{text(inspection.family)}・{text(inspection.runtime_release)}・{text(inspection.head_path)}</p>}
    <details key={item.id} className="fp-job-technical-details">
      <summary>工作技術資訊</summary>
      <pre>{JSON.stringify(result, null, 2)}</pre>
    </details>
  </section>;
}

import { useState } from "react";
import { api, type AnomalyPatchPredictions, type AnomalyRun } from "./api";
import { useUiLanguage } from "./UiLanguage";

export default function AnomalyPatchPredictions({ run, disabled, onOpen }: {
  run: AnomalyRun;
  disabled: boolean;
  onOpen?: (predictionFolder: string) => void;
}) {
  const { t } = useUiLanguage();
  const [quantile, setQuantile] = useState(0.98);
  const [minArea, setMinArea] = useState(0.001);
  const [result, setResult] = useState<AnomalyPatchPredictions | null>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");

  async function generate() {
    setBusy(true); setResult(null); setError("");
    setStatus(t("Preparing patch predictions…", "準備轉換熱圖預標…"));
    try {
      const created = await api.createAnomalyPatchPredictions(run.run_id, {
        expected_revision: run.revision, quantile, min_area_frac: minArea,
      });
      let job = await api.anomalySelectionJob(created.job_id);
      while (job.state === "queued" || job.state === "running") {
        setStatus(job.total ? `${job.done}/${job.total} ${t("objects", "個物件")}` : job.message);
        await new Promise((resolve) => window.setTimeout(resolve, 400));
        job = await api.anomalySelectionJob(created.job_id);
      }
      if (job.state !== "completed" || !job.result || !("prediction_folder" in job.result)) {
        throw new Error(job.error?.message || t("Patch predictions could not be generated.", "無法由熱圖產生預標。"));
      }
      setResult(job.result);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Patch predictions could not be generated.", "無法由熱圖產生預標。"));
    } finally {
      setBusy(false); setStatus("");
    }
  }

  async function downloadPredictions() {
    if (!result) return;
    setBusy(true);
    setError("");
    try {
      const blob = await api.anomalyPatchPredictionsDownload(result.prediction_folder);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "anomaly_yolo_predictions.zip";
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not download the predictions.", "無法下載 YOLO 預標。"));
    } finally {
      setBusy(false);
    }
  }

  return <details className="anomaly-card" data-testid="anomaly-patch-predictions">
    <summary>{t("Generate YOLO predictions from patch heatmaps", "由異常熱圖產生 YOLO 預標")}</summary>
    {run.score_mode === "patch" ? <div className="anomaly-sampling-content">
      <p>{t("Convert heatmap regions into single-class defect boxes for Visualize detector error mining.", "將熱圖區域轉成單一瑕疵類別的 YOLO 框，可供 Visualize 物件偵測挖錯使用。")}</p>
      <label>{t("Threshold quantile", "閾值分位")} <input type="range" min={0.9} max={0.999} step={0.001} value={quantile} disabled={disabled || busy} onChange={(event) => { setQuantile(event.target.valueAsNumber); setResult(null); }} /> <output>{quantile.toFixed(3)}</output></label>
      <label>{t("Minimum region area", "最小區域佔比")} <input type="range" min={0.0001} max={0.02} step={0.0001} value={minArea} disabled={disabled || busy} onChange={(event) => { setMinArea(event.target.valueAsNumber); setResult(null); }} /> <output>{minArea.toFixed(4)}</output></label>
      <div className="anomaly-sampling-actions">
        <button type="button" className="run-button" disabled={disabled || busy} onClick={() => void generate()}>{t("Generate predictions", "產生預標")}</button>
        {result && onOpen && <button type="button" className="secondary-action" data-testid="anomaly-patch-to-visualize" disabled={disabled || busy} onClick={() => onOpen(result.prediction_folder)}>{t("Use predictions in Visualize", "到 Visualize 挖錯")}</button>}
      </div>
      {result && <p role="status">{t(`${result.n_boxes} predicted boxes across ${result.n_images} images.`, `已從 ${result.n_images} 張影像產生 ${result.n_boxes} 個預標框。`)}</p>}
      {result && <button type="button" className="secondary-action" disabled={disabled || busy} onClick={() => void downloadPredictions()}>{t("Download YOLO predictions ZIP", "下載 YOLO 預標 ZIP")}</button>}
      {status && <p role="status">{status}</p>}
      {error && <p role="alert">{error}</p>}
    </div> : <p>{t("Choose Patch scoring when building the Normal Bank to produce YOLO predictions.", "建模時選擇「局部區塊分數」，即可從異常熱圖產生 YOLO 預標。")}</p>}
  </details>;
}

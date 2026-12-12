import { useState, type FormEvent } from "react";
import { api, type AnomalyExplanation, type AnomalyExplanationInput, type AnomalyRun } from "./api";
import DiagnosticImagePreview, { exportDiagnosticOverlay } from "./DiagnosticImagePreview";
import { useUiLanguage } from "./UiLanguage";

const dinoHeads: Record<string, number> = { dinov2_vits14: 6, dinov2_vitb14: 12, dinov2_vitl14: 16, dinov2_vitg14: 24 };

type ExplainResult = AnomalyExplanation & {
  grid: [number, number]; input_size: [number, number];
  overlay_default: string; overlay_full_strength: string;
  positive_overlay_default?: string; positive_overlay_full_strength?: string;
};

function GradcamEvidence({ metadata }: { metadata: Record<string, unknown> }) {
  const number = (value: unknown) => typeof value === "number" && Number.isFinite(value) ? value : null;
  const percent = (value: unknown) => { const n = number(value); return n === null ? "—" : `${(100 * n).toFixed(1)}%`; };
  const decimal = (value: unknown) => { const n = number(value); return n === null ? "—" : n.toFixed(4); };
  const faith = metadata.faithfulness && typeof metadata.faithfulness === "object" ? metadata.faithfulness as Record<string, unknown> : {};
  const drops = faith.margin_drops && typeof faith.margin_drops === "object" ? faith.margin_drops as Record<string, unknown> : {};
  const diagnostics = metadata.head_diagnostics && typeof metadata.head_diagnostics === "object" ? metadata.head_diagnostics as Record<string, unknown> : {};
  const sample = metadata.sample_oof && typeof metadata.sample_oof === "object" ? metadata.sample_oof as Record<string, unknown> : {};
  const margin = number(metadata.probability_margin);
  const accuracy = number(diagnostics.balanced_accuracy);
  return <section aria-label="Grad-CAM 判讀證據">
    <p>實際 top-1 {String(metadata.predicted_class ?? "—")} {percent(metadata.predicted_probability)} · 次高 {String(metadata.runner_up_class ?? "—")} {percent(metadata.runner_up_probability)} · 機率差 {percent(margin)}</p>
    <p>{metadata.is_predicted_target === false ? "反事實假說" : "實際決策"}：{String(metadata.target_class ?? "—")} 相對 {String(metadata.reference_class ?? "—")} · logit margin {decimal(metadata.target_score)}</p>
    {diagnostics.available === true && <p>分類頭 OOF：平衡準確率 {percent(diagnostics.balanced_accuracy)} · macro-F1 {percent(diagnostics.macro_f1)} · {String(diagnostics.n_splits ?? "—")} folds</p>}
    {Object.keys(sample).length > 0 && <p>此圖 OOF：實際 {String(sample.actual ?? "—")} · 預測 {String(sample.predicted ?? "—")} · 信心 {percent(sample.confidence)}</p>}
    {faith.available === true && <p>遮蔽檢查：紅區下降 {decimal(drops.top)} · 隨機 {decimal(drops.random)} · 藍區 {decimal(drops.bottom)}</p>}
    <strong>模型改善判讀</strong>
    {metadata.is_predicted_target === false && <p>目前是反事實目標，不代表模型的實際判斷。</p>}
    {margin !== null && margin < 0.05 && <p>前兩個類別的機率接近，請檢查類別定義並補充邊界樣本。</p>}
    {diagnostics.available === true && accuracy !== null && accuracy < 0.6 && <p>分類頭的 OOF 泛化偏弱，請檢查資料平衡並使用獨立 holdout。</p>}
    {sample.predicted != null && sample.predicted !== metadata.predicted_class && <p>此圖的 OOF 預測不一致，請先確認模型穩定性。</p>}
    <p>{faith.status === "supported" ? "熱區通過局部遮蔽檢查，仍需檢查是否依賴背景等捷徑。" : "熱圖尚未通過遮蔽忠實度檢查，不宜單憑熱點調整模型。"}</p>
  </section>;
}

export default function AnomalyObjectExplanation({ run, index, filename, classes, hasHead }: {
  run: AnomalyRun;
  index: number;
  filename: string;
  classes: string[];
  hasHead: boolean;
}) {
  const { t } = useUiLanguage();
  const [opened, setOpened] = useState(false);
  const [method, setMethod] = useState<AnomalyExplanationInput["method"]>("attention");
  const [scope, setScope] = useState<AnomalyExplanationInput["scope"]>("object_crop");
  const [attentionMethod, setAttentionMethod] = useState<AnomalyExplanationInput["attention_method"]>("last_layer_head_mean");
  const [head, setHead] = useState(0);
  const [targetClass, setTargetClass] = useState("");
  const [displayMode, setDisplayMode] = useState<AnomalyExplanationInput["display_mode"]>("signed");
  const [opacity, setOpacity] = useState(0.45);
  const [grid, setGrid] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [stored, setStored] = useState<{ signature: string; result: ExplainResult } | null>(null);
  const isDino = run.model_id.startsWith("dinov2");
  const isGradcam = method === "gradcam";
  const signature = JSON.stringify([run.run_id, run.revision, index, method, scope, attentionMethod, head, targetClass]);
  const result = stored?.signature === signature ? stored.result : null;
  const resultIsGradcam = result?.method === "gradcam";
  const image = (value: string) => `data:image/png;base64,${value}`;
  const repaint = result ? {
    grid: result.grid, input_size: result.input_size, model_input_png_base64: result.model_input,
    overlay_png_base64: resultIsGradcam && displayMode === "positive" ? result.positive_overlay_default ?? result.overlay_default : result.overlay_default,
    overlay_full_strength_png_base64: resultIsGradcam && displayMode === "positive" ? result.positive_overlay_full_strength ?? result.overlay_full_strength : result.overlay_full_strength,
  } : null;

  async function analyze(event: FormEvent) {
    event.preventDefault();
    setBusy(true); setError(""); setStored(null);
    try {
      const value = await api.anomalyObjectExplanation(run.run_id, index, {
        expected_revision: run.revision, method, scope, attention_method: attentionMethod,
        head_index: attentionMethod === "single_head" ? head : undefined,
        target_class: targetClass || undefined, display_mode: displayMode, opacity, grid,
      });
      setStored({ signature, result: value as ExplainResult });
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Unable to explain this object.", "無法產生此物件的解釋圖。"));
    } finally { setBusy(false); }
  }

  return <details className="anomaly-inline-explanation" data-testid="anomaly-inline-explanation" onToggle={(event) => setOpened(event.currentTarget.open)}>
    <summary>{t("Explain this object", "檢視此物件的模型解釋")}</summary>
    {!isDino ? <p>{t("A local DINOv2 model is required.", "請選用本機 DINOv2 模型。")}</p> : opened && <form onSubmit={(event) => void analyze(event)}>
      <fieldset className="anomaly-sampling-content" disabled={busy}>
        <legend>{t("Explanation settings", "解釋視圖設定")}</legend>
        <div className="anomaly-persist-controls">
          <label>{t("Method", "方法")}<select value={method} onChange={(event) => {
            const next = event.target.value as typeof method;
            if (next === "gradcam") setScope("object_crop");
            setMethod(next);
          }}><option value="attention">DINO Attention</option><option value="gradcam" disabled={!hasHead}>Token Grad-CAM</option></select></label>
          <label>{t("Image scope", "影像範圍")}<select value={scope} disabled={isGradcam} onChange={(event) => setScope(event.target.value as typeof scope)}>
            <option value="object_crop">{t("Object crop", "物件裁切")}</option><option value="whole_image">{t("Whole image", "整張影像")}</option>
          </select></label>
          {isGradcam ? <>
            <label>{t("Target class", "目標類別")}<select value={targetClass} onChange={(event) => setTargetClass(event.target.value)}>
              <option value="">{t("Current top prediction", "實際 top-1（自動）")}</option>
              {classes.filter((label) => !["normal", "unknown", "正常"].includes(label.toLowerCase())).map((label) => <option key={label}>{label}</option>)}
            </select></label>
            <label>{t("Color mode", "色彩顯示")}<select value={displayMode} onChange={(event) => setDisplayMode(event.target.value as typeof displayMode)}>
              <option value="signed">{t("Positive and negative", "正負證據")}</option><option value="positive">{t("Positive only", "僅正證據")}</option>
            </select></label>
          </> : <label>{t("Attention aggregation", "注意力彙整")}<select value={attentionMethod} onChange={(event) => setAttentionMethod(event.target.value as typeof attentionMethod)}>
            <option value="last_layer_head_mean">{t("Mean of last-layer heads", "最後一層 Head 平均")}</option>
            <option value="single_head">{t("Single head", "單一 Head")}</option><option value="rollout">{t("Rollout (experimental)", "Rollout（實驗）")}</option>
          </select></label>}
        </div>
        {!isGradcam && attentionMethod === "single_head" && <label>{t("Head index", "Head 索引")}<input type="number" value={head} min={0} max={(dinoHeads[run.model_id] ?? 6) - 1} onChange={(event) => setHead(event.target.valueAsNumber)} /></label>}
        <label>{t("Overlay opacity", "疊圖透明度")} <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(event) => setOpacity(event.target.valueAsNumber)} /> <output>{opacity.toFixed(2)}</output></label>
        <label><input type="checkbox" checked={grid} onChange={(event) => setGrid(event.target.checked)} /> {t("Show patch grid", "顯示 Patch 網格")}</label>
        <button type="submit" className="run-button">{busy ? t("Analyzing…", "正在分析…") : t("Analyze this image", "分析此圖")}</button>
      </fieldset>
    </form>}
    {error && <p role="alert">{error}</p>}
    {result && <div className="anomaly-sampling-content">
      <div className="anomaly-sampling-wall">
        <figure><img src={image(result.original)} alt={t("Original image", "原圖")} /><figcaption>{t("Original image", "原圖")}</figcaption></figure>
        {repaint && <DiagnosticImagePreview result={repaint} opacity={opacity} showGrid={grid} alt={t("Model input", "模型實際輸入")} caption={t("Model input", "模型實際輸入")} />}
        {repaint && <DiagnosticImagePreview result={repaint} overlay opacity={opacity} showGrid={grid} alt={t("Explanation overlay", "解釋疊圖")} caption={resultIsGradcam
          ? t("Patch evidence for the selected class", "選定類別的 Patch 證據") : t("DINO attention within this image", "DINO 在此圖的注意力")} />}
      </div>
      {resultIsGradcam && <GradcamEvidence metadata={result.metadata} />}
      <details>
        <summary>{t("Method details and warnings", "方法細節與警告")}</summary>
        <pre style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{JSON.stringify(result.metadata, null, 2)}</pre>
      </details>
      <div className="anomaly-sampling-actions">
        {repaint && <button type="button" onClick={() => void exportDiagnosticOverlay(repaint, opacity, grid)}>{t("Download overlay", "下載疊圖")}</button>}
        <a href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify({ ...result.metadata, display_mode: displayMode, overlay_opacity: opacity, patch_grid_visible: grid }, null, 2))}`} download={`${filename}-evidence.json`}>{t("Download method details", "下載方法細節")}</a>
      </div>
    </div>}
  </details>;
}

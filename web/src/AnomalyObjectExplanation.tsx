import { useState, type FormEvent } from "react";
import { api, type AnomalyExplanation, type AnomalyExplanationInput, type AnomalyRun } from "./api";
import { useUiLanguage } from "./UiLanguage";

const dinoHeads: Record<string, number> = { dinov2_vits14: 6, dinov2_vitb14: 12, dinov2_vitl14: 16, dinov2_vitg14: 24 };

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
  const [result, setResult] = useState<AnomalyExplanation | null>(null);
  const isDino = run.model_id.startsWith("dinov2");
  const isGradcam = method === "gradcam";
  const resultIsGradcam = result?.method === "gradcam";
  const image = (value: string) => `data:image/png;base64,${value}`;

  async function analyze(event: FormEvent) {
    event.preventDefault();
    setBusy(true); setError(""); setResult(null);
    try {
      setResult(await api.anomalyObjectExplanation(run.run_id, index, {
        expected_revision: run.revision, method, scope, attention_method: attentionMethod,
        head_index: attentionMethod === "single_head" ? head : undefined,
        target_class: targetClass || undefined, display_mode: displayMode, opacity, grid,
      }));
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
        <figure><img src={image(result.model_input)} alt={t("Model input", "模型實際輸入")} /><figcaption>{t("Model input", "模型實際輸入")}</figcaption></figure>
        <figure><img src={image(result.overlay)} alt={t("Explanation overlay", "解釋疊圖")} /><figcaption>{resultIsGradcam
          ? t("Patch evidence for the selected class", "選定類別的 Patch 證據") : t("DINO attention within this image", "DINO 在此圖的注意力")}</figcaption></figure>
      </div>
      {resultIsGradcam && <p>{t("Target", "目標")}: {String(result.metadata.target_class ?? "—")} · {t("Prediction", "預測")}: {String(result.metadata.predicted_class ?? "—")} · {t("Probability margin", "機率差")}: {typeof result.metadata.probability_margin === "number" ? result.metadata.probability_margin.toFixed(3) : "—"}</p>}
      <div className="anomaly-sampling-actions">
        <a href={image(result.overlay)} download={`${filename}-evidence.png`}>{t("Download overlay", "下載疊圖")}</a>
        <a href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(result.metadata, null, 2))}`} download={`${filename}-evidence.json`}>{t("Download method details", "下載方法細節")}</a>
      </div>
    </div>}
  </details>;
}

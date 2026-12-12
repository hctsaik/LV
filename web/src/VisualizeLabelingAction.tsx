import { useEffect, useState } from "react";
import { api } from "./api";
import { useUiLanguage } from "./UiLanguage";

const tasks = [
  { value: "fresh", english: "Label from scratch", chinese: "從頭標註" },
  { value: "verify", english: "Verify labels", chinese: "覆核標註" },
  { value: "relabel", english: "Correct labels", chinese: "更正類別" },
  { value: "adjudicate", english: "Resolve disagreement", chinese: "爭議裁決" },
] as const;
type Task = typeof tasks[number]["value"];

export default function VisualizeLabelingAction({ runId, modelId, indices, source, defaultTask, predictionFolder }: {
  runId: string;
  modelId: string;
  indices: number[];
  source: "selection" | "viewer";
  defaultTask: Task;
  predictionFolder?: string;
}) {
  const { t } = useUiLanguage();
  const [taskChoice, setTaskChoice] = useState<Task>();
  const [includeHandled, setIncludeHandled] = useState(false);
  const [newRound, setNewRound] = useState(true);
  const [seedSource, setSeedSource] = useState<"gt" | "pred">("gt");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<Awaited<ReturnType<typeof api.visualizeReviewHandoff>>>();
  const [preview, setPreview] = useState<{ key: string; data: Awaited<ReturnType<typeof api.visualizeReviewHandoffPreview>> }>();
  const [previewError, setPreviewError] = useState("");
  const [previewRevision, setPreviewRevision] = useState(0);
  const indicesKey = JSON.stringify(indices);
  const previewKey = `${runId}:${indicesKey}:${includeHandled}:${previewRevision}`;
  const currentPreview = preview?.key === previewKey ? preview.data : undefined;

  useEffect(() => {
    let active = true;
    setPreviewError("");
    const selected = JSON.parse(indicesKey) as number[];
    if (selected.length) {
      void api.visualizeReviewHandoffPreview(runId, selected, includeHandled).then((data) => {
        if (active) setPreview({ key: previewKey, data });
      }).catch((reason: unknown) => {
        if (active) setPreviewError(reason instanceof Error ? reason.message : "無法預覽送標樣本。");
      });
    }
    return () => { active = false; };
  }, [runId, indicesKey, includeHandled, previewKey]);

  useEffect(() => {
    const refresh = () => setPreviewRevision((value) => value + 1);
    window.addEventListener("lv-labeling-sent", refresh);
    return () => window.removeEventListener("lv-labeling-sent", refresh);
  }, []);

  async function send() {
    setError("");
    setBusy(true);
    setResult(undefined);
    try {
      const sent = await api.visualizeReviewHandoff(runId, {
        kind: "selection", indices, model_id: modelId, selection_source: source,
        selection_task: taskChoice ?? defaultTask, include_handled: includeHandled, new_round: newRound,
        seed_source: seedSource, prediction_folder: predictionFolder,
        prediction_folder_grant_id: predictionFolder ? api.folderGrantIds([predictionFolder])[0] : undefined,
      });
      setResult(sent);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Unable to send this batch.", "這批樣本無法送標。"));
    } finally {
      setBusy(false);
    }
  }

  return <section className="visualize-labeling-action" data-testid={`visualize-labeling-${source}`} aria-label={source === "viewer" ? t("Send this sample to Labeling", "將此樣本送到 Labeling") : t("Send selection to Labeling", "將選取樣本送到 Labeling")}>
    <h3>{source === "viewer" ? t("Send this sample to Labeling", "將此樣本送到 Labeling") : t("Send selection to Labeling", "將選取樣本送到 Labeling")}</h3>
    <fieldset disabled={busy}>
      {source === "selection" && <label>{t("Labeling task", "標註任務")}
        <select value={taskChoice ?? defaultTask} onChange={(event) => setTaskChoice(event.target.value as Task)}>
          {tasks.map(({ value, english, chinese }) => <option key={value} value={value}>{t(english, chinese)}</option>)}
        </select>
      </label>}
      {predictionFolder && <label>{t("Prelabel source", "預標來源")}
        <select value={seedSource} onChange={(event) => setSeedSource(event.target.value === "pred" ? "pred" : "gt")}>
          <option value="gt">{t("Existing annotations", "現有標註（GT）")}</option>
          <option value="pred">{t("Model predictions", "模型預測框")}</option>
        </select>
      </label>}
      {predictionFolder && seedSource === "pred" && <p>{t("Prediction filenames must match the image or object crop being sent. Missing or empty predictions produce no prelabel boxes.", "預測檔名須與送出的影像或物件裁切圖相同。找不到檔案或預測為空時，該影像不會帶入預標框。")}</p>}
      <label><input type="checkbox" checked={includeHandled} onChange={(event) => setIncludeHandled(event.target.checked)} />
        {t("Include previously handled samples", "包含已送標或已標的樣本")}</label>
      <label><input type="checkbox" checked={newRound} onChange={(event) => setNewRound(event.target.checked)} />
        {t("Record as a new round", "記為新回合")}</label>
      {currentPreview ? <p aria-live="polite">{t(
        `${currentPreview.selected} selected · ${currentPreview.new} new · ${currentPreview.handled} previously handled · ${currentPreview.sendable} to send`,
        `已選 ${currentPreview.selected} 筆 · 新樣本 ${currentPreview.new} 筆 · 已處理 ${currentPreview.handled} 筆 · 預計送出 ${currentPreview.sendable} 筆`,
      )}{currentPreview.unique < currentPreview.selected && t(` · ${currentPreview.selected - currentPreview.unique} duplicates`, ` · 重複 ${currentPreview.selected - currentPreview.unique} 筆`)}</p>
        : !previewError && <p aria-live="polite">{t("Checking samples…", "正在檢查樣本…")}</p>}
      <button type="button" className="workspace-secondary" disabled={!currentPreview || currentPreview.sendable === 0} onClick={() => void send()}>{busy ? t("Sending…", "正在送標…") : t("Send", "送標")}</button>
    </fieldset>
    {result && <p role="status">{t(`Sent ${result.sent} samples. Open Labeling to start this batch.`, `已送出 ${result.sent} 筆樣本。可在 Labeling 開始此批次。`)}</p>}
    {previewError && <p role="alert">{previewError}</p>}
    {error && <p role="alert">{error}</p>}
  </section>;
}

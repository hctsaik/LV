import { useState } from "react";
import { api } from "./api";
import { useUiLanguage } from "./UiLanguage";

const tasks = [
  { value: "fresh", english: "Label from scratch", chinese: "從頭標註" },
  { value: "verify", english: "Verify labels", chinese: "覆核標註" },
  { value: "relabel", english: "Correct labels", chinese: "更正類別" },
  { value: "adjudicate", english: "Resolve disagreement", chinese: "爭議裁決" },
] as const;
type Task = typeof tasks[number]["value"];

export default function VisualizeLabelingAction({ runId, modelId, indices, source, defaultTask }: {
  runId: string;
  modelId: string;
  indices: number[];
  source: "selection" | "viewer";
  defaultTask: Task;
}) {
  const { t } = useUiLanguage();
  const [taskChoice, setTaskChoice] = useState<Task>();
  const [includeHandled, setIncludeHandled] = useState(false);
  const [newRound, setNewRound] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<Awaited<ReturnType<typeof api.visualizeReviewHandoff>>>();

  async function send() {
    setError("");
    setBusy(true);
    setResult(undefined);
    try {
      setResult(await api.visualizeReviewHandoff(runId, {
        kind: "selection", indices, model_id: modelId, selection_source: source,
        selection_task: taskChoice ?? defaultTask, include_handled: includeHandled, new_round: newRound,
      }));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Unable to send this batch.", "這批樣本無法送標。"));
    } finally {
      setBusy(false);
    }
  }

  return <details className="visualize-labeling-action" data-testid={`visualize-labeling-${source}`}>
    <summary>{source === "viewer" ? t("Send this sample to Labeling", "將此樣本送到 Labeling") : t("Send selection to Labeling", "將選取樣本送到 Labeling")}</summary>
    <fieldset disabled={busy}>
      {source === "selection" && <label>{t("Labeling task", "標註任務")}
        <select value={taskChoice ?? defaultTask} onChange={(event) => setTaskChoice(event.target.value as Task)}>
          {tasks.map(({ value, english, chinese }) => <option key={value} value={value}>{t(english, chinese)}</option>)}
        </select>
      </label>}
      <label><input type="checkbox" checked={includeHandled} onChange={(event) => setIncludeHandled(event.target.checked)} />
        {t("Include previously handled samples", "包含已送標或已標的樣本")}</label>
      <label><input type="checkbox" checked={newRound} onChange={(event) => setNewRound(event.target.checked)} />
        {t("Record as a new round", "記為新回合")}</label>
      <button type="button" className="workspace-secondary" onClick={() => void send()}>{busy ? t("Sending…", "正在送標…") : t("Send", "送標")}</button>
    </fieldset>
    {result && <p role="status">{t(`Sent ${result.sent} samples. Open Labeling to start this batch.`, `已送出 ${result.sent} 筆樣本。可在 Labeling 開始此批次。`)}</p>}
    {error && <p role="alert">{error}</p>}
  </details>;
}

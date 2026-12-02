import { useEffect, useState } from "react";
import { api, type AnomalyReferenceInput, type AnomalyReferenceObject } from "./api";
import { useUiLanguage } from "./UiLanguage";

export default function AnomalyReferencePicker({ modelId, runId, value, onChange, disabled }: {
  modelId?: string;
  runId?: string;
  value: AnomalyReferenceInput | null;
  onChange: (value: AnomalyReferenceInput | null) => void;
  disabled: boolean;
}) {
  const { t } = useUiLanguage();
  const [pickSource, setPickSource] = useState<"target" | "training">("target");
  const [query, setQuery] = useState("");
  const [offset, setOffset] = useState(0);
  const [items, setItems] = useState<AnomalyReferenceObject[]>([]);
  const [total, setTotal] = useState(0);
  const [error, setError] = useState("");
  const source = runId && modelId ? pickSource : runId ? "target" : "training";
  const sourceId = source === "target" ? runId : modelId;
  const selected = sourceId && (value?.reference_run_id === sourceId || value?.reference_model_id === sourceId)
    ? value?.reference_index : undefined;

  useEffect(() => {
    setItems([]);
    setTotal(0);
    setError("");
    if (!sourceId) return;
    const controller = new AbortController();
    void api.anomalyReferenceOptions(sourceId, query, offset, controller.signal).then((result) => {
      if (!controller.signal.aborted) { setItems(result.items); setTotal(result.total); }
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : t("References could not be loaded.", "無法載入參考物件。"));
    });
    return () => controller.abort();
  }, [sourceId, query, offset, t]);

  if (!sourceId) return <p>{t("Build a model or score the targets to choose a reference.", "先建模或套用偵測，即可選擇參考物件。")}</p>;

  function select(index: string) {
    if (!index) { onChange(null); return; }
    onChange(source === "target"
      ? { reference_run_id: sourceId, reference_index: Number(index) }
      : { reference_model_id: sourceId, reference_index: Number(index) });
  }

  return <fieldset className="anomaly-reference-picker" disabled={disabled}>
    <legend>{t("Reference object", "參考物件")}</legend>
    <div className="anomaly-persist-controls">
      {modelId && runId && <label>{t("Source", "參考來源")}<select value={source} onChange={(event) => {
        setPickSource(event.target.value as typeof pickSource); setOffset(0); onChange(null);
      }}>
        <option value="target">{t("Scored targets", "套用偵測結果")}</option>
        <option value="training">{t("Training examples", "建模範例")}</option>
      </select></label>}
      <label>{t("Filter by filename or class", "按檔名或類別篩選")}<input value={query} maxLength={256} onChange={(event) => { setQuery(event.target.value); setOffset(0); }} /></label>
      <label>{t("Choose one object", "選擇一個物件")}<select value={selected ?? ""} onChange={(event) => select(event.target.value)}>
        <option value="">{t("Select a reference", "請選擇範本")}</option>
        {selected !== undefined && !items.some((item) => item.index === selected) && <option value={selected}>{t("Selected object", "已選物件")} #{selected + 1}</option>}
        {items.map((item) => <option key={item.index} value={item.index}>{item.filename} · {item.label} #{item.obj_index + 1}</option>)}
      </select></label>
    </div>
    {(total > 100 || offset > 0) && <div className="anomaly-reference-pages">
      <button type="button" className="secondary-action" disabled={offset === 0} onClick={() => setOffset((current) => current - 100)}>{t("Previous", "上一頁")}</button>
      <span>{offset + 1}–{offset + items.length} / {total}</span>
      <button type="button" className="secondary-action" disabled={offset + 100 >= total} onClick={() => setOffset((current) => current + 100)}>{t("Next", "下一頁")}</button>
    </div>}
    {error && <p role="alert">{error}</p>}
    {selected !== undefined && <img className="anomaly-reference-image" alt={t("Reference crop", "範本物件裁切")} src={source === "target"
      ? api.anomalyObjectImageUrl(sourceId, selected, "preview") : api.anomalyTrainingObjectImageUrl(sourceId, selected)} />}
  </fieldset>;
}

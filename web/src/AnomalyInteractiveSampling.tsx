import { useEffect, useState, type CSSProperties } from "react";
import AnomalyReferencePicker from "./AnomalyReferencePicker";
import { api, type AnomalyReferenceInput, type AnomalyRun, type AnomalySamplingItem, type AnomalySamplingMode } from "./api";
import { useUiLanguage } from "./UiLanguage";
import "./anomalySampling.css";

const modes = ["novelty", "confusion", "balanced", "pure"] as const;

export default function AnomalyInteractiveSampling({ run, trainingModelId, disabled, onCurationCountChange }: {
  run: AnomalyRun;
  trainingModelId?: string;
  disabled: boolean;
  onCurationCountChange: (count: number) => void;
}) {
  const { t } = useUiLanguage();
  const maxK = Math.max(1, Math.min(48, run.n_objects));
  const [open, setOpen] = useState(false);
  const [similarOpen, setSimilarOpen] = useState(false);
  const [k, setK] = useState(Math.min(12, maxK));
  const [similarK, setSimilarK] = useState(Math.min(12, Math.max(1, maxK - 1)));
  const [perCluster, setPerCluster] = useState(2);
  const [columns, setColumns] = useState(3);
  const [height, setHeight] = useState(200);
  const [mode, setMode] = useState<AnomalySamplingMode>("novelty");
  const [options, setOptions] = useState<Record<AnomalySamplingMode, AnomalySamplingItem[] | null> | null>(null);
  const [reference, setReference] = useState<AnomalyReferenceInput | null>(null);
  const [similar, setSimilar] = useState<{ revision: number; items: AnomalySamplingItem[] } | null>(null);
  const [includeHandled, setIncludeHandled] = useState(false);
  const [newRound, setNewRound] = useState(true);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const { run_id: runId, revision } = run;

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setOptions(null);
    setError("");
    void api.anomalySampling(runId, revision, k, perCluster, controller.signal).then((result) => {
      if (!controller.signal.aborted) setOptions(result.options);
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : t("Sampling failed.", "無法載入選樣。"));
    });
    return () => controller.abort();
  }, [open, runId, revision, k, perCluster, t]);

  const names = {
    novelty: t("Prioritize novel anomalies", "偏異常（稀有或未見物件優先）"),
    confusion: t("Target confused classes", "最難分辨是哪一種"),
    balanced: t("Balance anomaly and class uncertainty", "又異常又難分種類"),
    pure: t("Anomaly score only", "純異常分數"),
  };
  const selectedMode = options?.[mode] ? mode : "pure";
  const selected = options?.[selectedMode] ?? [];
  const similarItems = similar?.revision === revision ? similar.items : [];

  function badge(items: AnomalySamplingItem[]) {
    const normal = items.filter((item) => item.verdict === "正常").length;
    const unusual = items.filter((item) => item.verdict === "可疑").length;
    const unknown = items.filter((item) => item.verdict === "Unknown").length;
    return options?.novelty
      ? t(`${normal} normal · ${items.length - normal - unknown} classified · ${unknown} unknown`, `正常 ${normal} · 類別 ${items.length - normal - unknown} · 未知 ${unknown}`)
      : t(`${unusual} suspected · ${normal} normal`, `可疑 ${unusual} · 正常 ${normal}`);
  }

  function wall(items: AnomalySamplingItem[], isSimilar = false) {
    return <div className="anomaly-sampling-wall" style={{ "--sampling-columns": isSimilar ? 4 : columns } as CSSProperties}>
      {items.map((item) => <figure key={item.index}>
        <img src={api.anomalyObjectImageUrl(runId, item.index, "preview")} loading="lazy" alt={item.filename} style={{ height: isSimilar ? 140 : height }} />
        <figcaption><strong>{item.label || "—"} · {item.filename}</strong>
          {isSimilar ? <span>{t("Similarity", "相似度")} {item.priority.toFixed(3)}</span>
            : <span>{item.verdict === "正常" ? t("Normal", "正常") : item.verdict === "可疑" ? t("Suspected", "可疑") : item.verdict}
              {" · "}{t("Anomaly", "異常")} {item.score.toFixed(3)}</span>}
        </figcaption>
      </figure>)}
    </div>;
  }

  async function action(operation: () => Promise<void>) {
    setBusy(true); setError(""); setNotice("");
    try { await operation(); }
    catch (reason) { setError(reason instanceof Error ? reason.message : t("Sampling request failed.", "選樣操作失敗。")); }
    finally { setBusy(false); }
  }

  function queue(items: AnomalySamplingItem[], strategy: AnomalySamplingMode | "similar") {
    void action(async () => {
      const result = await api.queueAnomalySampling(runId, { expected_revision: revision, indices: items.map((item) => item.index), strategy });
      onCurationCountChange(result.total);
      setNotice(t(`Added ${result.added} objects to Curation.`, `已將 ${result.added} 個物件加入策展。`));
    });
  }

  function send() {
    void action(async () => {
      const result = await api.sendAnomalySampling(runId, {
        expected_revision: revision, indices: selected.map((item) => item.index), strategy: selectedMode,
        include_handled: includeHandled, new_round: newRound,
      });
      setNotice(t(`Sent ${result.sent} original images to the local Labeling inbox. Round ${result.round_id}.`,
        `已將 ${result.sent} 張原圖送至本機 Labeling。標註回合 ${result.round_id}。`));
    });
  }

  return <section className="anomaly-card" data-testid="anomaly-interactive-sampling">
    <h2 id="anomaly-sampling-title" tabIndex={-1}>{t("Sample scored objects for review", "挑樣送人工標註")}</h2>
    <details onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>{t("Choose a sampling strategy", "2 × 2 取樣策略")}</summary>
      {open && <div className="anomaly-sampling-content">
        <label>{t("Objects to select", "挑選物件數")} <input type="range" min={1} max={maxK} value={k} disabled={disabled || busy || maxK === 1} onChange={(event) => setK(event.target.valueAsNumber)} /> <output>{k}</output></label>
        <label>{t("Maximum per cluster", "每群上限")} <input type="range" min={1} max={5} value={perCluster} disabled={disabled || busy} onChange={(event) => setPerCluster(event.target.valueAsNumber)} /> <output>{perCluster}</output></label>
        {!options && !error && <p role="status">{t("Ranking scored objects…", "正在排序已評分物件…")}</p>}
        {options && <>
          <div className="anomaly-sampling-modes" role="group" aria-label={t("Sampling strategy", "取樣策略")}>
            {modes.map((id) => <button type="button" key={id} disabled={disabled || busy || !options[id]} data-testid={`anomaly-sample-${id}`}
              onClick={() => setMode(id)} aria-pressed={selectedMode === id}>
              <strong>{names[id]}</strong><span>{options[id] ? badge(options[id]) : t("Requires a working classification head", "需要能分辨瑕疵種類的分類頭")}</span>
            </button>)}
          </div>
          <label>{t("Images per row", "每列張數")} <input type="range" min={2} max={6} value={columns} onChange={(event) => setColumns(event.target.valueAsNumber)} /> <output>{columns}</output></label>
          <label>{t("Thumbnail height", "縮圖高度")} <input type="range" min={120} max={400} step={10} value={height} onChange={(event) => setHeight(event.target.valueAsNumber)} /> <output>{height}px</output></label>
          {wall(selected)}
          <div className="anomaly-sampling-actions">
            <button type="button" className="secondary-action" disabled={disabled || busy || !selected.length} onClick={() => queue(selected, selectedMode)}>{t("Add queue to Curation", "將佇列加入策展清單")}</button>
            <label><input type="checkbox" checked={includeHandled} disabled={busy} onChange={(event) => setIncludeHandled(event.target.checked)} /> {t("Include previously handled images", "包含已送標或已標註影像")}</label>
            <label><input type="checkbox" checked={newRound} disabled={busy} onChange={(event) => setNewRound(event.target.checked)} /> {t("Start a new round", "記為新回合")}</label>
            <button type="button" className="run-button" data-testid="anomaly-sampling-labeling" disabled={disabled || busy || !selected.length} onClick={send}>{t("Send straight to Labeling", "直送 Labeling 覆核")}</button>
          </div>
        </>}
      </div>}
    </details>
    <details onToggle={(event) => setSimilarOpen(event.currentTarget.open)}>
      <summary>{t("Find similar objects", "找同款物件")}</summary>
      {similarOpen && <div className="anomaly-sampling-content">
        <AnomalyReferencePicker modelId={trainingModelId} runId={runId} value={reference} onChange={(value) => { setReference(value); setSimilar(null); }} disabled={busy || disabled} />
        <label>{t("Similar objects to select", "挑選最相似的物件數")} <input type="range" min={1} max={Math.max(1, Math.min(48, run.n_objects - 1))} value={similarK}
          onChange={(event) => { setSimilarK(event.target.valueAsNumber); setSimilar(null); }} /> <output>{similarK}</output></label>
        <div className="anomaly-sampling-actions">
          <button type="button" className="run-button" disabled={disabled || busy || !reference || run.n_objects < 2} onClick={() => void action(async () => {
            setSimilar(await api.anomalySimilar(runId, { ...reference, expected_revision: revision, k: similarK }));
          })}>{t("Rank by similarity", "依相似度排序")}</button>
          <button type="button" className="secondary-action" disabled={disabled || busy || !similarItems.length} onClick={() => queue(similarItems, "similar")}>{t("Add matches to Curation", "將相似物件加入策展")}</button>
        </div>
        {wall(similarItems, true)}
      </div>}
    </details>
    {error && <p role="alert">{error}</p>}
    {notice && <p role="status">{notice}</p>}
  </section>;
}

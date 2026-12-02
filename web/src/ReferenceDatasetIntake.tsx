import { useEffect, useRef, useState, type FormEvent } from "react";
import { request, type FalsePositiveCase } from "./api";
import { referenceDatasetApi, type ReferenceDatasetSummary } from "./referenceDatasetApi";
import { useUiLanguage } from "./UiLanguage";

type Props = {
  caseId?: string;
  caseRevision?: number;
  datasets?: ReferenceDatasetSummary[];
  onImported: (cases: FalsePositiveCase[]) => void;
};
type IntakeResult = { cases: FalsePositiveCase[]; added_sources: number; added_regions: number };

export function ReferenceDatasetIntake({ caseId, caseRevision, datasets, onImported }: Props) {
  const { t } = useUiLanguage();
  const [available, setAvailable] = useState<ReferenceDatasetSummary[]>([]);
  const [selected, setSelected] = useState("");
  const [title, setTitle] = useState("");
  const [sourceKind, setSourceKind] = useState<"original" | "screenshot">("original");
  const [split, setSplit] = useState(false);
  const [loading, setLoading] = useState(!datasets);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const lastOperation = useRef<{ settings: string; id: string } | undefined>(undefined);
  const options = datasets ?? available;
  const dataset = options.find((item) => item.id === selected);

  useEffect(() => {
    if (datasets) {
      setLoading(false);
      return;
    }
    let current = true;
    void referenceDatasetApi.list().then(({ items }) => { if (current) setAvailable(items); })
      .catch((reason: Error) => { if (current) setError(reason.message); })
      .finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, [datasets]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!dataset || busy || (caseId && !caseRevision)) return;
    const input = {
      source_kind: sourceKind,
      mode: caseId ? "append" : split ? "split" : "grouped",
      ...(caseId ? { case_id: caseId, expected_revision: caseRevision } : { title: title.trim() }),
    };
    const settings = JSON.stringify([dataset.id, input]);
    const operation = lastOperation.current?.settings === settings
      ? lastOperation.current
      : { settings, id: window.crypto.randomUUID() };
    lastOperation.current = operation;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const result = await request<IntakeResult>(`/api/v1/fp-reference-datasets/${encodeURIComponent(dataset.id)}/intake`, {
        method: "POST", body: JSON.stringify({ ...input, operation_id: operation.id }),
      });
      setNotice(t(`Imported ${result.added_sources} image sources and ${result.added_regions} regions.`,
        `已匯入 ${result.added_sources} 個影像來源和 ${result.added_regions} 個區域。`));
      onImported(result.cases);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not import dataset", "無法匯入資料集"));
    } finally {
      setBusy(false);
    }
  }

  return <form data-testid="reference-dataset-intake" onSubmit={(event) => void submit(event)}>
    <p className="fp-muted">{t("Imported predictions and human annotations keep their original roles. Review is still pending.", "預測與人工標註會保留來源角色，匯入的區域仍待人工覆核。")}</p>
    {loading && <p role="status">{t("Loading datasets…", "載入資料集…")}</p>}
    {error && <p role="alert" className="alert alert-error">{error}</p>}
    {notice && <p role="status" className="alert alert-info">{notice}</p>}
    {!loading && options.length === 0 && <p className="fp-muted">{t("Import and save a dataset in the Investigation dataset library first.", "請先在「調查資料庫」匯入並保存資料集。")}</p>}
    {options.length > 0 && <>
      <div className="diagnostic-explanation-controls">
        <label>{t("Saved dataset", "選擇已匯入資料集")}
          <select data-testid="intake-reference-dataset" value={selected} disabled={busy} onChange={(event) => setSelected(event.target.value)}>
            <option value="">{t("Choose dataset", "選擇資料集")}</option>
            {options.map((item) => <option key={item.id} value={item.id}>{item.name} · {item.image_count} {t("images", "張圖片")}</option>)}
          </select>
        </label>
        <label>{t("Image source type", "本批影像來源")}
          <select value={sourceKind} disabled={busy} onChange={(event) => setSourceKind(event.target.value as typeof sourceKind)}>
            <option value="original">{t("Original image", "原圖")}</option>
            <option value="screenshot">{t("Screenshot", "截圖")}</option>
          </select>
        </label>
        {!caseId && <label>{t("Case title", "本批案件名稱")}<input value={title} maxLength={240} disabled={busy}
          onChange={(event) => setTitle(event.target.value)} /></label>}
      </div>
      {!caseId && <p><label><input type="checkbox" checked={split} disabled={busy} onChange={(event) => setSplit(event.target.checked)} />
        {t("Create a separate case for each image", "每張圖片建立獨立案件")}</label></p>}
      <button type="submit" className="secondary-action" data-testid="confirm-reference-dataset-intake" disabled={busy || !dataset || !dataset.image_count || Boolean(caseId && !caseRevision)}>
        {busy ? t("Importing dataset…", "匯入案件中…") : t("Confirm case import", "確認匯入案件")}
      </button>
    </>}
  </form>;
}

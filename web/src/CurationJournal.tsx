import { useState } from "react";
import { api, type CurationJournal as Journal } from "./api";
import { useUiLanguage } from "./UiLanguage";

export default function CurationJournal({ runId, selection, onReselect }: {
  runId: string;
  selection: number[];
  onReselect: (indices: number[]) => void;
}) {
  const { t } = useUiLanguage();
  const [journal, setJournal] = useState<Journal>();
  const [reason, setReason] = useState("");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function perform(operation: () => Promise<void>) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await operation();
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : t("The journal action failed.", "無法更新策展日誌。"));
    } finally {
      setBusy(false);
    }
  }

  return <details className="curation-journal" data-testid="curation-journal" onToggle={(event) => {
    if (event.currentTarget.open && !busy) void perform(async () => setJournal(await api.curationJournal()));
  }}>
    <summary>{t("Curation journal", "策展日誌")}</summary>
    <form onSubmit={(event) => {
      event.preventDefault();
      if (busy || !selection.length || !reason.trim()) return;
      void perform(async () => {
        const entry = await api.saveCurationJournal(runId, selection, reason.trim());
        setReason("");
        setJournal(await api.curationJournal());
        setNotice(t(`Recorded ${entry.n} selected records.`, `已記錄 ${entry.n} 筆選取及理由。`));
      });
    }}>
      <label>{t("Reason for this selection", "這次選取的理由")}
        <input value={reason} maxLength={2000} onChange={(event) => setReason(event.target.value)}
          placeholder={t("For example, ambiguous labels to review", "例如：疑似標錯，待覆核")} />
      </label>
      <button className="workspace-secondary" type="submit" data-testid="curation-journal-save"
        disabled={busy || !selection.length || !reason.trim()}>{t(`Record selection (${selection.length})`, `記錄目前選取（${selection.length} 筆）`)}</button>
    </form>
    {error && <p role="alert">{error}</p>}
    {notice && <p role="status">{notice}</p>}
    {journal?.total ? <>
      <p>{t(`${journal.total} entries, newest first.`, `共 ${journal.total} 筆，最新紀錄在上。`)}</p>
      <ul>{journal.entries.map(({ id, ts, reason: entryReason, n }) => <li key={id}>
        <span><strong>{ts}</strong> · {t(`${n} records`, `${n} 筆`)} · {entryReason}</span>
        <button className="workspace-secondary" type="button" data-testid="curation-journal-reselect" disabled={busy}
          onClick={() => void perform(async () => {
            const { indices, recorded } = await api.curationJournalSelection(runId, id);
            if (!indices.length) {
              setNotice(t("None of this batch belongs to the current dataset.", "目前資料集找不到這批影像。"));
              return;
            }
            onReselect(indices);
            setNotice(t(`Reselected ${indices.length} of ${recorded} records.`, `已重選 ${indices.length}／${recorded} 筆。`));
          })}>{t("Reselect", "重選")}</button>
      </li>)}</ul>
      <button className="workspace-secondary" type="button" data-testid="curation-journal-export" disabled={busy}
        onClick={() => void perform(async () => {
          const url = URL.createObjectURL(await api.curationJournalCsv());
          const link = document.createElement("a");
          link.href = url;
          link.download = "curation_log.csv";
          link.click();
          window.setTimeout(() => URL.revokeObjectURL(url), 0);
        })}>{t("Export journal CSV", "匯出策展日誌 CSV")}</button>
    </> : journal && <p>{t("No entries yet. Select records and save a reason above.", "尚無紀錄。選取資料後填寫理由即可儲存。")}</p>}
  </details>;
}

import { useEffect, useRef, useState, type FormEvent } from "react";
import { api, type FalsePositiveCase } from "./api";

function fields(value: FalsePositiveCase) {
  return { description: value.description, external_model_id: value.external.model_id,
    threshold: String(value.external.threshold ?? ""), raw_output: value.external.raw_output };
}

export default function FalsePositiveReportedContext({ value, onSaved }: {
  value: FalsePositiveCase;
  onSaved: (value: FalsePositiveCase) => void;
}) {
  const [draft, setDraft] = useState(() => fields(value));
  const previous = useRef(fields(value));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [open, setOpen] = useState(() => !value.items.some((item) => !item.withdrawn));

  useEffect(() => {
    const prior = previous.current;
    const next = fields(value);
    setDraft((current) => JSON.stringify(current) === JSON.stringify(prior) ? next : current);
    previous.current = next;
  }, [value]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const latest = await api.updateFalsePositiveReportContext(value.id, value.revision, draft);
      setDraft(fields(latest));
      onSaved(latest);
      setNotice("報案資訊已儲存。");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "無法儲存報案資訊。");
    } finally {
      setBusy(false);
    }
  }

  return <details className="fp-card fp-reference-library" data-testid="fp-reported-context" open={open}
    onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>報案資訊／模型輸出</summary>
    <form className="fp-form" onSubmit={(event) => void submit(event)}>
      <label className="fp-form-wide">報案描述
        <textarea value={draft.description} onChange={(event) => setDraft({ ...draft, description: event.target.value })} rows={3} maxLength={10000} disabled={busy} />
      </label>
      <label>模型版本
        <input value={draft.external_model_id} onChange={(event) => setDraft({ ...draft, external_model_id: event.target.value })} maxLength={240} disabled={busy} />
      </label>
      <label>門檻
        <input value={draft.threshold} onChange={(event) => setDraft({ ...draft, threshold: event.target.value })} maxLength={120} disabled={busy} />
      </label>
      <label className="fp-form-wide">原始輸出紀錄
        <textarea value={draft.raw_output} onChange={(event) => setDraft({ ...draft, raw_output: event.target.value })} rows={3} maxLength={20000} disabled={busy} />
      </label>
      <button type="submit" className="fp-secondary-button" disabled={busy}>儲存報案資訊</button>
    </form>
    {error && <p className="alert alert-error" role="alert">{error}</p>}
    {notice && <p role="status">{notice}</p>}
  </details>;
}

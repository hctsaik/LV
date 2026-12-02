import { useEffect, useState, type FormEvent } from "react";
import { request, type FalsePositiveCase, type FalsePositiveCandidate, type FalsePositiveRegion } from "./api";
import { useUiLanguage } from "./UiLanguage";

type RegionKind = "region" | "candidate";
type RevisionOperation = "revise" | "withdraw" | "restore";
type RegionTarget = FalsePositiveRegion | FalsePositiveCandidate;
export type CaseRegionChange = { kind: RegionKind; targetId: string; operation: RevisionOperation };
type OnChanged = (caseView: FalsePositiveCase, change: CaseRegionChange) => void;

function targetLabel(target: RegionTarget) {
  return ("label" in target && typeof target.label === "string") ? target.label : "";
}

async function updateRegion(caseId: string, caseRevision: number, change: CaseRegionChange,
  reason: string, correction?: { label: string; roi?: FalsePositiveRegion["roi"] }) {
  const path = `/api/v1/fp-cases/${encodeURIComponent(caseId)}/${change.kind === "region" ? "regions" : "candidates"}/${encodeURIComponent(change.targetId)}/revision`;
  return request<{ case: FalsePositiveCase; item_id: string }>(path, {
    method: "PATCH",
    body: JSON.stringify({ expected_revision: caseRevision, operation: change.operation, reason, ...correction }),
  });
}

export function CaseRegionRevisionEditor({ caseId, caseRevision, kind, target, drawnRoi, onChanged, disabled = false }: {
  caseId: string;
  caseRevision: number;
  kind: RegionKind;
  target: RegionTarget;
  drawnRoi?: FalsePositiveRegion["roi"] | null;
  onChanged: OnChanged;
  disabled?: boolean;
}) {
  const { t } = useUiLanguage();
  const currentLabel = targetLabel(target);
  const [label, setLabel] = useState(currentLabel);
  const [reason, setReason] = useState("");
  const [useDraw, setUseDraw] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const blocked = busy || disabled;
  const region = kind === "region";

  useEffect(() => { setLabel(currentLabel); }, [currentLabel, target.id]);

  async function apply(operation: "revise" | "withdraw") {
    if (blocked || !reason.trim()) return;
    setBusy(true);
    setError("");
    setNotice("");
    const change = { kind, targetId: target.id, operation };
    const correction = operation === "revise" ? { label, ...(region && useDraw && drawnRoi ? { roi: drawnRoi } : {}) } : undefined;
    try {
      const response = await updateRegion(caseId, caseRevision, change, reason.trim(), correction);
      onChanged(response.case, change);
      setReason("");
      setUseDraw(false);
      setNotice(t("Correction saved.", "修正已保存。"));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("Could not update this item.", "此項目無法更新。"));
    } finally {
      setBusy(false);
    }
  }

  return <details data-testid={`case-${kind}-revision-editor`}>
    <summary>{region ? t("Correct or withdraw this region", "修正／撤回這個區域") : t("Correct or withdraw this candidate", "修正／撤回候選")}</summary>
    <div className="diagnostic-explanation-controls">
      <label>{t("Corrected class or issue name", "修正類別／爭議名稱")}
        <input value={label} maxLength={256} disabled={blocked} onChange={(event) => setLabel(event.target.value)} />
      </label>
      <label>{t("Reason for correction or withdrawal", "修正／撤回原因")}
        <input value={reason} maxLength={4000} disabled={blocked} onChange={(event) => setReason(event.target.value)} />
      </label>
    </div>
    {region && <label><input type="checkbox" disabled={blocked || !drawnRoi} checked={Boolean(drawnRoi && useDraw)}
      onChange={(event) => setUseDraw(event.target.checked)} /> {t("Use the latest drawn region above", "使用上方最新圈選範圍")}</label>}
    {!region && <p className="fp-muted">{t("The candidate rectangle is tied to the original search evidence.", "候選範圍會保留原搜尋證據中的座標。")}</p>}
    <div className="fp-form-actions">
      <button type="button" className="fp-secondary-button" data-testid={`save-${kind}-revision`} disabled={blocked || !reason.trim()}
        onClick={() => void apply("revise")}>
        {region ? t("Save region correction", "儲存區域修正") : t("Save candidate correction", "儲存候選修正")}
      </button>
      <button type="button" className="fp-secondary-button" data-testid={`withdraw-${kind}`} disabled={blocked || !reason.trim()}
        onClick={() => void apply("withdraw")}>
        {region ? t("Withdraw region", "撤回區域") : t("Withdraw candidate", "撤回候選")}
      </button>
    </div>
    {error && <p role="alert" className="alert alert-error">{error}</p>}
    {notice && <p role="status">{notice}</p>}
  </details>;
}

export function WithdrawnCaseRegions({ caseData, onChanged }: { caseData: FalsePositiveCase; onChanged: OnChanged }) {
  const { t } = useUiLanguage();
  const [selectedId, setSelectedId] = useState("");
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const rows = [
    ...caseData.items.filter((item) => item.withdrawn).map((item) => ({ kind: "region" as const, item })),
    ...caseData.candidates.filter((item) => item.withdrawn).map((item) => ({ kind: "candidate" as const, item })),
  ];
  const selected = rows.find(({ item }) => item.id === selectedId) || rows[0];
  if (!selected) return null;

  async function restore(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !reason.trim()) return;
    setBusy(true);
    setError("");
    const change = { kind: selected.kind, targetId: selected.item.id, operation: "restore" as const };
    try {
      const response = await updateRegion(caseData.id, caseData.revision, change, reason.trim());
      onChanged(response.case, change);
      setReason("");
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("Could not restore this item.", "此項目無法恢復。"));
    } finally {
      setBusy(false);
    }
  }

  return <details className="fp-card" data-testid="withdrawn-case-regions">
    <summary>{t("Withdrawn regions and candidates", "已撤回區域與候選")}</summary>
    <form className="fp-form" onSubmit={(event) => void restore(event)}>
      <label>{t("Item to restore", "恢復項目")}
        <select value={selected.item.id} disabled={busy} onChange={(event) => {
          setSelectedId(event.target.value);
          setReason("");
          setError("");
        }}>
          {rows.map(({ kind, item }) => <option key={`${kind}-${item.id}`} value={item.id}>
            {kind === "region" ? t("Region", "區域") : t("Candidate", "候選")} · {targetLabel(item) || ("source" in item ? item.source.name : item.id)} · {item.id}
          </option>)}
        </select>
      </label>
      <label>{t("Reason for restoration", "恢復原因")}
        <input value={reason} maxLength={4000} disabled={busy} onChange={(event) => setReason(event.target.value)} />
      </label>
      <button type="submit" className="fp-secondary-button" data-testid="restore-case-region" disabled={busy || !reason.trim()}>
        {t("Restore and review again", "恢復並重新覆核")}
      </button>
      {error && <p role="alert" className="alert alert-error">{error}</p>}
    </form>
  </details>;
}

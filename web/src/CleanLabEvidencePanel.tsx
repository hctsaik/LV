import { useState } from "react";
import { api, type CleanLabEvidence, type CleanLabEvidenceItem, type CleanLabCandidate } from "./api";
import SourceImagePreview from "./SourceImagePreview";
import { useUiLanguage } from "./UiLanguage";

export function consensusText(value: CleanLabCandidate["consensus"], t: (en: string, zh: string) => string) {
  return value === "tie" ? t("Tie", "平票") : value === "weak" ? t("No majority", "未過半") : t("Majority", "過半");
}

function Example({ item, runId }: {item: CleanLabEvidenceItem; runId: string}) {
  const { t } = useUiLanguage();
  const [failed, setFailed] = useState(false);
  const number = item.obj_index === null ? "" : " · " + t("object", "物件") + " " + (item.obj_index + 1);
  const name = item.filename + number;
  return <article data-index={item.index}>
    {failed ? <button type="button" className="workspace-secondary" onClick={() => setFailed(false)}>
      {t("Retry thumbnail", "重試縮圖")}
    </button> : <SourceImagePreview src={api.runImageUrl(runId, item.index)} filename={name} box={item.bbox}>
      <img loading="lazy" alt={name} onError={() => setFailed(true)}
        src={item.obj_index !== null ? api.runObjectCropUrl(runId, item.index) : api.runImageUrl(runId, item.index) + "/thumbnail"} />
    </SourceImagePreview>}
    <span title={name}>{item.label}{number}</span>
    <small title={item.filename}>{item.filename}</small>
    <small>{item.cosine.toFixed(3)} · {item.in_vote ? t("voted", "計入投票") : t("not a voter", "未參與投票")}</small>
    {item.same_image && <small>{t("same image", "同張原圖")}</small>}
  </article>;
}

export default function CleanLabEvidencePanel({runId, evidence, error, retry}: {
  runId: string; evidence: CleanLabEvidence | null; error: string; retry: () => void;
}) {
  const { t } = useUiLanguage();
  return <section className="cleanlab-evidence" aria-label={t("Neighbor evidence", "近鄰證據")}>
    <header><h3>{t("Neighbor evidence", "近鄰證據")}</h3>
      <span>{evidence ? `${evidence.effective_k} · ${consensusText(evidence.consensus, t)}` : !error && t("Loading…", "載入中…")}</span></header>
    {error && <p role="alert">{error} <button type="button" className="workspace-secondary" onClick={retry}>
      {t("Retry evidence", "重試證據")}</button></p>}
    {evidence && <>
      <div className="cleanlab-vote-counts">{Object.entries(evidence.vote_counts).map(([label, count]) =>
        <span key={label}>{label} {count}/{evidence.effective_k}</span>)}</div>
      <div className="cleanlab-evidence-columns">
        {([
          [t("Voters", "投票近鄰"), evidence.voters],
          [t("Current-label examples", "目前類別對照"), evidence.own_examples],
          [t("Suggested-label examples", "建議類別對照"), evidence.suggested_examples],
        ] as const).map(([heading, items]) => <section key={heading}>
          <h4>{heading} · {items.length}</h4>
          <div className="cleanlab-evidence-items">{items.map(item =>
            <Example key={item.record_id} item={item} runId={runId} />)}</div>
        </section>)}
      </div>
    </>}
  </section>;
}

import { useEffect, useState } from "react";
import { api, type ActiveLearningRound, type CoverageCandidateHandoff } from "./api";
import { useUiLanguage } from "./UiLanguage";

export default function CoverageLabelingHandoff({ runId, viewId, count, disabled }: {
  runId: string;
  viewId: string;
  count: number;
  disabled: boolean;
}) {
  const { t } = useUiLanguage();
  const [includeHandled, setIncludeHandled] = useState(false);
  const [newRound, setNewRound] = useState(true);
  const [roundId, setRoundId] = useState("");
  const [rounds, setRounds] = useState<ActiveLearningRound[]>([]);
  const [result, setResult] = useState<CoverageCandidateHandoff | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (newRound) return;
    let current = true;
    api.activeLearningRounds().then(({ rounds }) => { if (current) setRounds(rounds); })
      .catch(() => { if (current) setRounds([]); });
    return () => { current = false; };
  }, [newRound]);

  async function send() {
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const sent = await api.sendCoverageCandidatesToLabeling(runId, {
        view_id: viewId, count, include_handled: includeHandled, new_round: newRound,
        ...(!newRound && roundId ? { round_id: roundId } : {}),
      });
      setResult(sent);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not send Coverage candidates to Labeling.", "無法將 Coverage 候選送標。"));
    } finally {
      setBusy(false);
    }
  }

  return <section className="coverage-details coverage-labeling" aria-labelledby="coverage-labeling-title" data-testid="coverage-labeling-handoff">
    <h4 id="coverage-labeling-title">{t("Label these candidates from scratch", "由 Labeling 從頭標註候選")}</h4>
    <p>{t("Submit the ranked batch as fresh samples. Nearest main classes are saved as provisional context. Apply completed labels in Curation → Labeling feedback.",
      "依目前排序送出這批新樣本。最近主資料類別會保留為暫定資訊。標完可從策展清單的「標註回饋」套用。")}</p>
    <div className="coverage-labeling-options">
      <label><input type="checkbox" data-testid="coverage-labeling-include-handled" checked={includeHandled} disabled={busy}
        onChange={(event) => setIncludeHandled(event.target.checked)} />
        {t("Include previously handled samples", "仍包含已送標／已標註樣本")}</label>
      <label><input type="checkbox" data-testid="coverage-labeling-new-round" checked={newRound} disabled={busy}
        onChange={(event) => setNewRound(event.target.checked)} />{t("Record as a new round", "記為新回合")}</label>
      {!newRound && rounds.length > 0 && <label>{t("Active-learning round", "主動學習回合")}
        <select data-testid="coverage-labeling-round" value={roundId} disabled={busy} onChange={(event) => setRoundId(event.target.value)}>
          <option value="">{t("Latest round", "最近回合")}</option>
          {rounds.map((round) => <option key={round.round_id} value={round.round_id}>{round.round_id} · {round.strategy}</option>)}
        </select>
      </label>}
    </div>
    <button type="button" className="workspace-secondary" data-testid="coverage-send-labeling" disabled={disabled || busy || count < 1}
      onClick={() => void send()}>{busy ? t("Sending…", "正在送標…")
        : t(`Send top ${count} to Labeling`, `送這批到 Labeling 標註（${count}）`)}</button>
    {error && <p role="alert" className="coverage-labeling-error">{error}</p>}
    {result && <p role="status" data-testid="coverage-labeling-status">
      {t(`Saved ${result.sent} samples to the local Labeling inbox.`, `已將 ${result.sent} 筆新樣本送到本機 Labeling 收件匣。`)}
      {result.skipped_handled > 0 && t(` Skipped ${result.skipped_handled} previously handled samples.`, ` 已略過 ${result.skipped_handled} 筆已處理樣本。`)}
      <span> · {result.handoff_id} · {t("Round", "回合")} {result.round_id}</span>
    </p>}
  </section>;
}

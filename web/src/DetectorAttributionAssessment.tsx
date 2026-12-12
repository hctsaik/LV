import { useEffect, useState, type FormEvent } from "react";
import { api, type DetectorAssessment, type DetectorPreservationVerdict, type DetectorQuestion } from "./api";
import { useUiLanguage } from "./UiLanguage";

type Props = {
  caseId: string;
  regionId: string;
  jobId: string;
  caseRevision: number;
  onRevision: (revision: number) => void;
  reviewEnabled?: boolean;
  attributionId?: string;
};

export default function DetectorAttributionAssessment({ caseId, regionId, jobId, caseRevision, onRevision, reviewEnabled = true, attributionId }: Props) {
  const { t } = useUiLanguage();
  const [assessment, setAssessment] = useState<DetectorAssessment>();
  const [question, setQuestion] = useState<DetectorQuestion>("class_score");
  const [verdict, setVerdict] = useState<DetectorPreservationVerdict>("uncertain");
  const [reviewer, setReviewer] = useState("");
  const [reason, setReason] = useState("");
  const [checked, setChecked] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    let current = true;
    setError("");
    const load = attributionId ? api.savedAttributionAssessment(caseId, attributionId) : api.detectorAssessment(caseId, regionId, jobId);
    load.then((result) => {
      if (!current) return;
      setAssessment(result);
      setQuestion(result.question);
    }).catch((failure: unknown) => {
      if (current) setError(failure instanceof Error ? failure.message : "無法讀取歸因摘要。");
    });
    return () => { current = false; };
  }, [caseId, regionId, jobId, caseRevision, retry, attributionId]);

  async function save(event: FormEvent<HTMLFormElement>, mode: "question" | "review") {
    event.preventDefault();
    if (!assessment || saving) return;
    setSaving(true);
    setError("");
    try {
      const review = { expected_revision: assessment.case_revision, verdict, reviewer: reviewer.trim(), reason: reason.trim(), checked };
      const result = mode === "question"
        ? attributionId
          ? await api.setSavedAttributionQuestion(caseId, attributionId, { expected_revision: assessment.case_revision, question })
          : await api.setDetectorQuestion(caseId, regionId, jobId, { expected_revision: assessment.case_revision, question })
        : attributionId
          ? await api.reviewSavedAttribution(caseId, attributionId, review)
          : await api.reviewDetectorPerturbations(caseId, regionId, jobId, review);
      setAssessment(result);
      if (mode === "review") setChecked(false);
      onRevision(result.case_revision);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("Could not save the assessment.", "無法保存歸因覆核。"));
    } finally {
      setSaving(false);
    }
  }

  const questionLabels: Record<DetectorQuestion, string> = {
    class_score: t("Selected class or detection score", "指定類別／框分數"),
    box_localization: t("Box position or extent", "框的位置或範圍"),
    postprocessing: t("Threshold or NMS postprocessing", "門檻／NMS 後處理"),
    machine_alarm: t("Production machine alarm", "現場機台報警"),
  };
  const verdictLabels: Record<DetectorPreservationVerdict | "unconfirmed", string> = {
    uncertain: t("Uncertain", "不確定"),
    preserved: t("Target appearance is preserved", "仍保留目標外觀"),
    changed: t("Target appearance has changed", "已改變目標外觀"),
    unconfirmed: t("Awaiting human confirmation", "尚未人工確認"),
  };
  const count = assessment?.variant_sha256.length ?? 0;
  const needs = assessment?.questions.find((item) => item.value === question)?.needs;

  return <div data-testid="detector-attribution-assessment">
    {error && <div className="alert alert-error" role="alert"><p>{error}</p>
      <button type="button" className="secondary-action" onClick={() => setRetry((value) => value + 1)}>
        {t("Reload the assessment", "重新載入歸因覆核")}
      </button>
    </div>}
    {assessment && <>
      <details className="diagnostic-warnings">
        <summary>{t("Investigation question and scope", "調查問題與說明範圍")}</summary>
        <form onSubmit={(event) => void save(event, "question")}>
          <label>{t("Investigation question", "本次調查問題")}
            <select value={question} onChange={(event) => setQuestion(event.target.value as DetectorQuestion)}>
              {assessment.questions.map(({ value }) => <option key={value} value={value}>{questionLabels[value]}</option>)}
            </select>
          </label>
          {needs && <p className="field-note">{needs}</p>}
          <button type="submit" className="secondary-action" disabled={saving}>{t("Save question type", "保存說明題型")}</button>
        </form>
      </details>
      {!assessment.saved_evidence_id ? <p className="field-note">
        {t("Save this analysis to the case before preparing a citable summary and confirming the modified images.", "先保存為案件證據，才能建立可引用摘要與修改圖人工確認。")}
      </p> : <>
        <details className="diagnostic-warnings">
          <summary>{t("Confirm whether modified images preserve the target", "人工確認修改圖是否保留目標外觀")}</summary>
          {count === 0 ? <p>{t("This analysis has no modified-image fingerprints to review.", "本次沒有可供確認的修改圖指紋。")}</p> :
            <form onSubmit={(event) => void save(event, "review")}>
              <div className="diagnostic-explanation-controls">
                <label>{t("Modified-image verdict", "修改圖判讀")}
                  <select value={verdict} onChange={(event) => setVerdict(event.target.value as DetectorPreservationVerdict)}>
                    {(["uncertain", "preserved", "changed"] as const).map((value) => <option key={value} value={value}>{verdictLabels[value]}</option>)}
                  </select>
                </label>
                <label>{t("Modified-image reviewer", "修改圖覆核者")}
                  <input required maxLength={256} value={reviewer} onChange={(event) => setReviewer(event.target.value)} />
                </label>
                <label>{t("Reason for the verdict", "目標保留判讀依據")}
                  <input required maxLength={4000} value={reason} onChange={(event) => setReason(event.target.value)} />
                </label>
              </div>
              <label><input type="checkbox" checked={checked} onChange={(event) => setChecked(event.target.checked)} />
                {t(`I checked all ${count} distinct modified images`, `我已核對本次全部 ${count} 張不同修改圖`)}</label>
              <button type="submit" className="secondary-action" disabled={saving || !reviewEnabled || !checked || !reviewer.trim() || !reason.trim()}>
                {t("Save human verification", "保存修改圖人工確認")}
              </button>
              {assessment.review?.evidence_id && <p role="status" data-testid="detector-preservation-saved">
                {verdictLabels[assessment.review.status]} · {assessment.review.reviewer} · {assessment.review.evidence_id}
              </p>}
            </form>}
        </details>
        {assessment.summary_text && <details className="diagnostic-warnings" open>
          <summary>{t("Controlled evidence summary for the selected score", "指定分數的受控證據摘要")}</summary>
          <div style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }} data-testid="detector-controlled-summary">{assessment.summary_text}</div>
        </details>}
        {assessment.observations.length > 0 && <details className="diagnostic-warnings">
          <summary>{t("Scores for each modified image", "逐張修改圖分數詳細紀錄")}</summary>
          <ul>{assessment.observations.map((row, index) => <li key={`${row.modified_sha256}:${index}`}>{row.text}</li>)}</ul>
        </details>}
      </>}
    </>}
  </div>;
}

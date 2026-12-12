import { useEffect, useState } from "react";
import { api, guardInvestigationWorkspace, localApiUrl, request, type FalsePositiveCase } from "./api";
import DetectorAttributionAssessment from "./DetectorAttributionAssessment";

type Relation = "support" | "opposition" | "pending";
type Props = { caseData: FalsePositiveCase; onCaseUpdated: (value: FalsePositiveCase) => void };

function saveDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

function ReplyAttributionReview({ caseData, attribution, onCaseUpdated }: Props & { attribution: Record<string, unknown> }) {
  const itemId = String(attribution.item_id || "");
  const jobId = String(attribution.job_id || "");
  const attributionId = String(attribution.id || "");
  const [images, setImages] = useState<Array<{ name: string; sha: string }>>([]);
  const [requiredCount, setRequiredCount] = useState(0);
  const [loaded, setLoaded] = useState<string[]>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setImages([]); setLoaded([]); setRequiredCount(0); setError("");
    if (!itemId || !attributionId) { setError("此歸因缺少必要的區域或證據識別資訊。"); return; }
    if (!jobId) {
      api.savedAttributionAssessment(caseData.id, attributionId).then((assessment) => {
        if (!active) return;
        setImages(assessment.available_variants.map((sha) => ({ sha, name: sha })));
        setRequiredCount(assessment.variant_sha256.length);
        if (assessment.variant_sha256.some((sha) => !assessment.available_variants.includes(sha))) setError("部分修改圖無法取得，請恢復原始證據或重新分析。");
      }).catch((failure: unknown) => { if (active) setError(failure instanceof Error ? failure.message : "無法讀取歸因證據。"); });
      return () => { active = false; };
    }
    Promise.all([api.detectorAttributionJob(caseData.id, itemId, jobId), api.detectorAssessment(caseData.id, itemId, jobId)])
      .then(([job, assessment]) => {
        if (!active) return;
        const result = job.result as { asset_names?: string[]; faithfulness?: { rows?: Array<{ modified_image?: string; modified_sha256?: string }> } } | null;
        const allowed = new Set(result?.asset_names || []);
        const unique = new Map<string, string>();
        for (const row of result?.faithfulness?.rows || []) {
          if (row.modified_image && row.modified_sha256 && allowed.has(row.modified_image)) unique.set(row.modified_sha256, row.modified_image);
        }
        setImages([...unique].map(([sha, name]) => ({ sha, name })));
        setRequiredCount(assessment.variant_sha256.length);
        if (assessment.variant_sha256.some((sha) => !unique.has(sha))) setError("部分修改圖無法取得，請恢復原始證據或重新分析。");
      }).catch((failure: unknown) => { if (active) setError(failure instanceof Error ? failure.message : "無法讀取歸因證據。"); });
    return () => { active = false; };
  }, [caseData.id, itemId, jobId, attributionId]);

  if (!itemId || !attributionId) return <p role="alert">{error || "此歸因缺少必要識別資訊。"}</p>;
  return <div className="fp-card" data-testid="reply-attribution-review">
    <h4>核對修改圖與調查題型</h4>
    {error && <p role="alert">{error}</p>}
    {images.map(({ sha, name }, index) => <figure key={sha}>
      <img className="fp-ext-input-preview" src={jobId ? api.detectorAttributionArtifactUrl(caseData.id, itemId, jobId, name) : api.savedAttributionVariantUrl(caseData.id, attributionId, sha)} alt={`修改圖 ${index + 1}`}
        onLoad={() => setLoaded((current) => current.includes(sha) ? current : [...current, sha])}
        onError={() => setError("修改圖檔案無法讀取或內容已變更，請恢復證據或重新分析。")} />
      <figcaption>修改圖 {index + 1} / {images.length} · {sha.slice(0, 12)}</figcaption>
    </figure>)}
    {!error && requiredCount > 0 && loaded.length < requiredCount && <p role="status">正在核對修改圖 {loaded.length} / {requiredCount}。</p>}
    <DetectorAttributionAssessment caseId={caseData.id} regionId={itemId} jobId={jobId} caseRevision={caseData.revision}
      attributionId={jobId ? undefined : attributionId} reviewEnabled={!error && requiredCount > 0 && loaded.length === requiredCount}
      onRevision={() => { void api.falsePositiveCase(caseData.id).then(onCaseUpdated).catch(() => setError("已保存覆核，無法重新讀取案件。")); }} />
  </div>;
}

export default function FalsePositiveReplyEditor({ caseData, onCaseUpdated }: Props) {
  const [text, setText] = useState("");
  const [evidence, setEvidence] = useState<string[]>([]);
  const [images, setImages] = useState<string[]>([]);
  const [relations, setRelations] = useState<Record<string, Relation>>({});
  const [status, setStatus] = useState<"draft" | "replied">("draft");
  const [preview, setPreview] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [versionIndex, setVersionIndex] = useState("");

  useEffect(() => {
    const latest = caseData.reply_revisions?.at(-1);
    setText(latest?.text ?? "");
    setEvidence(latest?.evidence_ids ?? []);
    setImages(latest?.image_ids ?? []);
    setRelations(latest?.relations ?? {});
    setStatus(latest?.reply_status ?? "draft");
    setPreview("");
    setError("");
    setVersionIndex("");
  }, [caseData.id]);

  const prefix = `/api/v1/fp-cases/${encodeURIComponent(caseData.id)}/reply`;
  const payload = () => ({ expected_revision: caseData.revision, text, evidence_ids: evidence,
    image_ids: images, relations: Object.fromEntries(evidence.map((id) => [id, relations[id] ?? "pending"])), status });

  function toggle(values: string[], set: (values: string[]) => void, id: string) {
    set(values.includes(id) ? values.filter((value) => value !== id) : [...values, id]);
    setPreview("");
  }

  async function run(action: "draft" | "preview" | "save" | "download" | "appendix" | "version-preview" | "version-download") {
    setBusy(true); setError(""); setNotice("");
    const checkWorkspace = guardInvestigationWorkspace();
    try {
      if (action === "draft") {
        const result = await request<{ text: string; warnings: string[] }>(`${prefix}/draft`, {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload()),
        });
        checkWorkspace();
        setText(result.text); setPreview(""); setNotice(result.warnings.join(" "));
      } else if (action === "save") {
        const result = await request<{ case: FalsePositiveCase }>(`${prefix}/versions`, {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload()),
        });
        checkWorkspace();
        onCaseUpdated(result.case); setNotice("回覆版本已保存。");
      } else {
        const versionAction = action === "version-preview" || action === "version-download";
        if (versionAction && versionIndex === "") throw new Error("請先選擇已保存的版本。");
        const target = action === "appendix" ? "appendix.zip" : versionAction ? `versions/${versionIndex}/snapshot` : "preview";
        const response = await fetch(localApiUrl(`${prefix}/${target}`),
          action === "appendix" || versionAction ? undefined : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload()) });
        if (!response.ok) {
          const body = await response.json().catch(() => null);
          throw new Error(body?.detail || body?.message || "無法產生回覆，請確認證據和影像仍可取得。 ");
        }
        const blob = await response.blob();
        checkWorkspace();
        if (action === "preview" || action === "version-preview") setPreview(await blob.text());
        else saveDownload(blob, action === "appendix" ? "case-evidence.zip" : "case-reply.html");
      }
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "回覆操作失敗。");
    } finally { setBusy(false); }
  }

  return <details className="fp-card" data-testid="fp-reply-editor">
    <summary>圖文回覆與版本</summary>
    <p>選擇要附上的證據與影像，核對草稿後保存回覆版本。</p>
    {error && <p role="alert">{error}</p>}{notice && <p role="status">{notice}</p>}
    <fieldset disabled={busy}>
      <legend>附上哪些證據</legend>
      {caseData.evidence.map((row) => {
        const id = String(row.id || "");
        return <div key={id}><label><input type="checkbox" checked={evidence.includes(id)} onChange={() => toggle(evidence, setEvidence, id)} />{String(row.text || id)}</label>
          {evidence.includes(id) && <select aria-label={`${String(row.text || id)} 的證據關係`} value={relations[id] ?? "pending"}
            onChange={(event) => { setRelations({ ...relations, [id]: event.target.value as Relation }); setPreview(""); }}>
            <option value="support">支持</option><option value="opposition">反駁</option><option value="pending">待查</option>
          </select>}</div>;
      })}
    </fieldset>
    {evidence.map((id) => {
      const attribution = caseData.attributions?.find((row) => row.evidence_id === id);
      return attribution ? <ReplyAttributionReview key={id} caseData={caseData} attribution={attribution} onCaseUpdated={onCaseUpdated} /> : null;
    })}
    <fieldset disabled={busy}><legend>附圖</legend>{caseData.sources.map((source) => <label key={source.id}>
      <input type="checkbox" checked={images.includes(source.id)} onChange={() => toggle(images, setImages, source.id)} />{source.name}
    </label>)}</fieldset>
    <button type="button" disabled={busy} onClick={() => void run("draft")}>依選取證據產生事實草稿</button>
    <label>回覆內容<textarea value={text} onChange={(event) => { setText(event.target.value); setPreview(""); }} rows={12} /></label>
    <label><input type="checkbox" checked={status === "replied"} onChange={(event) => setStatus(event.target.checked ? "replied" : "draft")} />此版本已回覆使用者</label>
    <div><button type="button" disabled={busy} onClick={() => void run("preview")}>預覽回覆</button>
      <button type="button" disabled={busy} onClick={() => void run("save")}>保存回覆版本</button>
      <button type="button" disabled={busy} onClick={() => void run("download")}>下載含圖片回覆 HTML</button>
      <button type="button" disabled={busy} onClick={() => void run("appendix")}>下載工程證據附錄 ZIP</button></div>
    {preview && <iframe title="對外圖文預覽" sandbox="" srcDoc={preview} style={{ width: "100%", height: 550, border: "1px solid #d6deea" }} />}
    {(caseData.reply_revisions?.length ?? 0) > 0 && <label>載入過往版本
      <select value={versionIndex} onChange={(event) => {
        const index = event.target.value; setVersionIndex(index);
        const revision = caseData.reply_revisions?.[Number(index)];
        if (index !== "" && revision) {
          setText(revision.text); setEvidence(revision.evidence_ids); setImages(revision.image_ids);
          setRelations(revision.relations); setStatus(revision.reply_status ?? "draft"); setPreview("");
          setNotice("已載入過往版本；再次保存會建立新版本。");
        }
      }}>
        <option value="">選擇已保存的版本</option>
        {caseData.reply_revisions?.map((revision, index) => <option key={index} value={index}>
          版本 {index + 1} · {revision.created_at.slice(0, 19)} · {revision.reply_status === "replied" ? "已回覆" : "草稿"}
        </option>)}
      </select>
    </label>}
    {versionIndex !== "" && <div>
      {!caseData.reply_revisions?.[Number(versionIndex)]?.reply_snapshot && <p>舊版未保存快照，會依當時案件紀錄重建；原保存時間：{caseData.reply_revisions?.[Number(versionIndex)]?.created_at || "未記錄"}。</p>}
      <button type="button" disabled={busy} onClick={() => void run("version-preview")}>{caseData.reply_revisions?.[Number(versionIndex)]?.reply_snapshot ? "預覽保存時的回覆" : "預覽舊版重建回覆"}</button>
      <button type="button" disabled={busy} onClick={() => void run("version-download")}>{caseData.reply_revisions?.[Number(versionIndex)]?.reply_snapshot ? "下載保存時的回覆" : "下載舊版重建回覆"}</button>
    </div>}
  </details>;
}

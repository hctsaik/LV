import { useEffect, useState } from "react";
import { guardInvestigationWorkspace, localApiUrl, request, type FalsePositiveCase } from "./api";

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

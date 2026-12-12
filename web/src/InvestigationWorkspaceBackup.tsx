import { useEffect, useRef, useState } from "react";
import {
  investigationBackupApi,
  type InvestigationBackup,
  type InvestigationBackupInspection,
  type InvestigationRestore,
  type InvestigationWorkspace,
} from "./investigationBackupApi";

const backupFilename = "lv-investigation-workspace.zip";

const progressLabels = {
  backup: "正在建立一致性快照並驗證檔案…",
  inspect: "正在檢查清單、大小與每個檔案的校驗碼…",
  restore: "正在驗證並還原至新的工作區…",
};

function problemText(error: unknown) {
  return error instanceof Error ? error.message : "本機服務沒有回傳詳細資訊。";
}

export function InvestigationWorkspaceBanner({ status, onReturn }: {
  status: "checking" | "ready" | "invalid";
  onReturn: () => void;
}) {
  return <section className="fp-restored-workspace-banner" data-testid="fp-restored-workspace" aria-label="目前的案件工作區">
    <p role={status === "invalid" ? "alert" : "status"}>{status === "ready" ? "目前使用獨立還原工作區"
      : status === "checking" ? "正在確認還原工作區…" : "無法開啟此還原工作區。請由模型庫開啟已還原工作區。"}</p>
    <button type="button" className="fp-secondary-button" onClick={onReturn}>返回原工作區</button>
  </section>;
}

export default function InvestigationWorkspaceBackup({ onOpen }: { onOpen: (result: InvestigationRestore) => void }) {
  const [open, setOpen] = useState(false);
  const [workspace, setWorkspace] = useState<InvestigationWorkspace | null>(null);
  const [metadataError, setMetadataError] = useState("");
  const [retryMetadata, setRetryMetadata] = useState(0);
  const [includeModels, setIncludeModels] = useState(false);
  const [backup, setBackup] = useState<InvestigationBackup | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [checked, setChecked] = useState<{ file: File; manifest: InvestigationBackupInspection } | null>(null);
  const [restored, setRestored] = useState<InvestigationRestore | null>(null);
  const [action, setAction] = useState<keyof typeof progressLabels | null>(null);
  const [error, setError] = useState("");
  const openRestored = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open || workspace) return;
    const controller = new AbortController();
    setMetadataError("");
    void investigationBackupApi.workspace(controller.signal).then((descriptor) => {
      if (!controller.signal.aborted) setWorkspace(descriptor);
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setMetadataError(problemText(reason));
    });
    return () => controller.abort();
  }, [open, retryMetadata, workspace]);

  useEffect(() => {
    if (open && restored) openRestored.current?.focus();
  }, [open, restored]);

  function chooseFile(next: File | null) {
    setError("");
    setFile(null);
    setChecked(null);
    setRestored(null);
    if (!next || !workspace) return false;
    if (!/\.zip$/i.test(next.name)) {
      setError("請選擇工作區備份 ZIP 檔案。");
      return false;
    }
    if (next.size > workspace.max_upload_bytes) {
      setError("ZIP 檔案超過還原上傳上限。請選擇較小的工作區備份。");
      return false;
    }
    setFile(next);
    return true;
  }

  async function prepareBackup() {
    setAction("backup");
    setError("");
    setBackup(null);
    try {
      setBackup(await investigationBackupApi.backup(includeModels));
    } catch (reason) {
      setError(problemText(reason));
    } finally {
      setAction(null);
    }
  }

  async function inspectBackup() {
    if (!file) return;
    setAction("inspect");
    setError("");
    setChecked(null);
    try {
      setChecked({ file, manifest: await investigationBackupApi.inspect(file) });
    } catch (reason) {
      setError(problemText(reason));
    } finally {
      setAction(null);
    }
  }

  async function restoreBackup() {
    if (!checked || checked.file !== file || restored) return;
    setAction("restore");
    setError("");
    try {
      setRestored(await investigationBackupApi.restore(checked.file, checked.manifest.sha256));
    } catch (reason) {
      setError(problemText(reason));
    } finally {
      setAction(null);
    }
  }

  const busy = action !== null;
  const manifest = checked?.file === file ? checked?.manifest : null;
  const maxUpload = workspace ? new Intl.NumberFormat("zh-TW", { maximumFractionDigits: 1 }).format(workspace.max_upload_bytes / 1024 ** 3) : null;

  return <details className="fp-workspace-backup" data-testid="fp-workspace-backup" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>工作區備份與還原</summary>
    <div className="fp-workspace-backup-content">
      <p>備份包含案件與歷史、原圖、資料庫、模型設定及已完成的工作證據。還原會建立獨立工作區，並保留目前工作區。</p>
      {metadataError && <div className="alert alert-error" role="alert">無法讀取工作區備份設定。{metadataError} <button
        type="button" className="fp-secondary-button" onClick={() => setRetryMetadata((value) => value + 1)}>重試</button></div>}
      {open && !workspace && !metadataError && <p role="status">正在讀取工作區備份設定…</p>}
      <section aria-label="建立工作區備份">
        <label className="fp-workspace-backup-checkbox">
          <input type="checkbox" checked={includeModels} disabled={busy} onChange={(event) => setIncludeModels(event.target.checked)} />
          包含模型權重（檔案較大，可於還原後補回相同模型）
        </label>
        <button type="button" className="fp-secondary-button" disabled={!workspace || busy} onClick={() => void prepareBackup()}>
          建立工作區備份
        </button>
        {backup && <div className="fp-workspace-backup-ready" role="status" data-testid="fp-workspace-backup-ready">
          <p>{backup.includes_models ? "此備份包含模型權重。" : "此備份保留模型版本與來源身分，可於還原後補回模型權重。"}</p>
          <a className="fp-secondary-button" download={backupFilename} href={investigationBackupApi.download(backup.backup_id)}>下載完整工作區備份</a>
        </div>}
      </section>
      <section className="fp-workspace-restore" aria-label="還原工作區備份">
        {maxUpload && <p>還原 ZIP 上傳上限為 {maxUpload} GiB。</p>}
        <label className="fp-workspace-restore-upload">上傳工作區備份 ZIP
          <input type="file" accept=".zip,application/zip" disabled={!workspace || busy} onChange={(event) => {
            if (!chooseFile(event.currentTarget.files?.[0] ?? null)) event.currentTarget.value = "";
          }} />
        </label>
        <button type="button" className="fp-secondary-button" disabled={!workspace || !file || busy || Boolean(restored)}
          onClick={() => void inspectBackup()}>檢查備份內容</button>
        {manifest && <div className="fp-workspace-backup-ready" data-testid="fp-workspace-restore-inspection">
          <p>備份時間 <time dateTime={manifest.created_at}>{manifest.created_at}</time> · {manifest.file_count} 個檔案</p>
          <p>{manifest.includes_models ? "備份已包含模型權重。" : "還原後可補回相同的模型權重。"}</p>
          {!restored && <button type="button" className="run-button" disabled={busy} onClick={() => void restoreBackup()}>還原成新工作區</button>}
        </div>}
        {restored && <div className="fp-workspace-restore-success" role="status" data-testid="fp-workspace-restore-success">
          <p>備份已還原至獨立工作區，目前工作區仍保留。</p>
          <button type="button" ref={openRestored} className="fp-secondary-button" disabled={busy}
            onClick={() => onOpen(restored)}>開啟還原工作區</button>
        </div>}
      </section>
      {action && <p role="status" data-testid="fp-workspace-backup-progress">{progressLabels[action]}</p>}
      {error && <div className="alert alert-error" role="alert" data-testid="fp-workspace-backup-error">備份／還原未完成。{error}</div>}
    </div>
  </details>;
}

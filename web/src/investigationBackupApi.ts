import { localApiUrl, request } from "./api";

const workspacePath = "/api/v1/investigation/workspace";

export type InvestigationWorkspace = { workspace_id: string | null; max_upload_bytes: number };
export type InvestigationBackup = { backup_id: string; includes_models: boolean };
export type InvestigationBackupInspection = {
  sha256: string;
  created_at: string;
  file_count: number;
  includes_models: boolean;
};
export type InvestigationRestore = {
  workspace_id: string;
  first_case_id: string | null;
  files: number;
  includes_models: boolean;
};

const zipUpload = (file: File): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/zip" },
  body: file,
});

export const investigationBackupApi = {
  workspace: (signal: AbortSignal) => request<InvestigationWorkspace>(workspacePath, { signal }),
  backup: (includeModels: boolean) => request<InvestigationBackup>(
    `${workspacePath}/backup?include_models=${includeModels}`, { method: "POST" },
  ),
  download: (backupId: string) => localApiUrl(`${workspacePath}/backup/${encodeURIComponent(backupId)}`),
  inspect: (file: File) => request<InvestigationBackupInspection>(`${workspacePath}/inspect`, zipUpload(file)),
  restore: (file: File, sha256: string) => request<InvestigationRestore>(
    `${workspacePath}/restore?sha256=${encodeURIComponent(sha256)}`, zipUpload(file),
  ),
};

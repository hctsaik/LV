import { useState, type Ref } from "react";
import { api, guardInvestigationWorkspace, type FalsePositiveSourceInput } from "./api";

export async function fileToBase64(file: File): Promise<string> {
  const checkWorkspace = guardInvestigationWorkspace();
  const bytes = new Uint8Array(await file.arrayBuffer());
  checkWorkspace();
  let binary = "";
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + chunkSize));
  }
  return window.btoa(binary);
}

export type CaseImagePath = { path: string; folder: string };
export const emptyImagePath: CaseImagePath = { path: "", folder: "" };
const caseImageTypes = "image/png,image/jpeg,image/bmp,image/tiff,image/webp,.tif,.tiff,.bmp";

export async function caseImageInput(
  file: File | undefined,
  local: CaseImagePath,
  source_kind: FalsePositiveSourceInput["source_kind"],
): Promise<FalsePositiveSourceInput> {
  if (file) return { source_kind, source_name: file.name, source_base64: await fileToBase64(file) };
  const local_image_path = local.path.trim();
  if (!local_image_path) throw new Error("請上傳圖片，或填寫本機圖片路徑。");
  if (!window.cimHost?.chooseFile) return { source_kind, local_image_path };
  const source_folder_grant_id = api.folderGrantIds([local.folder])[0];
  if (!source_folder_grant_id) throw new Error("請先選擇圖片所在的資料夾。");
  return { source_kind, local_image_path, source_folder: local.folder, source_folder_grant_id };
}

export function CaseImageFields({ fileLabel, inputLabel, fileRef, local, setLocal, disabled, onError }: {
  fileLabel: string; inputLabel?: string; fileRef: Ref<HTMLInputElement>; local: CaseImagePath;
  setLocal: (next: CaseImagePath) => void; disabled: boolean; onError: (message: string) => void;
}) {
  const [choosing, setChoosing] = useState(false);
  const managed = Boolean(window.cimHost?.chooseFile);
  async function choose() {
    setChoosing(true);
    onError("");
    try {
      const folders = await api.chooseNativeFolders();
      if (!folders.length) return;
      if (folders.length !== 1) throw new Error("請一次選擇一個圖片資料夾。");
      setLocal({ ...local, folder: folders[0] });
    } catch (error) {
      onError(error instanceof Error ? error.message : "無法選擇圖片資料夾。");
    } finally {
      setChoosing(false);
    }
  }

  return <>
    <label>{fileLabel}
      <input ref={fileRef} aria-label={inputLabel}
        type="file" accept={caseImageTypes} disabled={disabled} />
    </label>
    {managed ? <details className="fp-local-image-input">
      <summary>使用本機圖片路徑</summary>
      <button type="button" className="fp-secondary-button" disabled={choosing || disabled} onClick={() => void choose()}>
        選擇圖片資料夾
      </button>
      {local.folder && <p role="status">圖片資料夾 {api.folderName(local.folder)}</p>}
      <label>圖片檔名
        <input type="text" value={local.path} maxLength={512} disabled={disabled || choosing}
          onChange={(event) => setLocal({ ...local, path: event.target.value })} />
      </label>
    </details> : <label>或填寫本機圖片路徑
      <input type="text" value={local.path} maxLength={4096} disabled={disabled}
        onChange={(event) => setLocal({ path: event.target.value, folder: "" })} />
    </label>}
  </>;
}

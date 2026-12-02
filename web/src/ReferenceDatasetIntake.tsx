import { useEffect, useRef, useState, type FormEvent } from "react";
import { request, type FalsePositiveCase } from "./api";
import { DatasetContents } from "./ReferenceDatasetLibrary";
import { referenceDatasetApi, type AnnotationRole, type ReferenceDatasetPreview, type ReferenceDatasetSummary } from "./referenceDatasetApi";
import { useUiLanguage } from "./UiLanguage";

type Props = {
  caseId?: string;
  caseRevision?: number;
  datasets?: ReferenceDatasetSummary[];
  onImported: (cases: FalsePositiveCase[]) => void;
  onDatasetSaved?: (dataset: ReferenceDatasetSummary) => void;
};
type IntakeResult = { cases: FalsePositiveCase[]; added_sources: number; added_regions: number; dataset?: ReferenceDatasetSummary };
type UploadPreview = { data: ReferenceDatasetPreview; role: AnnotationRole; classMapping: string };

export function ReferenceDatasetIntake({ caseId, caseRevision, datasets, onImported, onDatasetSaved }: Props) {
  const { t } = useUiLanguage();
  const [available, setAvailable] = useState<ReferenceDatasetSummary[]>([]);
  const [selected, setSelected] = useState("");
  const [title, setTitle] = useState("");
  const [sourceKind, setSourceKind] = useState<"original" | "screenshot">("original");
  const [split, setSplit] = useState(false);
  const [files, setFiles] = useState<File[]>([]);
  const [role, setRole] = useState<AnnotationRole>("prediction");
  const [classMapping, setClassMapping] = useState("");
  const [preview, setPreview] = useState<UploadPreview>();
  const [loading, setLoading] = useState(!datasets);
  const [working, setWorking] = useState<"preview" | "submit" | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const lastOperation = useRef<{ settings: string; id: string } | undefined>(undefined);
  const options = datasets ?? available;
  const dataset = options.find((item) => item.id === selected);
  const uploading = selected === "";
  const busy = working !== null;
  const hasRecords = files.some(({ name }) => /\.txt$/i.test(name));
  const duplicateNames = new Set(files.map((file) => file.name)).size !== files.length;
  const currentPreview = preview && preview.role === role && preview.classMapping === classMapping;
  const canSubmit = Boolean(uploading ? currentPreview && preview.data.images.length : dataset?.image_count);

  useEffect(() => {
    if (datasets) {
      setLoading(false);
      return;
    }
    let current = true;
    void referenceDatasetApi.list().then(({ items }) => { if (current) setAvailable(items); })
      .catch((reason: Error) => { if (current) setError(reason.message); })
      .finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, [datasets]);

  async function previewUpload(currentFiles: File[]) {
    setError("");
    setNotice("");
    setPreview(undefined);
    if (preview) void referenceDatasetApi.discard(preview.data.preview_id).catch(() => {});
    if (!currentFiles.length || new Set(currentFiles.map((file) => file.name)).size !== currentFiles.length) return;
    setWorking("preview");
    try {
      const mappingLines = currentFiles.some(({ name }) => /\.txt$/i.test(name)) ? classMapping.split("\n") : [];
      const entries = mappingLines.map((line) => line.trim()).filter(Boolean).map((line) => {
        const separator = line.indexOf("=");
        const source = line.slice(0, separator).trim();
        const label = line.slice(separator + 1).trim();
        if (separator <= 0 || !source || !label) {
          throw new Error(t("Enter one original class = name mapping per line.", "每行請輸入一組原始類別 = 類別名稱。"));
        }
        return [source, label];
      });
      const data = await referenceDatasetApi.preview(currentFiles, {
        case_intake: true, annotation_format: "yolo", annotation_role: role,
        coordinates: "normalized", box_format: "cxcywh", class_map: Object.fromEntries(entries),
        field_map: {}, pairings: {}, annotation_roles: {},
      });
      setPreview({ data, role, classMapping });
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not preview the images", "無法預覽報案圖片"));
    } finally {
      setWorking(null);
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const identity = uploading ? preview?.data.preview_id : dataset?.id;
    if (!identity || !canSubmit || busy || (caseId && !caseRevision)) return;
    const input = {
      source_kind: sourceKind,
      mode: caseId ? "append" : split ? "split" : "grouped",
      ...(caseId ? { case_id: caseId, expected_revision: caseRevision } : { title: title.trim() }),
    };
    const settings = JSON.stringify([identity, input]);
    const operation = lastOperation.current?.settings === settings
      ? lastOperation.current
      : { settings, id: window.crypto.randomUUID() };
    lastOperation.current = operation;
    setWorking("submit");
    setError("");
    setNotice("");
    try {
      const sourcePath = `${uploading ? "previews/" : ""}${encodeURIComponent(identity)}`;
      const result = await request<IntakeResult>(`/api/v1/fp-reference-datasets/${sourcePath}/intake`, {
        method: "POST", body: JSON.stringify({ ...input, operation_id: operation.id }),
      });
      if (result.dataset) {
        const saved = result.dataset;
        setAvailable((items) => items.some((item) => item.id === saved.id) ? items : [saved, ...items]);
        setPreview(undefined);
        setFiles([]);
        if (fileInput.current) fileInput.current.value = "";
        onDatasetSaved?.(saved);
      }
      setNotice(t(`Imported ${result.added_sources} image sources and ${result.added_regions} regions.`,
        `已匯入 ${result.added_sources} 個影像來源和 ${result.added_regions} 個區域。`));
      onImported(result.cases);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not import dataset", "無法匯入資料集"));
    } finally {
      setWorking(null);
    }
  }

  return <form data-testid="reference-dataset-intake" onSubmit={(event) => void submit(event)}>
    <p className="fp-muted">{t("Imported predictions and human annotations keep their original roles. Review is still pending.", "預測與人工標註會保留來源角色，匯入的區域仍待人工覆核。")}</p>
    {loading && <p role="status">{t("Loading datasets…", "載入資料集…")}</p>}
    {error && <p role="alert" className="alert alert-error">{error}</p>}
    {notice && <p role="status" className="alert alert-info">{notice}</p>}
    <div className="diagnostic-explanation-controls">
      <label>{t("Case intake source", "收案資料來源")}
        <select data-testid="intake-reference-dataset" value={selected} disabled={busy} onChange={(event) => {
          setSelected(event.target.value);
          setError("");
          setNotice("");
        }}>
          <option value="">{t("Upload images", "上傳圖片")}</option>
          {options.map((item) => <option key={item.id} value={item.id}>{item.name} · {item.image_count} {t("images", "張圖片")}</option>)}
        </select>
      </label>
      <label>{t("Image source type", "本批影像來源")}
        <select value={sourceKind} disabled={busy} onChange={(event) => setSourceKind(event.target.value as typeof sourceKind)}>
          <option value="original">{t("Original image", "原圖")}</option>
          <option value="screenshot">{t("Screenshot", "截圖")}</option>
        </select>
      </label>
      {!caseId && <label>{t("Case title", "本批案件名稱")}<input value={title} maxLength={240} disabled={busy}
        onChange={(event) => setTitle(event.target.value)} /></label>}
      <label style={{ display: uploading ? undefined : "none" }}>{t("Report images (select several)", "報案圖片（可多選）")}
        <input ref={fileInput} type="file" multiple accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff,.webp,.txt" disabled={busy}
          data-testid="intake-direct-files" onChange={(event) => {
            const currentFiles = Array.from(event.target.files ?? []);
            setFiles(currentFiles);
            void previewUpload(currentFiles);
          }} />
      </label>
    </div>
    {uploading && <>
      <p className="fp-muted">{t("Select images and any matching YOLO TXT records. Review the preview before confirming.", "選擇圖片，可一併選擇同名的 YOLO TXT 紀錄。確認預覽後再匯入。")}</p>
      {duplicateNames && <p role="alert" className="alert alert-error">{t(
        "This batch has duplicate filenames. Rename the files or upload a ZIP with the original directory layout in the dataset library.",
        "本批有重複檔名，請改名，或到資料庫上傳保留目錄結構的 ZIP。")}</p>}
      {hasRecords && <details>
        <summary>{t("YOLO TXT record settings", "YOLO TXT 紀錄設定")}</summary>
        <div className="diagnostic-explanation-controls">
          <label>{t("Upload record role", "上傳紀錄角色")}
            <select value={role} disabled={busy} onChange={(event) => setRole(event.target.value as AnnotationRole)}>
              <option value="prediction">{t("Model prediction", "模型預測")}</option>
              <option value="ground_truth">{t("Human annotation", "人工標註")}</option>
            </select>
          </label>
          <label>{t("Class mapping (one original class = name per line)", "類別對應（每行一組原始類別 = 類別名稱）")}
            <textarea value={classMapping} rows={3} placeholder={t("0 = scratch", "0 = 刮痕")}
              disabled={busy} onChange={(event) => setClassMapping(event.target.value)} />
          </label>
        </div>
      </details>}
      {working === "preview" && <p role="status">{t("Preparing preview…", "正在預覽…")}</p>}
      {!currentPreview && files.length > 0 && !duplicateNames && working !== "preview" && <p>
        {preview && <span>{t("Record settings changed. Refresh the preview before importing.", "紀錄設定已變更，請重新預覽後再匯入。")}{" "}</span>}
        <button type="button" className="secondary-action" data-testid="intake-refresh-preview" disabled={busy}
          onClick={() => void previewUpload(files)}>{t("Refresh preview", "重新預覽")}</button>
      </p>}
      {preview && <section data-testid="intake-direct-preview" aria-label={t("Uploaded case preview", "報案圖片預覽")}>
        <DatasetContents key={preview.data.preview_id} contents={preview.data}
          imageUrl={(imageId) => referenceDatasetApi.previewImage(preview.data.preview_id, imageId)} />
      </section>}
    </>}
    {!caseId && <p><label><input type="checkbox" checked={split} disabled={busy} onChange={(event) => setSplit(event.target.checked)} />
      {t("Create a separate case for each image", "每張圖片建立獨立案件")}</label></p>}
    <button type="submit" className="secondary-action" data-testid="confirm-reference-dataset-intake" disabled={busy || !canSubmit || Boolean(caseId && !caseRevision)}>
      {working === "submit" ? t("Importing dataset…", "匯入案件中…") : t("Confirm case import", "確認匯入案件")}
    </button>
  </form>;
}

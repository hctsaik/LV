import { useEffect, useState } from "react";
import { useUiLanguage } from "./UiLanguage";
import {
  referenceDatasetApi,
  type AnnotationRole,
  type ReferenceDataset,
  type ReferenceDatasetPreview,
  type ReferenceDatasetSummary,
  type ReferenceImportOptions,
} from "./referenceDatasetApi";

type ClassMapping = { source: string; label: string };
type Pairing = { image: string; annotation: string; role: AnnotationRole | "" };
const emptyPair: Pairing = { image: "", annotation: "", role: "" };
const defaultFields = { image: "", class: "class", x: "x", y: "y", w: "w", h: "h", score: "score" };
const pageSize = 50;

export function DatasetContents({ contents, imageUrl }: {
  contents: ReferenceDataset | ReferenceDatasetPreview;
  imageUrl: (imageId: string) => string;
}) {
  const { t } = useUiLanguage();
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState(contents.images[0]?.id);
  const selectedImage = contents.images.find((image) => image.id === selected);
  const annotationStatus = {
    missing: t("Record missing", "缺紀錄"),
    empty: t("Supplied, zero boxes", "已提供，零框"),
    provided: t("Paired", "配對成功"),
    error: t("Invalid record", "紀錄有誤"),
  };
  const pages = Math.ceil(contents.images.length / pageSize);
  return <>
    {contents.images.length > 0 && <>
      <div className="fp-ext-table-wrap"><table className="fp-ext-table">
        <thead><tr>
          <th>{t("Image", "圖片")}</th><th>{t("Record", "紀錄")}</th><th>{t("Role", "角色")}</th>
          <th>{t("Status", "狀態")}</th><th>{t("Boxes", "框數")}</th><th>{t("Duplicate", "重複")}</th>
        </tr></thead>
        <tbody>{contents.images.slice(page * pageSize, (page + 1) * pageSize).map((image) => <tr key={image.id}>
          <td><button className="secondary-action" type="button" aria-pressed={image.id === selected}
            onClick={() => setSelected(image.id)}>{image.name}</button></td>
          <td>{image.annotation_name ?? "—"}</td>
          <td>{image.annotation.role === "prediction" ? t("Model prediction", "模型預測") : t("Human annotation", "人工標註")}</td>
          <td>{annotationStatus[image.annotation.status]}</td>
          <td>{image.annotation.boxes.length}</td><td>{image.duplicate_of ? t("Yes", "是") : "—"}</td>
        </tr>)}</tbody>
      </table></div>
      {pages > 1 && <p>
        <button type="button" className="secondary-action" disabled={page <= 0} onClick={() => setPage(page - 1)}>{t("Previous", "上一頁")}</button>
        {` ${page + 1} / ${pages} `}
        <button type="button" className="secondary-action" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>{t("Next", "下一頁")}</button>
      </p>}
      {selectedImage && <figure>
        <img src={imageUrl(selectedImage.id)} alt={selectedImage.name}
          style={{ maxWidth: "100%", maxHeight: 270, objectFit: "contain" }} />
        <figcaption>{selectedImage.name} · {selectedImage.size.join(" × ")}</figcaption>
      </figure>}
    </>}
    {contents.errors.length > 0 && <details open={contents.images.length === 0}>
      <summary>{t(`${contents.errors.length} import errors`, `${contents.errors.length} 筆匯入問題`)}</summary>
      <ul>{contents.errors.map((entry, index) => <li key={`${entry.name}-${index}`}>{entry.name} · {entry.error}</li>)}</ul>
    </details>}
    {contents.unpaired.length > 0 && <details><summary>{t(`${contents.unpaired.length} unpaired records`, `${contents.unpaired.length} 筆未配對紀錄`)}</summary>
      <ul>{contents.unpaired.map((name) => <li key={name}>{name}</li>)}</ul>
    </details>}
  </>;
}

export function ReferenceDatasetLibrary({ datasets: savedDatasets, onDatasetSaved }: {
  datasets?: ReferenceDatasetSummary[];
  onDatasetSaved?: (dataset: ReferenceDatasetSummary) => void;
}) {
  const { t } = useUiLanguage();
  const [datasets, setDatasets] = useState<ReferenceDatasetSummary[]>([]);
  const [dataset, setDataset] = useState<ReferenceDataset>();
  const [files, setFiles] = useState<File[]>([]);
  const [name, setName] = useState("");
  const [role, setRole] = useState<AnnotationRole>("prediction");
  const [format, setFormat] = useState<ReferenceImportOptions["annotation_format"]>("yolo");
  const [coordinates, setCoordinates] = useState<ReferenceImportOptions["coordinates"]>("normalized");
  const [boxFormat, setBoxFormat] = useState<ReferenceImportOptions["box_format"]>("cxcywh");
  const [classRows, setClassRows] = useState<ClassMapping[]>([{ source: "0", label: "" }]);
  const [fields, setFields] = useState(defaultFields);
  const [pairs, setPairs] = useState<Pairing[]>([emptyPair]);
  const [draft, setDraft] = useState<{ data: ReferenceDatasetPreview; files: File[]; settings: string }>();
  const [activity, setActivity] = useState<"list" | "open" | "preview" | "save" | "discard">("list");
  const [busy, setBusy] = useState(!savedDatasets);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const available = savedDatasets ?? datasets;
  const classMap = Object.fromEntries(classRows.filter((row) => row.source.trim() && row.label.trim()).map((row) => [row.source.trim(), row.label.trim()]));
  const options: ReferenceImportOptions = {
    annotation_role: role,
    annotation_format: format,
    coordinates,
    box_format: boxFormat,
    class_map: classMap,
    field_map: format === "yolo" ? {} : Object.fromEntries(Object.entries(fields).map(([key, value]) => [key, value.trim()]).filter(([, value]) => value)),
    pairings: Object.fromEntries(pairs.filter((pair) => pair.image.trim() && pair.annotation.trim()).map((pair) => [pair.image.trim(), pair.annotation.trim()])),
    annotation_roles: Object.fromEntries(pairs.flatMap((pair) => pair.annotation.trim() && pair.role ? [[pair.annotation.trim(), pair.role]] : [])),
  };
  const settings = JSON.stringify(options);
  const hasCurrentPreview = Boolean(draft && draft.files === files && draft.settings === settings);
  const roles = [
    { value: "prediction", label: t("Model prediction", "模型預測") },
    { value: "ground_truth", label: t("Human annotation", "人工標註") },
  ];
  const fieldLabels = {
    image: t("Image path column (optional)", "圖片欄位（單圖檔可留空）"),
    class: t("Class column", "類別欄位"), x: t("X / left", "X／左欄位"), y: t("Y / top", "Y／上欄位"),
    w: t("Width / right", "寬／右欄位"), h: t("Height / bottom", "高／下欄位"), score: t("Score column", "分數欄位"),
  };

  useEffect(() => {
    if (savedDatasets) return;
    let current = true;
    void referenceDatasetApi.list().then(({ items }) => { if (current) setDatasets(items); })
      .catch((reason: Error) => { if (current) setError(reason.message); })
      .finally(() => { if (current) setBusy(false); });
    return () => { current = false; };
  }, [savedDatasets]);

  async function run(action: typeof activity, operation: () => Promise<void>) {
    setActivity(action);
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await operation();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Dataset operation failed", "資料集操作失敗"));
    } finally {
      setBusy(false);
    }
  }

  function preview() {
    return run("preview", async () => {
      const next = await referenceDatasetApi.preview(files, options);
      if (draft) void referenceDatasetApi.discard(draft.data.preview_id).catch(() => {});
      setDraft({ data: next, files, settings });
    });
  }

  function save() {
    if (!draft || !hasCurrentPreview) return;
    return run("save", async () => {
      const saved = await referenceDatasetApi.save(draft.data.preview_id, name.trim());
      setDraft(undefined);
      setDataset(saved);
      setDatasets((current) => [saved, ...current.filter((item) => item.id !== saved.id)]);
      setNotice(t(`Saved ${saved.name}`, `已保存 ${saved.name}`));
      onDatasetSaved?.(saved);
    });
  }

  return <section data-testid="reference-dataset-library" aria-label={t("Investigation dataset library", "調查資料庫")}>
    <p className="fp-muted">{t("Upload images and records separately or in a ZIP. Review exact relative-path matches before saving. Up to 5,000 entries and 250 MB.", "上傳圖片、標註／預測或 ZIP。請核對完整相對路徑再保存。最多 5,000 檔，解壓後合計 250 MB。")}</p>
    {error && <p className="alert alert-error" role="alert">{error}</p>}
    {notice && <p className="alert alert-info" role="status">{notice}</p>}
    <div className="diagnostic-explanation-controls">
      <label>{t("Images and records", "圖片與紀錄")}
        <input type="file" multiple disabled={busy} accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff,.webp,.zip,.txt,.csv,.json"
          onChange={(event) => setFiles(Array.from(event.target.files ?? []))} />
      </label>
      <label>{t("Dataset name", "資料集名稱")}<input maxLength={240} value={name} disabled={busy} onChange={(event) => setName(event.target.value)} /></label>
      <label>{t("Record role", "紀錄角色")}
        <select value={role} disabled={busy} onChange={(event) => setRole(event.target.value as AnnotationRole)}>
          {roles.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
        </select>
      </label>
      <label>{t("Record format", "紀錄格式")}
        <select value={format} disabled={busy} onChange={(event) => setFormat(event.target.value as typeof format)}>
          <option value="yolo">YOLO TXT</option><option value="csv">CSV</option><option value="json">JSON</option>
        </select>
      </label>
      <label>{t("Coordinate units", "座標單位")}
        <select value={coordinates} disabled={busy} onChange={(event) => setCoordinates(event.target.value as typeof coordinates)}>
          <option value="normalized">{t("Normalized to 0–1", "0–1 比例")}</option><option value="pixels">{t("Pixels", "像素")}</option>
        </select>
      </label>
      <label>{t("Box format", "框格式")}
        <select value={boxFormat} disabled={busy} onChange={(event) => setBoxFormat(event.target.value as typeof boxFormat)}>
          <option value="cxcywh">{t("Center and size", "中心點＋寬高")}</option><option value="xyxy">{t("Top-left and bottom-right", "左上＋右下")}</option>
        </select>
      </label>
    </div>
    <details>
      <summary>{t("Class mapping", "類別對應")}</summary>
      {classRows.map((row, index) => <div key={index} className="diagnostic-explanation-controls">
        <label>{t("Original class", "原始類別")}<input value={row.source} disabled={busy}
          onChange={(event) => setClassRows(classRows.map((item, key) => key === index ? { ...item, source: event.target.value } : item))} /></label>
        <label>{t("LV class name", "LV 類別名稱")}<input value={row.label} disabled={busy}
          onChange={(event) => setClassRows(classRows.map((item, key) => key === index ? { ...item, label: event.target.value } : item))} /></label>
        <button type="button" className="secondary-action" disabled={busy || classRows.length < 2}
          onClick={() => setClassRows(classRows.filter((_, key) => key !== index))}>{t("Remove mapping", "移除對應")}</button>
      </div>)}
      <button type="button" className="secondary-action" disabled={busy}
        onClick={() => setClassRows([...classRows, { source: "", label: "" }])}>{t("Add class mapping", "新增類別對應")}</button>
    </details>
    {format !== "yolo" && <details open>
      <summary>{t("CSV / JSON fields", "CSV／JSON 欄位")}</summary>
      <p className="fp-muted">{t("A shared record file uses exact relative image paths in its image column.", "共用紀錄的圖片欄位須填上傳包內完整相對路徑。")}</p>
      <div className="diagnostic-explanation-controls">{(Object.keys(fields) as (keyof typeof fields)[]).map((key) => <label key={key}>{fieldLabels[key]}
        <input value={fields[key]} disabled={busy} onChange={(event) => setFields({ ...fields, [key]: event.target.value })} />
      </label>)}</div>
    </details>}
    <details>
      <summary>{t("Custom image and record pairs", "自訂圖片與紀錄配對（路徑不同時）")}</summary>
      {pairs.map((pair, index) => <div key={index} className="diagnostic-explanation-controls">
        <label>{t("Relative image path", "圖片相對名稱")}<input value={pair.image} disabled={busy}
          onChange={(event) => setPairs(pairs.map((item, key) => key === index ? { ...item, image: event.target.value } : item))} /></label>
        <label>{t("Relative record path", "紀錄相對名稱")}<input value={pair.annotation} disabled={busy}
          onChange={(event) => setPairs(pairs.map((item, key) => key === index ? { ...item, annotation: event.target.value } : item))} /></label>
        <label>{t("Pair role", "配對紀錄角色")}
          <select value={pair.role} disabled={busy} onChange={(event) => setPairs(pairs.map((item, key) => key === index ? { ...item, role: event.target.value as Pairing["role"] } : item))}>
            <option value="">{t("Use default role", "同上")}</option>
            {roles.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
          </select>
        </label>
        <button type="button" className="secondary-action" disabled={busy || pairs.length < 2}
          onClick={() => setPairs(pairs.filter((_, key) => key !== index))}>{t("Remove pair", "移除配對")}</button>
      </div>)}
      <button type="button" className="secondary-action" disabled={busy} onClick={() => setPairs([...pairs, emptyPair])}>{t("Add custom pair", "新增配對")}</button>
    </details>
    <p><button type="button" className="secondary-action" data-testid="preview-reference-dataset" disabled={busy || !files.length}
      onClick={() => void preview()}>{busy && activity === "preview" ? t("Preparing preview…", "正在預覽…") : t("Preview import", "預覽匯入")}</button></p>
    {draft && <div data-testid="reference-dataset-preview">
      <DatasetContents key={draft.data.preview_id} contents={draft.data} imageUrl={(imageId) => referenceDatasetApi.previewImage(draft.data.preview_id, imageId)} />
      <p className="fp-muted">{hasCurrentPreview
        ? t("Save valid images now or correct record errors and preview again. Library records still require human confirmation for evaluation.", "可以先保存有效圖片，或修正紀錄再預覽。用於評估時仍須人工覆核資料集紀錄。")
        : t("Files or import options changed. Preview again before saving.", "檔案或匯入設定已變更，請重新預覽再保存。")}</p>
      <button type="button" className="secondary-action" data-testid="save-reference-dataset" disabled={busy || !hasCurrentPreview || !draft.data.images.length || !name.trim()}
        onClick={() => void save()}>{busy && activity === "save" ? t("Saving…", "保存中…") : t("Save dataset", "保存資料集")}</button>
      {" "}<button type="button" className="secondary-action" disabled={busy} onClick={() => void run("discard", async () => {
        await referenceDatasetApi.discard(draft.data.preview_id);
        setDraft(undefined);
      })}>{t("Discard preview", "捨棄預覽")}</button>
    </div>}
    <h3>{t("Saved datasets", "已保存的資料集")}</h3>
    {available.length > 0 ? <label>{t("Browse dataset", "瀏覽資料集")}
      <select value={dataset?.id ?? ""} disabled={busy} data-testid="saved-reference-dataset" onChange={(event) => {
        const id = event.target.value;
        if (!id) return setDataset(undefined);
        void run("open", async () => setDataset(await referenceDatasetApi.get(id)));
      }}>
        <option value="">{t("Select a dataset", "選擇資料集")}</option>
        {available.map((item) => <option key={item.id} value={item.id}>
          {item.name} · {item.image_count} {t("images", "張圖片")} · {item.created_at.slice(0, 10)}
        </option>)}
      </select>
    </label> : <p className="fp-muted">{busy && activity === "list" ? t("Loading…", "載入中…") : t("No saved datasets yet.", "尚無已保存的資料集。")}</p>}
    {dataset && <DatasetContents key={dataset.id} contents={dataset} imageUrl={(imageId) => referenceDatasetApi.datasetImage(dataset.id, imageId)} />}
  </section>;
}

export default ReferenceDatasetLibrary;

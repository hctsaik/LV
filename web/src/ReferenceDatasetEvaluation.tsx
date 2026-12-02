import { useEffect, useId, useRef, useState } from "react";
import { request } from "./api";
import { referenceDatasetApi, type ReferenceDataset, type ReferenceDatasetSummary, type ReferenceImage } from "./referenceDatasetApi";
import { useUiLanguage } from "./UiLanguage";
import "./referenceDatasetEvaluation.css";

type Purpose = "case_regression" | "independent";
type Truth = "normal" | "defect" | null;
type Confirmation = {
  include: boolean;
  truth: Truth;
  verified: boolean;
  reviewer: string;
  annotations_complete: boolean;
  group_id: string;
};
type ReviewRows = Record<string, Confirmation>;

export type PreparedReferenceEvaluation = {
  dataset_id: string;
  dataset_fingerprint: string;
  purpose: Purpose;
  independent_declared: boolean;
  split_basis: string;
  confirmations: ReviewRows;
};

type Props = {
  datasetId?: string;
  datasets?: ReferenceDatasetSummary[];
  disabled?: boolean;
  onPrepared: (prepared: PreparedReferenceEvaluation | null) => void;
};

type ManifestResult = {
  dataset_fingerprint: string;
  manifest: { items: unknown[] };
};
const pageSize = 50;

function initialConfirmation(image: ReferenceImage): Confirmation {
  return {
    include: !image.duplicate_of, truth: null, verified: false, reviewer: "",
    annotations_complete: false, group_id: "",
  };
}

function TruthOptions() {
  const { t } = useUiLanguage();
  return <>
    <option value="">{t("Pending", "待確認")}</option>
    <option value="normal">{t("Normal", "正常")}</option>
    <option value="defect">{t("Defect", "瑕疵")}</option>
  </>;
}

export default function ReferenceDatasetEvaluation({ datasetId, datasets, disabled, onPrepared }: Props) {
  const { t } = useUiLanguage();
  const reviewModeName = useId();
  const [available, setAvailable] = useState<ReferenceDatasetSummary[]>(datasets ?? []);
  const [listLoading, setListLoading] = useState(!datasets);
  const [listRefresh, setListRefresh] = useState(0);
  const [listError, setListError] = useState("");
  const [selectedId, setSelectedId] = useState(datasetId ?? "");
  const [loaded, setLoaded] = useState<ReferenceDataset>();
  const [datasetError, setDatasetError] = useState("");
  const [datasetRefresh, setDatasetRefresh] = useState(0);
  const [drafts, setDrafts] = useState<Record<string, ReviewRows>>({});
  const [mode, setMode] = useState<"image" | "table">("image");
  const [selectedImageId, setSelectedImageId] = useState("");
  const [page, setPage] = useState(0);
  const [reviewers, setReviewers] = useState<Record<string, string>>({});
  const [pending, setPending] = useState<Confirmation>();
  const [previewFailed, setPreviewFailed] = useState(false);
  const [purpose, setPurpose] = useState<Purpose>("case_regression");
  const [independent, setIndependent] = useState(false);
  const [split, setSplit] = useState("");
  const [preparing, setPreparing] = useState(false);
  const [preparedCount, setPreparedCount] = useState<number>();
  const [savedImage, setSavedImage] = useState("");
  const [prepareError, setPrepareError] = useState("");
  const prepareVersion = useRef(0);

  const dataset = loaded?.id === selectedId ? loaded : undefined;
  const rows = dataset ? drafts[dataset.id] : undefined;
  const image = dataset?.images.find((item) => item.id === selectedImageId) ?? dataset?.images[0];
  const defaultReviewer = reviewers[selectedId] ?? "";
  const imageRow = image && rows?.[image.id];
  const activeRow = pending ?? (imageRow ? { ...imageRow, reviewer: imageRow.reviewer || defaultReviewer } : undefined);
  const readOnly = Boolean(disabled || preparing);
  const pages = dataset ? Math.ceil(dataset.images.length / pageSize) : 0;
  const hasExternalList = datasets !== undefined;

  useEffect(() => {
    if (!datasets) return;
    setAvailable(datasets);
    setSelectedId((previous) => previous || datasetId || datasets[0]?.id || "");
  }, [datasetId, datasets]);

  useEffect(() => {
    if (hasExternalList && !listRefresh) return;
    let current = true;
    setListError("");
    setListLoading(true);
    void referenceDatasetApi.list().then(({ items }) => {
      if (!current) return;
      setAvailable(items);
      setSelectedId((previous) => previous || datasetId || items[0]?.id || "");
    }).catch((reason: Error) => {
      if (current) setListError(reason.message);
    }).finally(() => {
      if (current) setListLoading(false);
    });
    return () => { current = false; };
  }, [datasetId, hasExternalList, listRefresh]);

  useEffect(() => {
    if (!selectedId) return;
    let current = true;
    setDatasetError("");
    void referenceDatasetApi.get(selectedId).then((next) => {
      if (!current) return;
      setLoaded(next);
      setDrafts((previous) => previous[next.id] ? previous : {
        ...previous, [next.id]: Object.fromEntries(next.images.map((item) => [item.id, initialConfirmation(item)])),
      });
    }).catch((reason: Error) => {
      if (current) setDatasetError(reason.message);
    });
    return () => { current = false; };
  }, [selectedId, datasetRefresh]);

  useEffect(() => () => { prepareVersion.current += 1; }, []);

  function invalidate() {
    prepareVersion.current += 1;
    setPreparedCount(undefined);
    setPrepareError("");
    setSavedImage("");
    onPrepared(null);
  }

  function selectImage(nextId: string) {
    setSelectedImageId(nextId);
    setPending(undefined);
    setPreviewFailed(false);
    setSavedImage("");
  }

  function updateDraft(imageId: string, row: Confirmation) {
    if (!dataset) return;
    invalidate();
    setDrafts((previous) => ({ ...previous, [dataset.id]: { ...previous[dataset.id], [imageId]: row } }));
  }

  function editImage(update: Partial<Confirmation>) {
    if (!activeRow) return;
    invalidate();
    setPending({ ...activeRow, ...update });
  }

  function saveImage(advance: boolean) {
    if (!dataset || !image || !activeRow) return;
    updateDraft(image.id, activeRow);
    setPending(undefined);
    if (advance) {
      const index = dataset.images.findIndex((item) => item.id === image.id);
      selectImage(dataset.images[(index + 1) % dataset.images.length].id);
    }
    setSavedImage(image.name);
  }

  async function prepare() {
    if (!dataset || !rows || pending || readOnly) return;
    invalidate();
    const version = prepareVersion.current;
    const input = {
      purpose,
      independent_declared: purpose === "independent" && independent,
      split_basis: purpose === "independent" ? split : "",
      confirmations: rows,
    };
    setPreparing(true);
    try {
      const result = await request<ManifestResult>(
        `/api/v1/fp-reference-datasets/${encodeURIComponent(dataset.id)}/evaluation-manifest`,
        { method: "POST", body: JSON.stringify(input) },
      );
      if (version !== prepareVersion.current) return;
      setPreparedCount(result.manifest.items.length);
      onPrepared({ ...input, dataset_id: dataset.id, dataset_fingerprint: result.dataset_fingerprint });
    } catch (reason) {
      if (version === prepareVersion.current) {
        setPrepareError(reason instanceof Error ? reason.message : t("Could not prepare the evaluation manifest.", "無法建立評估清單。"));
      }
    } finally {
      if (version === prepareVersion.current) setPreparing(false);
    }
  }

  return <section className="fp-reference-evaluation" data-testid="reference-dataset-evaluation"
    aria-label={t("Saved dataset ground-truth review", "已儲存資料集真值覆核")}>
    <div className="diagnostic-explanation-controls">
      <label>{t("Evaluation dataset", "評估資料集")}
        <select data-testid="reference-evaluation-dataset" value={selectedId} disabled={readOnly || listLoading || !available.length}
          onChange={(event) => {
            invalidate();
            setSelectedId(event.target.value);
            selectImage("");
            setPage(0);
          }}>
          <option value="">{t("Choose a saved dataset", "選擇已儲存資料集")}</option>
          {available.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select>
      </label>
      <label>{t("Evaluation purpose", "評估用途")}
        <select value={purpose} disabled={readOnly} onChange={(event) => {
          invalidate();
          setPurpose(event.target.value as Purpose);
        }}>
          <option value="case_regression">{t("Case regression", "報案回歸")}</option>
          <option value="independent">{t("Independent improvement review", "獨立改善驗收")}</option>
        </select>
      </label>
    </div>
    <button type="button" className="secondary-action" disabled={readOnly || listLoading}
      onClick={() => setListRefresh((current) => current + 1)}>{t("Refresh datasets", "重新整理資料集")}</button>
    {listLoading && <p role="status">{t("Loading datasets…", "載入資料集…")}</p>}
    {listError && <p className="alert alert-error" role="alert">{listError}</p>}
    {!listError && !listLoading && !available.length && <p className="fp-muted">
      {t("Save the evaluation images and human annotations in the Investigation dataset library first.", "請先在「調查資料庫」上傳並儲存評估圖片與人工標註。")}
    </p>}
    {datasetError && <div className="alert alert-error" role="alert">
      <p>{datasetError}</p>
      <button type="button" className="secondary-action" disabled={readOnly}
        onClick={() => setDatasetRefresh((current) => current + 1)}>{t("Retry", "重試")}</button>
    </div>}
    {selectedId && !dataset && !datasetError && <p role="status">{t("Loading saved images…", "載入已儲存的圖片…")}</p>}
    {dataset && rows && <>
      <p className="fp-muted">{t(
        "Confirm each whole image manually. Predictions do not replace human labels. Include only one copy of duplicate images.",
        "請逐張人工確認整圖真值。模型預測不能代替人工標註，局部正常也不能代表整張正常。重複圖片只納入一份。",
      )}</p>
      <fieldset className="fp-reference-evaluation-modes" disabled={readOnly}>
        <legend>{t("Ground-truth review mode", "真值確認方式")}</legend>
        <label><input type="radio" name={reviewModeName} checked={mode === "image"} onChange={() => setMode("image")} />
          {t("Review one image at a time", "逐張看圖確認")}</label>
        <label><input type="radio" name={reviewModeName} checked={mode === "table"} onChange={() => {
          setPending(undefined);
          setMode("table");
          setSavedImage("");
        }} />{t("Edit table", "表格編輯")}</label>
      </fieldset>
      {mode === "image" && image && activeRow && <>
        <div className="diagnostic-explanation-controls">
          <label>{t("Default reviewer for new images", "常用覆核者（新圖片預填）")}
            <input value={defaultReviewer} maxLength={240} disabled={readOnly} onChange={(event) => {
              invalidate();
              const value = event.target.value;
              setReviewers((previous) => ({ ...previous, [selectedId]: value }));
            }} />
          </label>
          <label>{t("Image to review", "確認哪張圖片")}
            <select data-testid="reference-evaluation-image" value={image.id} disabled={readOnly}
              onChange={(event) => selectImage(event.target.value)}>
              {dataset.images.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
            </select>
          </label>
        </div>
        {previewFailed ? <p className="alert alert-error" role="alert">
          {t("Could not read this image. Restore the source image before reviewing it.", "無法讀取此圖片，請先修復來源圖片再覆核。")}
        </p> : <figure>
          <img key={image.id} data-testid="reference-evaluation-preview" src={referenceDatasetApi.datasetImage(dataset.id, image.id)}
            alt={image.name} onError={() => setPreviewFailed(true)} />
          <figcaption>{image.name} · {image.size.join(" × ")}</figcaption>
        </figure>}
        <fieldset className="fp-reference-review-fields" disabled={readOnly}>
          <legend>{t("Whole-image review", "整張圖片覆核")}</legend>
          <label><input type="checkbox" checked={activeRow.include} onChange={(event) => editImage({ include: event.target.checked })} />
            {t("Include in evaluation", "納入評估")}</label>
          <label>{t("Whole-image truth", "整張圖片真值")}
            <select value={activeRow.truth ?? ""} onChange={(event) => editImage({ truth: (event.target.value || null) as Truth })}><TruthOptions /></select>
          </label>
          <label><input type="checkbox" checked={activeRow.verified} onChange={(event) => editImage({ verified: event.target.checked })} />
            {t("I reviewed the whole image", "已人工檢查整張圖片")}</label>
          <label>{t("Reviewer for this image", "本張覆核者")}
            <input value={activeRow.reviewer} maxLength={240} onChange={(event) => editImage({ reviewer: event.target.value })} />
          </label>
          <label><input type="checkbox" checked={activeRow.annotations_complete}
            onChange={(event) => editImage({ annotations_complete: event.target.checked })} />
            {t("Confirmed all boxes for this image", "已確認整張框標註完整")}</label>
          <label>{t("Batch or group for this image", "本張批次／群組")}
            <input value={activeRow.group_id} maxLength={240} onChange={(event) => editImage({ group_id: event.target.value })} />
          </label>
          <div className="fp-reference-evaluation-actions">
            <button className="secondary-action" type="button" onClick={() => saveImage(false)}>{t("Save this review", "保存本張確認")}</button>
            <button className="secondary-action" type="button" onClick={() => saveImage(true)}>{t("Save and view next image", "保存並看下一張")}</button>
          </div>
        </fieldset>
        {savedImage && <p className="alert alert-info" role="status">{t(`Saved review for ${savedImage}.`, `已保存 ${savedImage} 的確認。`)}</p>}
      </>}
      {mode === "table" && <>
        <div className="fp-ext-table-wrap"><table className="fp-ext-table" data-testid="reference-evaluation-table">
          <thead><tr>
            <th>{t("Include", "納入")}</th><th>{t("Image", "圖片")}</th><th>{t("Truth", "真值")}</th>
            <th>{t("Reviewed", "已人工確認")}</th><th>{t("Reviewer", "覆核者")}</th>
            <th>{t("All boxes confirmed", "框標註完整")}</th><th>{t("Batch / group", "批次／群組")}</th>
          </tr></thead>
          <tbody>{dataset.images.slice(page * pageSize, (page + 1) * pageSize).map((item) => {
            const row = rows[item.id];
            const change = (update: Partial<Confirmation>) => updateDraft(item.id, { ...row, ...update });
            return <tr key={item.id}>
              <td><input type="checkbox" checked={row.include} disabled={readOnly} onChange={(event) => change({ include: event.target.checked })}
                aria-label={t(`Include ${item.name}`, `納入 ${item.name}`)} /></td>
              <th scope="row">{item.name}</th>
              <td><select value={row.truth ?? ""} disabled={readOnly} onChange={(event) => change({ truth: (event.target.value || null) as Truth })}
                aria-label={t(`Truth for ${item.name}`, `${item.name} 真值`)}><TruthOptions /></select></td>
              <td><input type="checkbox" checked={row.verified} disabled={readOnly} onChange={(event) => change({ verified: event.target.checked })}
                aria-label={t(`Reviewed ${item.name}`, `已人工確認 ${item.name}`)} /></td>
              <td><input value={row.reviewer} maxLength={240} disabled={readOnly} onChange={(event) => change({ reviewer: event.target.value })}
                aria-label={t(`Reviewer for ${item.name}`, `${item.name} 覆核者`)} /></td>
              <td><input type="checkbox" checked={row.annotations_complete} disabled={readOnly} onChange={(event) => change({ annotations_complete: event.target.checked })}
                aria-label={t(`All boxes confirmed for ${item.name}`, `${item.name} 框標註完整`)} /></td>
              <td><input value={row.group_id} maxLength={240} disabled={readOnly} onChange={(event) => change({ group_id: event.target.value })}
                aria-label={t(`Batch or group for ${item.name}`, `${item.name} 批次／群組`)} /></td>
            </tr>;
          })}</tbody>
        </table></div>
        {pages > 1 && <div className="fp-reference-evaluation-actions">
          <button className="secondary-action" type="button" disabled={page === 0}
            onClick={() => setPage(page - 1)}>{t("Previous page", "上一頁")}</button>
          <span>{page + 1} / {pages}</span>
          <button className="secondary-action" type="button" disabled={page + 1 >= pages}
            onClick={() => setPage(page + 1)}>{t("Next page", "下一頁")}</button>
        </div>}
      </>}
      {purpose === "independent" && <fieldset className="fp-reference-review-fields" disabled={readOnly}>
        <legend>{t("Independent evaluation", "獨立評估")}</legend>
        <label><input type="checkbox" checked={independent} onChange={(event) => {
          invalidate();
          setIndependent(event.target.checked);
        }} />{t("Confirm the dataset was not used for training, sample selection, or threshold tuning", "確認未用於訓練、選樣或調整門檻")}</label>
        <label>{t("Independent split basis", "獨立切分依據")}
          <input value={split} maxLength={2000} onChange={(event) => {
            invalidate();
            setSplit(event.target.value);
          }} />
        </label>
      </fieldset>}
      {pending && <p className="fp-muted">{t("Save this image review before preparing the manifest.", "請先保存本張確認，再建立評估清單。")}</p>}
      {prepareError && <p className="alert alert-error" role="alert">{prepareError}</p>}
      {preparedCount !== undefined && <p className="alert alert-info" role="status" data-testid="reference-evaluation-prepared">
        {t(`Evaluation manifest passed ground-truth and overlap checks for ${preparedCount} images.`, `評估清單已通過真值與資料重疊檢查，共 ${preparedCount} 張圖片。`)}
      </p>}
      <button className="secondary-action" type="button" data-testid="prepare-reference-evaluation"
        disabled={readOnly || Boolean(pending)} onClick={() => void prepare()}>
        {preparing ? t("Preparing the evaluation manifest…", "正在建立評估清單…") : t("Confirm and prepare evaluation manifest", "確認並建立評估清單")}
      </button>
    </>}
  </section>;
}

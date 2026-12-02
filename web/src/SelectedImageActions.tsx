import { useEffect, useState } from "react";
import { api, type RunImageDetails } from "./api";
import { useUiLanguage } from "./UiLanguage";

export default function SelectedImageActions({ runId, index, cartCount, onCartCountChange }: {
  runId: string;
  index: number;
  cartCount: number | null;
  onCartCountChange: (count: number) => void;
}) {
  const { t } = useUiLanguage();
  const [details, setDetails] = useState<RunImageDetails | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [retryCount, setRetryCount] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    api.runImageDetails(runId, index, controller.signal)
      .then((response) => {
        if (!controller.signal.aborted) setDetails(response);
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setError(t("Could not load the selected image details.", "無法載入這張影像的詳細資訊。"));
        }
      });
    return () => controller.abort();
  }, [runId, index, cartCount, retryCount, t]);

  async function toggleCuration() {
    if (!details || busy) return;
    setBusy(true);
    setError("");
    try {
      const response = details.in_curation
        ? await api.removeCurationItem(details.curation_id)
        : await api.addCuration(runId, [index]);
      setDetails({ ...details, in_curation: response.items.some((item) => item.id === details.curation_id) });
      onCartCountChange(response.total);
    } catch {
      setError(t("Could not update the selected image in curation.", "無法更新這張影像的策展狀態。"));
    } finally {
      setBusy(false);
    }
  }

  const manifest = details?.manifest;
  return <div className="selected-image-actions">
    <button type="button" className="workspace-secondary" disabled={!details || busy}
      onClick={() => void toggleCuration()}>
      {details?.in_curation ? t("Remove image from curation", "把這張影像移出策展清單") : t("Add image to curation", "把這張影像加入策展清單")}
    </button>
    {error && <div role="alert">{error} {!details && <button type="button" className="workspace-secondary" onClick={() => {
      setError("");
      setRetryCount((value) => value + 1);
    }}>{t("Try again", "重試")}</button>}</div>}
    {manifest && <details className="selected-image-manifest">
      <summary>{t("Dataset manifest", "影像清單（Manifest）")}</summary>
      <dl>
        <dt>SHA-256</dt><dd><code>{manifest.sha256}</code></dd>
        <dt>{t("Perceptual hash", "感知雜湊")}</dt><dd><code>{manifest.phash || "—"}</code></dd>
        <dt>{t("File size", "檔案大小")}</dt><dd>{manifest.size.toLocaleString()} {t("bytes", "位元組")}</dd>
        <dt>{t("File time", "檔案時間")}</dt><dd>{manifest.captured_at}</dd>
        {Object.entries(manifest.embedding_refs || {}).map(([model, row]) => <div key={model}>
          <dt>{model}</dt><dd>{t(`Embedding row ${row}`, `嵌入向量第 ${row} 列`)}</dd>
        </div>)}
      </dl>
    </details>}
  </div>;
}

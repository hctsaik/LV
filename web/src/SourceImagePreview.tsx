import { type ReactNode, useId, useEffect, useRef, useState } from "react";
import { useUiLanguage } from "./UiLanguage";

export default function SourceImagePreview({ src, filename, box, children }: {
  children?: ReactNode;
  src: string;
  filename: string;
  box?: [number, number, number, number] | null;
}) {
  const { t } = useUiLanguage();
  const titleId = useId();
  const dialog = useRef<HTMLDialogElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const viewport = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [actualSize, setActualSize] = useState(false);
  const [loadError, setLoadError] = useState(false);
  const [size, setSize] = useState<{ width: number; height: number }>();

  useEffect(() => {
    if (open) dialog.current?.showModal();
  }, [open]);

  return (
    <>
      <button ref={trigger} type="button" className="workspace-secondary source-preview-open" onClick={() => {
        setActualSize(false);
        setLoadError(false);
        setSize(undefined);
        setOpen(true);
      }}>{children ?? t("Open full-size image", "放大檢視")}</button>
      {(!children || open) && <dialog ref={dialog} className="source-preview-dialog" aria-labelledby={titleId} onClose={() => {
        setOpen(false);
        trigger.current?.focus();
      }}>
        {open && <>
          <header>
            <div><h2 id={titleId} title={filename}>{filename}</h2>
              {size && <p>{size.width.toLocaleString()} × {size.height.toLocaleString()} px</p>}</div>
            <div className="source-preview-controls">
              <div role="group" aria-label={t("Image zoom", "影像縮放")}>
                <button type="button" className="workspace-secondary" aria-pressed={!actualSize} disabled={!size}
                  onClick={() => setActualSize(false)}>{t("Fit", "符合視窗")}</button>
                <button type="button" className="workspace-secondary" aria-pressed={actualSize} disabled={!size}
                  onClick={() => { setActualSize(true); viewport.current?.focus(); }}>100%</button>
              </div>
              <button type="button" className="workspace-secondary" autoFocus onClick={() => dialog.current?.close()}>{t("Close", "關閉")}</button>
            </div>
          </header>
          <div className={`source-preview-viewport${actualSize ? " source-preview-actual" : ""}`} ref={viewport}
            tabIndex={actualSize ? 0 : -1} role="region" aria-label={t("Full-size image viewport", "放大檢視區")}>
            {loadError ? <p role="alert">{t("The source image could not be loaded. Check that it is still available on this device.", "無法載入來源影像。請確認本機檔案仍可讀取。")}</p> : (
              <div className="source-preview-art">
                <img src={src} alt={filename} onError={() => setLoadError(true)} onLoad={(event) => {
                  const { naturalWidth: width, naturalHeight: height } = event.currentTarget;
                  setSize({ width, height });
                }} />
                {box && <svg aria-label={t("Selected object bounding box", "所選物件框")} viewBox="0 0 1 1" preserveAspectRatio="none">
                  <rect x={box[0] - box[2] / 2} y={box[1] - box[3] / 2} width={box[2]} height={box[3]} />
                </svg>}
              </div>
            )}
          </div>
        </>}
      </dialog>}
    </>
  );
}

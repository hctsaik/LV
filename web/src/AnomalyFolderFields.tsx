import type { ComponentProps } from "react";
import { api } from "./api";
import { useUiLanguage } from "./UiLanguage";

const isNativeFolder = (value: string) => value.startsWith("@nativeapp-folder:");

type FieldProps = { value: string; onChangeValue: (value: string) => void };

export function LocalFolderInput({ value, onChangeValue, ...inputProps }: FieldProps & Omit<ComponentProps<"input">, "value" | "onChange">) {
  return <input {...inputProps} value={isNativeFolder(value) ? api.folderName(value) : value}
    onChange={(event) => onChangeValue(event.currentTarget.value)} />;
}

export function LocalFolderListInput({ value, onChangeValue, caption, description, ...textareaProps }: FieldProps
  & { caption: string; description?: string } & Omit<ComponentProps<"textarea">, "value" | "onChange">) {
  const { t } = useUiLanguage();
  const lines = value.split(/\r?\n/);
  const grants = lines.filter(isNativeFolder);
  const typed = lines.filter((line) => !isNativeFolder(line)).join("\n");
  return <div className="anomaly-wide">
    <label>{caption}<textarea {...textareaProps} value={typed}
      onChange={(event) => onChangeValue([event.currentTarget.value, ...grants].filter(Boolean).join("\n"))} />
      {description && <small>{description}</small>}
    </label>
    {grants.length > 0 && <ul className="folder-list" aria-label={t("Selected local folders", "已選本機資料夾")}>
      {grants.map((grant) => <li key={grant} title={api.folderTitle(grant)}>
        <span className="folder-chip-dot" /><span className="folder-chip-name">{api.folderName(grant)}</span>
        <button type="button" disabled={textareaProps.disabled} aria-label={t(`Remove ${api.folderName(grant)}`, `移除 ${api.folderName(grant)}`)}
          onClick={() => onChangeValue([typed, ...grants.filter((item) => item !== grant)].filter(Boolean).join("\n"))}>×</button>
      </li>)}
    </ul>}
  </div>;
}

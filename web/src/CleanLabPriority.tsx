import type { CleanLabPriorityInfo, CleanLabVote, NeighborSource } from "./api";
import { useUiLanguage } from "./UiLanguage";
import "./cleanlabPriority.css";

type Props = {
  models: string[];
  source: NeighborSource;
  onChange: (source: NeighborSource) => void;
  info?: CleanLabPriorityInfo;
};

export function PriorityControls({ models, source, onChange, info }: Props) {
  const { t } = useUiLanguage();
  const multi = source === "consensus" || source === "consensus_adaptive";
  const adaptive = source === "adaptive" || source === "consensus_adaptive";
  function change(consensus: boolean, auto: boolean) {
    onChange(consensus ? (auto ? "consensus_adaptive" : "consensus") : (auto ? "adaptive" : "knn"));
  }
  return <section className="cl-priority" data-testid="cleanlab-priority">
    <div className="cl-priority-options">
      <strong>{t("Prioritize for review", "優先覆核")}</strong>
      <label><input type="checkbox" checked={multi} disabled={models.length < 2}
        onChange={(event) => change(event.target.checked, adaptive)} />
        {t("Model consensus", "多模型共識")}</label>
      <label><input type="checkbox" checked={adaptive}
        onChange={(event) => change(multi, event.target.checked)} />
        {t("Automatic class thresholds", "分類別自動門檻")}</label>
      {source !== "knn" && <button type="button" className="workspace-secondary" onClick={() => onChange("knn")}>
        {t("Show full list", "顯示完整清單")}</button>}
    </div>
    {models.length < 2 && <small>{t("Select at least two models and rerun analysis to compare votes.",
      "要使用共識，請在分析設定勾選至少兩個模型並重新分析。")}</small>}
    {info && <>
      <div className="cl-priority-summary" role="status" data-testid="priority-summary">
        <strong>{t(`${info.after} of ${info.before} prioritized`, `優先覆核 ${info.after} / ${info.before} 筆`)}</strong>
        <span>{t(`${info.before - info.after} remain in the full list. Hidden cases can still contain errors.`,
          `其餘 ${info.before - info.after} 筆保留在完整清單，仍可能有錯標。`)}</span>
      </div>
      {multi && <small>{t(`The active model and at least ${info.required} of ${info.models.length} models in total must support the same suggestion with more than half of their neighbor votes.`,
        `目前模型須支持該建議，且含目前模型至少 ${info.required} / ${info.models.length} 個模型的近鄰過半支持相同類別。`)}</small>}
      {adaptive && <small>{t("Each model requires stronger support for sparse classes and classes with less consistent neighbors. Thresholds are based on the original class.",
        "各模型依原類別的樣本量與近鄰一致性計算門檻。樣本少或一致性低時，建議類別須獲得更高的近鄰支持。")}</small>}
      <details>
        <summary>{t("Counts and voting rules by class", "各類別筆數與投票門檻")}</summary>
        <div className="cl-priority-table"><table>
          <thead><tr>
            <th>{t("Original", "原類別")}</th><th>{t("Samples", "樣本")}</th>
            <th>{t("Full", "完整")}</th><th>{t("Priority", "優先")}</th>
            {info.models.map(model => <th key={model}>{model}</th>)}
          </tr></thead>
          <tbody>{info.classes.map(row => <tr key={row.label}>
            <td>{row.label}</td><td>{row.count}</td><td>{row.before}</td><td>{row.after}</td>
            {row.thresholds.map((value, index) => <td key={info.models[index]}>{adaptive ? "≥" : ">"} {value}%</td>)}
          </tr>)}</tbody>
        </table></div>
      </details>
    </>}
  </section>;
}

export function PriorityVotes({ votes }: {votes: CleanLabVote[]}) {
  const { t } = useUiLanguage();
  return <div className="cl-priority-votes" data-testid="priority-votes">
    <strong>{t("Model votes", "各模型投票")} · {votes.filter(v => v.agrees).length} / {votes.length}</strong>
    {votes.map(v => <small key={v.model}>{v.model} · {v.suggested === null
      ? t("No competing class", "未提出其他類別")
      : `${v.suggested} ${((v.share ?? 0) * 100).toFixed(0)}%`} · {t("Threshold", "門檻")} {v.threshold === 50 ? ">" : "≥"} {v.threshold}% · {v.agrees ? t("Supports", "支持") : t("No vote", "未支持")}</small>)}
  </div>;
}

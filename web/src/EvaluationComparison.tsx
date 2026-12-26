import { useEffect, useMemo, useState } from "react";
import type { FalsePositiveEvaluation } from "./api";
import { compareImages, comparisonCsv, type ComparedImage } from "./pairedEvaluationRows";
import { referenceDatasetApi } from "./referenceDatasetApi";

function SourcePreview({ dataset, row }: { dataset: string; row: ComparedImage }) {
  const [url, setUrl] = useState("");
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    let objectUrl = "";
    async function open() {
      try {
        const response = await fetch(referenceDatasetApi.datasetImage(dataset, row.id),
          { signal: controller.signal, cache: "no-store" });
        if (!response.ok) throw new Error();
        const blob = await response.blob();
        const bytes = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
        const sha = Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2, "0")).join("");
        if (sha !== row.sha) throw new Error();
        if (controller.signal.aborted) return;
        objectUrl = URL.createObjectURL(blob);
        setUrl(objectUrl);
      } catch {
        if (!controller.signal.aborted) setFailed(true);
      }
    }
    void open();
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [dataset, row.id, row.sha]);
  if (failed) return <p role="alert">無法核對評估時的原圖。請檢查資料集、影像指紋及讀取權限。</p>;
  return url ? <img alt="評估原圖" src={url} style={{ maxWidth: "100%", maxHeight: 360 }}
    onError={() => setFailed(true)} /> : <span role="status">核對影像中…</span>;
}

const decisions = { correct: "正確", miss: "漏檢", false_alarm: "誤逮", abstain: "拒判", unknown: "未知" };
const changes = { regression: "新增錯例", persistent: "持續錯例", recovered: "改善", review: "待判讀", stable: "持續正確" };
const filters = { all: "全部", ...changes };

export default function EvaluationComparison({ evaluation }: { evaluation: FalsePositiveEvaluation }) {
  const rows = useMemo(() => compareImages(evaluation), [evaluation]);
  const [filter, setFilter] = useState(rows.some(row => row.change === "regression") ? "regression" : "all");
  const [search, setSearch] = useState("");
  const [limit, setLimit] = useState(30);
  const [selected, setSelected] = useState("");
  const query = search.trim().toLowerCase();
  const visible = rows.filter(row => (filter === "all" || row.change === filter)
    && [row.id, row.group, row.sha].some(value => value.toLowerCase().includes(query)));
  const active = visible.find(row => row.id === selected);
  const dataset = evaluation.manifest.dataset_id;
  function reset() { setLimit(30); setSelected(""); }
  function download() {
    const url = URL.createObjectURL(new Blob([comparisonCsv(evaluation, visible)], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = evaluation.id + "-comparison.csv";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return <section aria-label="逐圖回查">
    <h4>逐圖回查 · {visible.length} / {rows.length} 張</h4>
    <p className="fp-ext-boundary">只比較整張影像是否告警。任一模型拒判或資料缺失時列為待判讀，不改變原評估門檻與框層級結果。</p>
    <div className="fp-ext-downloads">
      <label>變化類型 <select value={filter} onChange={event => { setFilter(event.target.value); reset(); }}>
        {Object.entries(filters).map(([key, name]) => <option key={key} value={key}>
          {name} ({key === "all" ? rows.length : rows.filter(row => row.change === key).length})
        </option>)}
      </select></label>
      <label>查找影像 <input type="search" value={search} placeholder="影像 ID、群組或 SHA-256"
        onChange={event => { setSearch(event.target.value); reset(); }} /></label>
      <button type="button" className="fp-secondary-button" disabled={!visible.length} onClick={download}>
        下載篩選結果 CSV（AI4BI）
      </button>
    </div>
    <p className="fp-ext-boundary">可在 AI4BI 資料工作區匯入。每張一列，image_id 為原圖 SHA-256，可貼回此處查圖。這是固定資料評估，請與線上推論分開統計。</p>
    {visible.length === 0 ? <p role="status">找不到符合條件的影像。</p> : <div className="fp-ext-table-wrap">
      <table className="fp-ext-table" aria-label="逐圖變化">
        <thead><tr><th>影像 ID</th><th>群組</th><th>真值</th><th>改善前</th><th>改善後</th><th>變化</th></tr></thead>
        <tbody>{visible.slice(0, limit).map(row => <tr key={row.id}>
          <td><button type="button" aria-pressed={active?.id === row.id} className="fp-secondary-button"
            onClick={() => setSelected(active?.id === row.id ? "" : row.id)}>{row.id}</button></td>
          <td>{row.group || "—"}</td><td>{row.truth === "defect" ? "瑕疵" : row.truth === "normal" ? "正常" : "未知"}</td>
          <td>{decisions[row.before]}</td><td>{decisions[row.after]}</td><td>{changes[row.change]}</td>
        </tr>)}</tbody>
      </table>
      {visible.length > limit && <button type="button" className="fp-secondary-button" onClick={() => setLimit(limit + 30)}>再顯示 30 張</button>}
    </div>}
    {active && <div>
      <p style={{ overflowWrap: "anywhere" }}>SHA-256 · {active.sha}</p>
      {typeof dataset === "string" && /^dataset_[a-zA-Z0-9]+$/.test(dataset) && /^image_[0-9a-f]{16}$/.test(active.id)
        ? <SourcePreview key={active.id} dataset={dataset} row={active} />
        : <p>此評估沒有可回查的資料集連結，請依影像指紋核對原圖。</p>}
    </div>}
  </section>;
}

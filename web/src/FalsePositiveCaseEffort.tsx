import { useEffect, useState, type FormEvent } from "react";
import { api, type FalsePositiveCase, type FalsePositiveEffortComparison, type FalsePositiveEffortMeasurement } from "./api";

const runningTimers = new Map<string, number>();
const minuteFields = {
  setup_minutes: "首次設定分鐘",
  active_minutes: "本次實際操作分鐘",
  waiting_minutes: "本次等待運算分鐘",
} as const;
const countFields = {
  repeated_inputs: "重複輸入次數",
  wrong_target_rework: "選錯目標重作次數",
  evidence_returns: "證據不足退回次數",
  quality_errors: "覆核發現的錯誤數",
  unsupported_claims: "缺乏證據的原因陳述數",
} as const;
const identityFields = {
  study_id: "研究編號", pair_id: "配對編號", case_group: "案例群組", reviewer: "調查者",
} as const;

export default function FalsePositiveCaseEffort({ caseData, onSaved }: {
  caseData: FalsePositiveCase;
  onSaved: (next: FalsePositiveCase) => void;
}) {
  const [running, setRunning] = useState(() => runningTimers.has(caseData.id));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [open, setOpen] = useState(false);
  const [comparison, setComparison] = useState<FalsePositiveEffortComparison | null>(null);
  const measurements = caseData.effort_measurements ?? [];

  useEffect(() => {
    if (!open) return;
    let current = true;
    void api.falsePositiveEffort(caseData.id).then((next) => {
      if (current) setComparison(next);
    }).catch((reason: unknown) => { if (current) setError(reason instanceof Error ? reason.message : "無法讀取工時比較。"); });
    return () => { current = false; };
  }, [caseData.id, caseData.revision, open]);

  async function persist(operation: () => Promise<FalsePositiveCase>) {
    setBusy(true);
    setError("");
    try {
      onSaved(await operation());
      return true;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "無法保存工時。");
      return false;
    } finally {
      setBusy(false);
    }
  }

  async function pauseTimer() {
    const start = runningTimers.get(caseData.id);
    if (start === undefined) return;
    if (await persist(() => api.recordFalsePositiveEffort(caseData.id, {
      expected_revision: caseData.revision, minutes: Math.max(0, performance.now() - start) / 60000,
      mode: "add", note: "手動計時",
    }))) {
      runningTimers.delete(caseData.id);
      setRunning(false);
    }
  }

  function editEffort(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const values = new FormData(event.currentTarget);
    void persist(() => api.recordFalsePositiveEffort(caseData.id, {
      expected_revision: caseData.revision, minutes: Number(values.get("minutes")),
      mode: "set", note: String(values.get("note") ?? ""),
    }));
  }

  async function measure(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const values = new FormData(form);
    const text = (name: string) => String(values.get(name) ?? "").trim();
    const measurement: FalsePositiveEffortMeasurement = {
      study_id: text("study_id"), pair_id: text("pair_id"), case_group: text("case_group"), reviewer: text("reviewer"),
      quality_reviewer: text("quality_reviewer"), condition: text("condition") === "原有流程" ? "原有流程" : "LV 查案流程",
      order: text("order") === "2" ? 2 : 1, completed: values.has("completed"), quality_reviewed: values.has("quality_reviewed"),
      setup_minutes: Number(values.get("setup_minutes")), active_minutes: Number(values.get("active_minutes")),
      waiting_minutes: Number(values.get("waiting_minutes")), repeated_inputs: Number(values.get("repeated_inputs")),
      wrong_target_rework: Number(values.get("wrong_target_rework")), evidence_returns: Number(values.get("evidence_returns")),
      quality_errors: Number(values.get("quality_errors")), unsupported_claims: Number(values.get("unsupported_claims")),
    };
    if (await persist(() => api.measureFalsePositiveEffort(caseData.id, { expected_revision: caseData.revision, ...measurement }))) {
      form.reset();
    }
  }

  function correct(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const values = new FormData(event.currentTarget);
    void persist(() => api.correctFalsePositiveMeasurement(caseData.id, Number(values.get("index")), {
      expected_revision: caseData.revision, reason: String(values.get("reason") ?? ""),
      withdrawn: values.get("action") === "withdraw",
    }));
  }

  return <details className="fp-card fp-case-effort" data-testid="fp-case-effort" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>調查工時：已記錄 {caseData.effort_minutes.toFixed(1)} 分鐘</summary>
    <p className="fp-boundary-note">手動開始或暫停，切換頁面後仍會計時。未暫停的時間不自動入帳，可補登或修正。</p>
    {error && <p className="alert alert-error" role="alert">{error}</p>}
    {running ? <>
      <p role="status">調查計時中</p>
      <button type="button" className="fp-secondary-button" disabled={busy} onClick={() => void pauseTimer()}>暫停並記錄工時</button>
    </> : <button type="button" className="fp-secondary-button" disabled={busy} onClick={() => {
      runningTimers.set(caseData.id, performance.now());
      setRunning(true);
    }}>開始調查計時</button>}
    <form className="fp-form" key={caseData.effort_minutes} onSubmit={editEffort}>
      <label>修正後累計分鐘數<input name="minutes" type="number" min={0} max={1000000} step="any" defaultValue={caseData.effort_minutes} required /></label>
      <label>補登／修正原因<input name="note" maxLength={4000} /></label>
      <button className="fp-secondary-button" type="submit" disabled={busy}>儲存修正工時</button>
    </form>
    <form className="fp-form" onSubmit={(event) => void measure(event)}>
      <p className="fp-form-wide fp-boundary-note">固定案例比較使用同一研究、配對、案例群組與調查者。另一位覆核者檢查品質，未完成的紀錄會保留供查閱。</p>
      {Object.entries(identityFields).map(([name, label]) => <label key={name}>{label}<input name={name} maxLength={240} /></label>)}
      {Object.entries(minuteFields).map(([name, label]) => <label key={name}>{label}<input name={name} type="number" min={0} step="any" defaultValue={0} required /></label>)}
      {Object.entries(countFields).map(([name, label]) => <label key={name}>{label}<input name={name} type="number" min={0} step={1} defaultValue={0} required /></label>)}
      <label>測量流程<select name="condition"><option>原有流程</option><option>LV 查案流程</option></select></label>
      <label>配對中的執行順序<select name="order"><option>1</option><option>2</option></select></label>
      <label>獨立品質覆核者<input name="quality_reviewer" maxLength={240} /></label>
      <label><input type="checkbox" name="completed" /> 本次調查已完成</label>
      <label><input type="checkbox" name="quality_reviewed" /> 已完成獨立品質覆核</label>
      <button className="fp-secondary-button fp-form-wide" type="submit" disabled={busy}>記錄本次固定案例測量</button>
    </form>
    {comparison && <div data-testid="fp-effort-comparison" role="status">
      {comparison.mean_active_minutes_difference === null
        ? <p>尚無完成配對且通過獨立覆核的工時紀錄，無法估計操作時間差。</p>
        : <>
          <p>已配對 {comparison.matched_pairs} 組，原有流程減 LV 的平均操作時間差 {comparison.mean_active_minutes_difference.toFixed(1)} 分鐘。</p>
          <p>品質未變差 {comparison.quality_not_worse_pairs}／{comparison.matched_pairs} 組。</p>
          <table className="fp-ext-table">
            <thead><tr><th>配對</th><th>調查者</th><th>操作時間差（分鐘）</th><th>等待時間差（分鐘）</th><th>品質未變差</th></tr></thead>
            <tbody>{comparison.pairs.map((pair) => <tr key={JSON.stringify([pair.study_id, pair.pair_id, pair.case_group, pair.reviewer])}>
              <td>{pair.pair_id}</td><td>{pair.reviewer}</td><td>{pair.active_minutes_difference.toFixed(1)}</td>
              <td>{pair.waiting_minutes_difference.toFixed(1)}</td><td>{pair.quality_not_worse ? "是" : "否"}</td>
            </tr>)}</tbody>
          </table>
          {!comparison.order_balanced && <p>目前未涵蓋兩種執行先後，可能受到熟悉案例的影響。</p>}
        </>}
      {comparison.excluded.length > 0 && <p>{comparison.excluded.length} 筆歷史、未完成或未配對紀錄未納入比較。</p>}
    </div>}
    {(measurements.length > 0 || Boolean(caseData.effort_log?.length)) && <details>
      <summary>查看工時與品質原始紀錄</summary>
      <pre>{JSON.stringify({ records: measurements, corrections: caseData.effort_log, comparison }, null, 2)}</pre>
      {measurements.length > 0 && <form className="fp-form" onSubmit={correct}>
        <label>修正測量紀錄<select name="index">{measurements.map((record, index) =>
          <option key={index} value={index}>{index + 1} · {record.condition} · {record.pair_id || "未配對"}{record.withdrawn ? " · 已撤回" : ""}</option>)}</select></label>
        <label>測量修正操作<select name="action"><option value="withdraw">撤回</option><option value="restore">恢復</option></select></label>
        <label>撤回／恢復測量原因<input name="reason" maxLength={4000} required /></label>
        <button className="fp-secondary-button" type="submit" disabled={busy}>儲存測量修正</button>
      </form>}
    </details>}
  </details>;
}

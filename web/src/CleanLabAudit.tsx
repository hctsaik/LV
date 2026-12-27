import { useEffect, useRef, useState } from "react";
import { api, request, requestLabelingHandoff } from "./api";
import { useUiLanguage } from "./UiLanguage";
import "./cleanlabAudit.css";

type Box = [number, number, number, number, number, number?];
type Issue = {
  id: string;
  image: number;
  kind: string;
  prediction?: Box;
  target?: number;
  reference?: number;
  peer?: number;
  distance?: number;
  leakage?: boolean;
  iou?: number;
};
type Source = { filename: string; split: string; boxes: Box[] };
type Decision = { decision: string; revision: number };
type Scan = {
  decisions: Record<string, Decision>;
  token: string;
  counts: Record<string, number>;
  issues: Issue[];
  names: string[];
  images: Source[];
};
type Stats = {
  total: number;
  judged?: number;
  changed?: number;
  defer?: number;
  exclude?: number;
  pending?: number;
};
type Report = {
  totals: Stats;
  classes: (Stats & { label: string })[];
  rankings: { model: string; method: string; top: number; judged?: number; changed?: number; correct?: number }[];
};
type Returned = { boxes: Box[]; filename: string; yolo: string };
const percent = (n = 0, d = 0) => (d ? ((100 * n) / d).toFixed(1) + "%" : "—");

function Summary({ report }: { report: Report }) {
  const { t } = useUiLanguage();
  const s = report.totals;
  const complete = (s.judged ?? 0) + (s.exclude ?? 0);
  return (
    <>
      <div className="audit-stats">
        {[
          [t("Finalized", "已定案"), complete + " / " + s.total],
          [t("Pending", "未覆核"), s.pending ?? 0],
          [t("Deferred", "留待覆核"), s.defer ?? 0],
          [t("Excluded", "排除"), s.exclude ?? 0],
          [t("Relabeled", "改標"), s.changed ?? 0],
          [t("Change rate", "已判定改標率"), percent(s.changed, s.judged)],
        ].map(([label, value]) => (
          <div key={label}>
            <span>{label}</span>
            <strong>{value}</strong>
          </div>
        ))}
      </div>
      <progress max={s.total} value={complete} aria-label={t("Review progress", "覆核進度")} />
      <details>
        <summary>{t("Top 50 by ranking and per-class results", "前 50 筆命中率與各類別統計")}</summary>
        <p>
          {t(
            "Only decided labels count. Coverage varies by ranking. These are review outcomes, not independent test accuracy.",
            "只計已判定類別的樣本。各排名覆核覆蓋率可能不同，結果僅供追蹤，無法代表獨立測試準確率。",
          )}
        </p>
        <div className="audit-table">
          <table>
            <thead>
              <tr>
                <th>{t("Model", "模型")}</th>
                <th>{t("Judged / top", "已判定／候選")}</th>
                <th>{t("Label changed", "確認改標")}</th>
                <th>{t("Suggestion matched", "建議符合定案")}</th>
              </tr>
            </thead>
            <tbody>
              {report.rankings.map((r) => (
                <tr key={r.model + r.method}>
                  <td>
                    {r.model} · {r.method}
                  </td>
                  <td>
                    {r.judged ?? 0} / {r.top}
                  </td>
                  <td>{percent(r.changed, r.judged)}</td>
                  <td>{percent(r.correct, r.judged)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <table>
            <thead>
              <tr>
                <th>{t("Original class", "原類別")}</th>
                <th>{t("Judged / total", "已判定／總數")}</th>
                <th>{t("Changed", "改標")}</th>
                <th>{t("Change rate", "改標率")}</th>
              </tr>
            </thead>
            <tbody>
              {report.classes.map((r) => (
                <tr key={r.label}>
                  <td>{r.label}</td>
                  <td>
                    {r.judged ?? 0} / {r.total}
                  </td>
                  <td>{r.changed ?? 0}</td>
                  <td>{percent(r.changed, r.judged)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </>
  );
}

function Overlay({
  url,
  source,
  issue,
  boxes,
  names,
}: {
  url: string;
  source: Source;
  issue?: Issue;
  boxes?: Box[];
  names: string[];
}) {
  const { t } = useUiLanguage();
  const [failed, setFailed] = useState(false);
  const rectangles = (boxes ?? source.boxes).map((box, i) => ({
    box,
    color: boxes ? "#2de491" : i === issue?.target || i === issue?.reference ? "#ffb329" : "#45caff",
  }));
  if (issue?.prediction && !boxes) rectangles.push({ box: issue.prediction, color: "#ff5583" });
  return (
    <figure>
      <figcaption>
        {source.split} · {source.filename}
      </figcaption>
      {failed ? (
        <p role="alert">{t("Image unavailable. Scan again.", "無法讀取影像，請重新檢查。")}</p>
      ) : (
        <div className="audit-photo">
          <img src={url} alt={source.filename} onError={() => setFailed(true)} />
          {rectangles.map(({ box: [cid, x, y, w, h], color }, i) => (
            <span
              key={i}
              title={names[cid]}
              style={{
                left: (x - w / 2) * 100 + "%",
                top: (y - h / 2) * 100 + "%",
                width: w * 100 + "%",
                height: h * 100 + "%",
                borderColor: color,
              }}
            />
          ))}
        </div>
      )}
    </figure>
  );
}

export default function CleanLabAudit({
  runId,
  detector,
  predictionFolder,
}: {
  runId: string;
  detector: boolean;
  predictionFolder?: string;
}) {
  const { t } = useUiLanguage();
  const base = "/api/v1/runs/" + encodeURIComponent(runId) + "/cleanlab/audit";
  const [open, setOpen] = useState(false);
  const [report, setReport] = useState<Report>();
  const [scan, setScan] = useState<Scan>();
  const [confidence, setConfidence] = useState(0.7);
  const [distance, setDistance] = useState(4);
  const [filter, setFilter] = useState("all");
  const [pos, setPos] = useState(0);
  const [used, setUsed] = useState({ confidence, distance });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [batches, setBatches] = useState<Record<string, string>>({});
  const [results, setResults] = useState<Record<string, Returned>>({});
  const active = useRef(0);
  const labels: Record<string, string> = {
    all: t("All", "全部"),
    missing: t("Possible omission", "疑似漏標"),
    shift: t("Shifted", "框偏移"),
    small: t("Too small", "框過小"),
    large: t("Too large", "框過大"),
    duplicate_box: t("Duplicate boxes", "重複框"),
    exact: t("Identical", "相同影像"),
    near: t("Similar", "近似影像"),
    leakage: t("Across splits", "跨分割"),
  };
  const list =
    scan?.issues.filter((i) => filter === "all" || (filter === "leakage" ? i.leakage : i.kind === filter)) ?? [];
  const issue = list[pos];
  const actions: Record<string, string> = {
    keep: t("Keep as is", "保留現況"),
    fix: t("Needs correction", "確認需修正"),
    skip_left: t("Flag first for exclusion", "標記排除第一張"),
    skip_right: t("Flag second for exclusion", "標記排除第二張"),
    pending: t("Reset", "清除判定"),
  };
  const decision = scan && issue && scan.decisions[issue.id];
  const resolved = scan?.issues.filter(
    (i) => scan.decisions[i.id] && scan.decisions[i.id].decision !== "pending",
  ).length;
  async function decide(choice: string) {
    if (!scan || !issue) return;
    setBusy(true);
    setError("");
    try {
      const saved = await request<Decision>(route(issue.id) + "/decision", {
        method: "PUT",
        body: JSON.stringify({ decision: choice, revision: decision?.revision ?? 0 }),
      });
      setScan({ ...scan, decisions: { ...scan.decisions, [issue.id]: saved } });
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  }
  function downloadPlan() {
    if (!scan) return;
    const rows = scan.issues.map((i) => ({
      ...i,
      source: scan.images[i.image],
      second: i.peer != null ? scan.images[i.peer] : undefined,
      decision: scan.decisions[i.id]?.decision ?? "pending",
    }));
    const url = URL.createObjectURL(
      new Blob([JSON.stringify({ schema: 1, names: scan.names, ...used, rows }, null, 2)], {
        type: "application/json",
      }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download = "cleanlab-audit.json";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  const result = issue && results[issue.id];
  const route = (id: string) => base + "/" + scan?.token + "/" + id;
  const image = issue ? (window.NATIVEAPP_LOCAL_API || "") + route(issue.id) + "/image" : "";
  const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
  const change = (n: number) => {
    setPos(n);
    setError("");
  };
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    request<Report>(base + "/metrics", { signal: controller.signal })
      .then(setReport)
      .catch((e) => {
        if (!controller.signal.aborted) setError(message(e));
      });
    return () => controller.abort();
  }, [base, open, scan?.token]);
  useEffect(
    () => () => {
      active.current++;
    },
    [],
  );
  async function analyze() {
    const id = ++active.current;
    setError("");
    setBusy(true);
    setScan(undefined);
    setFilter("all");
    change(0);
    try {
      const data = await request<Scan>(base, {
        method: "POST",
        body: JSON.stringify({
          distance,
          confidence,
          prediction_folder: predictionFolder,
          prediction_folder_grant_id: predictionFolder ? api.folderGrantIds([predictionFolder])[0] : undefined,
        }),
      });
      if (active.current === id) {
        setScan(data);
        setUsed({ confidence, distance });
        setResults({});
      }
    } catch (e) {
      if (active.current === id) setError(message(e));
    } finally {
      if (active.current === id) setBusy(false);
    }
  }
  async function send() {
    setBusy(true);
    setError("");
    try {
      const data = await requestLabelingHandoff<{ handoff_id: string }>(route(issue.id) + "/send", {});
      setBatches((old) => ({ ...old, [issue.id]: data.handoff_id }));
      setResults((old) => {
        const updated = { ...old };
        delete updated[issue.id];
        return updated;
      });
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  }
  async function receive(id: string, hid: string) {
    const data = await request<Returned>(route(id) + "/return/" + encodeURIComponent(hid), { method: "POST" });
    setResults((old) => ({ ...old, [id]: data }));
    setError("");
  }
  useEffect(() => {
    function onReturn(event: Event) {
      const { hid, resolve, reject } = (event as CustomEvent).detail;
      const id = Object.keys(batches).find((key) => batches[key] === hid);
      if (!id || !scan || !scan.issues.some((item) => item.id === id)) return;
      event.preventDefault();
      receive(id, hid)
        .then(() => {
          setOpen(true);
          setFilter("all");
          setPos(scan.issues.findIndex((i) => i.id === id));
          resolve();
        })
        .catch(reject);
    }
    window.addEventListener("lv-cleanlab-return", onReturn);
    return () => window.removeEventListener("lv-cleanlab-return", onReturn);
  }, [scan, batches]);
  return (
    <section className="cleanlab-audit" data-testid="cleanlab-audit">
      <button type="button" className="workspace-secondary" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? "▾ " : "▸ "}
        {t("CleanLab · Dataset quality", "CleanLab · 資料品質檢查")}
      </button>
      {open && (
        <>
          {report && <Summary report={report} />}
          <div className="audit-toolbar">
            {detector && (
              <label>
                {t("Min. confidence", "最低信心")}{" "}
                <input
                  type="number"
                  min=".1"
                  max="1"
                  step=".05"
                  value={confidence}
                  onChange={(e) => setConfidence(Number(e.target.value))}
                  disabled={busy || !predictionFolder}
                />
              </label>
            )}
            <label>
              {t("Hash distance", "雜湊距離上限")}{" "}
              <input
                type="number"
                min="0"
                max="12"
                value={distance}
                onChange={(e) => setDistance(Number(e.target.value))}
                disabled={busy}
              />
            </label>
            <button
              type="button"
              className="primary-action"
              disabled={
                busy ||
                confidence < 0.1 ||
                confidence > 1 ||
                distance < 0 ||
                distance > 12 ||
                !Number.isInteger(distance)
              }
              onClick={analyze}
            >
              {t("Scan images", "檢查影像")}
            </button>
            {busy && <span role="status">{t("Working locally…", "本機處理中…")}</span>}
          </div>
          {detector && (
            <p>
              {predictionFolder
                ? t(
                    "Six-column predictions must use the same class IDs. Predictions",
                    "六欄預測須使用相同類別編號。預測來源",
                  ) +
                  " · " +
                  api.folderTitle(predictionFolder)
                : t(
                    "Choose a predictions folder in setup to check missing, shifted or incorrectly sized boxes. Duplicate checks work without it.",
                    "在分析設定選擇模型預測資料夾，即可檢查漏標、偏移及大小。未選擇時仍可檢查重複框及影像。",
                  )}
            </p>
          )}
          {error && <p role="alert">{error}</p>}
          {scan && (
            <>
              <div className="audit-toolbar">
                <strong>
                  {t("Triaged", "已判定")} {resolved} / {scan.issues.length}
                </strong>
                <button type="button" onClick={downloadPlan}>
                  {t("Download audit JSON", "下載檢查結果 JSON")}
                </button>
                {(used.confidence !== confidence || used.distance !== distance) && (
                  <span>
                    {t("Settings changed. Scan again to refresh results.", "設定已變更，請重新檢查以更新結果。")}
                  </span>
                )}
              </div>
              <p role="status">
                {scan.counts.images} {t("images", "張影像")} · {scan.issues.length}{" "}
                {t("leads, no files modified", "筆線索，原檔未變更")}
                {predictionFolder && (
                  <>
                    {" "}
                    · {t("Missing predictions", "缺少預測")} {scan.counts.missing_file ?? 0} ·{" "}
                    {t("Ambiguous names", "同名無法配對")} {scan.counts.ambiguous ?? 0}
                    {" · "}
                    {t("Below threshold", "低於門檻")} {scan.counts.low_confidence ?? 0}
                  </>
                )}
                {Boolean(scan.counts.no_label_file) && (
                  <>
                    {" "}
                    · {t("No annotation file", "缺少標註檔")} {scan.counts.no_label_file}
                  </>
                )}
                {Boolean(scan.counts.truncated) &&
                  t(
                    " · Showing up to 500 nearest pairs plus 500 across splits",
                    " · 最多列出 500 組近似與 500 組跨分割配對",
                  )}
              </p>
              <div className="audit-toolbar">
                {Object.entries(labels).map(
                  ([key, label]) =>
                    (key === "all" || scan.counts[key] > 0) && (
                      <button
                        type="button"
                        key={key}
                        aria-pressed={filter === key}
                        disabled={busy}
                        onClick={() => {
                          setFilter(key);
                          change(0);
                        }}
                      >
                        {label} {key === "all" ? scan.issues.length : scan.counts[key]}
                      </button>
                    ),
                )}
              </div>
              {issue && (
                <div className="audit-review">
                  <div className="audit-toolbar">
                    <button type="button" disabled={!pos || busy} onClick={() => change(pos - 1)}>
                      {t("Previous", "上一筆")}
                    </button>
                    <strong>
                      {pos + 1} / {list.length} · {labels[issue.kind]} {issue.leakage && labels.leakage}
                    </strong>
                    <button
                      type="button"
                      disabled={pos + 1 >= list.length || busy}
                      onClick={() => change(pos + 1)}
                    >
                      {t("Next", "下一筆")}
                    </button>
                    {issue.iou != null && <span>IoU {issue.iou.toFixed(2)}</span>}
                    {issue.distance != null && (
                      <span>
                        {t("Distance", "距離")} {issue.distance}
                      </span>
                    )}
                  </div>
                  <div className="audit-images">
                    <Overlay
                      key={image}
                      url={image}
                      source={scan.images[issue.image]}
                      names={scan.names}
                      issue={issue}
                    />
                    {issue.peer != null && (
                      <Overlay
                        key={image + "peer"}
                        url={image + "?peer=true"}
                        source={scan.images[issue.peer]}
                        names={scan.names}
                      />
                    )}
                    {result && (
                      <Overlay
                        key={image + "out"}
                        url={image}
                        source={scan.images[issue.image]}
                        names={scan.names}
                        boxes={result.boxes}
                      />
                    )}
                  </div>
                  {detector && (
                    <p>
                      {t(
                        "Blue · original / Amber · target / Pink · prediction",
                        "藍色為原框，黃色為檢查目標，粉色為預測",
                      )}
                      {issue.target != null && (
                        <>
                          {" "}
                          · #{issue.target + 1} {scan.names[scan.images[issue.image].boxes[issue.target][0]]}
                        </>
                      )}
                      {issue.prediction && (
                        <>
                          {" "}
                          · {t("Prediction", "預測")} {scan.names[issue.prediction[0]]}{" "}
                          {percent(issue.prediction[5], 1)}
                        </>
                      )}
                    </p>
                  )}
                  <div className="audit-toolbar">
                    {Object.entries(actions).map(
                      ([key, label]) =>
                        (!key.startsWith("skip_") || issue.peer != null) &&
                        (key !== "pending" || (decision && decision.decision !== "pending")) && (
                          <button
                            key={key}
                            type="button"
                            disabled={busy}
                            aria-pressed={decision?.decision === key}
                            onClick={() => decide(key)}
                          >
                            {label}
                          </button>
                        ),
                    )}
                    <small>
                      {t(
                        "Saved locally in the audit report only. No files are deleted.",
                        "判定僅存於本機檢查報表，未刪檔或變更標籤。",
                      )}
                    </small>
                  </div>
                  {issue.kind === "missing" && (
                    <p>
                      {t(
                        "The proposed box opens as a draft. Check all boxes before saving in Annotation.",
                        "漏標預測框會以草稿送出，請在 Annotation 確認所有框後再儲存。",
                      )}
                    </p>
                  )}
                  {detector && (
                    <div className="audit-toolbar">
                      <button type="button" className="primary-action" disabled={busy} onClick={send}>
                        {t("Edit original copy in Annotation", "送原圖副本至 Annotation")}
                      </button>
                      {batches[issue.id] && (
                        <>
                          <span>{batches[issue.id]}</span>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => receive(issue.id, batches[issue.id]).catch((e) => setError(message(e)))}
                          >
                            {t("Read saved boxes", "回讀已儲存的框")}
                          </button>
                        </>
                      )}
                      {result && (
                        <>
                          <span>
                            {t("Returned in green", "綠色為回傳框")} · {result.boxes.length}
                          </span>
                          <a
                            download={result.filename}
                            href={"data:text/plain;charset=utf-8," + encodeURIComponent(result.yolo)}
                          >
                            {t("Save YOLO TXT copy", "另存 YOLO TXT 副本")}
                          </a>
                        </>
                      )}
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </>
      )}
    </section>
  );
}

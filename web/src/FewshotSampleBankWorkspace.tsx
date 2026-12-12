import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  api,
  type FewshotCandidate,
  type FewshotMonitorQueueItem,
  type FewshotMonitorStatus,
  type FewshotSampleBank,
  type FewshotScan,
  type ModelOption,
} from "./api";
import { LocalFolderInput, LocalFolderListInput } from "./AnomalyFolderFields";
import { useUiLanguage } from "./UiLanguage";
import "./anomalySampling.css";

type Props = { models: ModelOption[]; connected: boolean; active: boolean };
type FewshotStep = "samples" | "scan" | "monitor";
const stepOrder: FewshotStep[] = ["samples", "scan", "monitor"];

function splitLines(value: string) {
  return value.split(/\r?\n/).map((item) => item.trim()).filter(Boolean);
}

function pause(ms: number) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

export default function FewshotSampleBankWorkspace({ models, connected, active }: Props) {
  const { t } = useUiLanguage();
  const [step, setStep] = useState<FewshotStep>("samples");
  const availableModels = useMemo(() => models.filter((model) => model.available), [models]);
  const [sampleFolders, setSampleFolders] = useState("");
  const [modelId, setModelId] = useState("");
  const modelChosenManually = useRef(false);
  const [objectSource, setObjectSource] = useState<"yolo" | "whole_image">("yolo");
  const [classNames, setClassNames] = useState("");
  const [bankIdInput, setBankIdInput] = useState("");
  const [legacyBankFolder, setLegacyBankFolder] = useState("");
  const [bank, setBank] = useState<FewshotSampleBank | null>(null);
  const [working, setWorking] = useState(false);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [targetFolders, setTargetFolders] = useState("");
  const [topK, setTopK] = useState(100);
  const [minProposalConfidence, setMinProposalConfidence] = useState(0);
  const [similarityThreshold, setSimilarityThreshold] = useState(0.3);
  const [scan, setScan] = useState<FewshotScan | null>(null);
  const [scanWorking, setScanWorking] = useState(false);
  const [scanProgress, setScanProgress] = useState("");
  const [scanError, setScanError] = useState("");
  const [scanNotice, setScanNotice] = useState("");
  const [addError, setAddError] = useState("");
  const [accepted, setAccepted] = useState<Record<string, boolean>>({});
  const [classOverrides, setClassOverrides] = useState<Record<string, string>>({});
  const [candidateLimit, setCandidateLimit] = useState(40);
  const [adding, setAdding] = useState(false);
  const [exportDirectory, setExportDirectory] = useState("");
  const [copyImages, setCopyImages] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState("");
  const [exportNotice, setExportNotice] = useState("");
  const [monitorDirectory, setMonitorDirectory] = useState("");
  const [monitorDirectoryIsDefault, setMonitorDirectoryIsDefault] = useState(false);
  const [monitorK, setMonitorK] = useState(100);
  const [monitorWorkspaceId, setMonitorWorkspaceId] = useState("");
  const [monitorStatus, setMonitorStatus] = useState<FewshotMonitorStatus | null>(null);
  const [monitorWorking, setMonitorWorking] = useState(false);
  const [monitorProgress, setMonitorProgress] = useState("");
  const [monitorError, setMonitorError] = useState("");
  const [monitorNotice, setMonitorNotice] = useState("");
  const [monitorLabels, setMonitorLabels] = useState<Record<string, string>>({});
  const [monitorQueueLimit, setMonitorQueueLimit] = useState(30);
  const [monitorLabeling, setMonitorLabeling] = useState(false);
  const [monitorConfig, setMonitorConfig] = useState("");
  const monitorAutoOpenKey = useRef("");
  const monitorDirectoryForRequest = monitorDirectoryIsDefault ? "" : monitorDirectory.trim();
  const monitorLocationSignature = JSON.stringify([bank?.sample_bank_id, splitLines(targetFolders), monitorDirectoryForRequest]);
  const monitorSignature = JSON.stringify([bank?.sample_bank_id, splitLines(targetFolders), monitorDirectoryForRequest, monitorK]);
  const monitorCurrent = monitorConfig === monitorSignature;
  const busyStep = working ? "samples" : scanWorking || adding || exporting ? "scan" : monitorWorking || monitorLabeling ? "monitor" : null;

  function openStep(next: FewshotStep) {
    setStep(next);
    document.getElementById("fewshot-step-" + next)?.focus();
  }

  function activateBank(next: FewshotSampleBank) {
    setBank(next);
    setBankIdInput(next.sample_bank_id);
    if (bank?.sample_bank_id === next.sample_bank_id) return;
    setScan(null);
    setAccepted({});
    setClassOverrides({});
    setScanError("");
    setScanNotice("");
    setAddError("");
    setExportError("");
    setExportNotice("");
    setMonitorWorkspaceId("");
    setMonitorStatus(null);
    setMonitorLabels({});
    setMonitorError("");
    setMonitorNotice("");
    setMonitorConfig("");
  }

  useEffect(() => {
    if (!active || modelChosenManually.current || !availableModels.length) return;
    const preferred = availableModels.find((item) => item.model_id === "dinov2_vits14") || availableModels[0];
    if (!connected) {
      setModelId(preferred.model_id);
      return;
    }
    let current = true;
    void api.anomalyModels().then(({ items }) => {
      if (!current) return;
      const currentModel = items.find((model) => model.active);
      const compatible = availableModels.find((model) => model.model_id === currentModel?.meta.model);
      if (!modelChosenManually.current) setModelId(compatible?.model_id || preferred.model_id);
    }).catch(() => {
      if (current && !modelChosenManually.current) setModelId(preferred.model_id);
    });
    return () => { current = false; };
  }, [availableModels, connected, active]);

  useEffect(() => {
    if (step !== "monitor") {
      monitorAutoOpenKey.current = "";
      return;
    }
    if (!connected || !bank || !splitLines(targetFolders).length) return;
    const key = monitorLocationSignature;
    if (monitorAutoOpenKey.current === key) return;
    monitorAutoOpenKey.current = key;
    setMonitorWorking(true);
    setMonitorError("");
    const location = monitorLocation();
    if (!location) {
      setMonitorWorking(false);
      return;
    }
    void api.openFewshotMonitorWorkspace(location).then(({ monitor, workspace_dir }) => {
      if (monitorAutoOpenKey.current !== key) return;
      if (monitorDirectoryIsDefault || !monitorDirectory.trim()) {
        setMonitorDirectory(workspace_dir);
        setMonitorDirectoryIsDefault(true);
      }
      if (monitor) showMonitor(monitor, location);
    }).catch((reason) => {
      if (monitorAutoOpenKey.current === key) {
        setMonitorError(reason instanceof Error ? reason.message : "無法讀取監看工作區。");
      }
    }).finally(() => {
      if (monitorAutoOpenKey.current === key) setMonitorWorking(false);
    });
  }, [bank?.sample_bank_id, connected, monitorDirectory, monitorDirectoryIsDefault, monitorLocationSignature, step, targetFolders]);

  async function chooseFewshotFolder(target: "sample" | "scan" | "export" | "legacy" | "monitor") {
    const feedback = { sample: [setError, setNotice], scan: [setScanError, setScanNotice], export: [setExportError, setExportNotice],
      legacy: [setError, setNotice], monitor: [setMonitorError, setMonitorNotice] };
    const [reportError, reportNotice] = feedback[target];
    reportError("");
    reportNotice("");
    if (!window.cimHost?.chooseFile) {
      reportNotice("目前無法開啟本機資料夾選擇視窗。可在欄位輸入資料夾路徑。");
      return;
    }
    try {
      const chosen = await api.chooseNativeFolders();
      if (!chosen.length) return;
      if (chosen.length !== 1) throw new Error("請一次選擇一個本機資料夾。");
      const path = chosen[0];
      if (target === "export") {
        setExportDirectory(path);
      } else if (target === "legacy") {
        setLegacyBankFolder(path);
      } else if (target === "monitor") {
        setMonitorDirectory(path);
        setMonitorDirectoryIsDefault(false);
      } else {
        const update = target === "sample" ? setSampleFolders : setTargetFolders;
        update((value) => [...new Set([...splitLines(value), path])].join("\n"));
      }
      reportNotice("已選擇「" + api.folderName(path) + "」。");
    } catch (reason) {
      reportError(reason instanceof Error ? reason.message : "NativeApp 資料夾選擇失敗。");
    }
  }

  async function build(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busyStep || !connected) return;
    const folders = splitLines(sampleFolders);
    if (!folders.length || !modelId) {
      setError("請輸入至少一個樣本資料夾並選擇特徵模型。");
      return;
    }
    setWorking(true);
    setError("");
    setNotice("");
    setProgress("排入樣本集建立工作…");
    try {
      const created = await api.createFewshotSampleBankJob({
        sample_folders: folders,
        folder_grant_ids: api.folderGrantIds(folders),
        model_id: modelId,
        object_source: objectSource,
        class_names: splitLines(classNames.replaceAll(",", "\n")),
      });
      let job = await api.fewshotSampleBankJob(created.job_id);
      while (["queued", "running", "cancelling"].includes(job.state)) {
        setProgress(`${job.message}${job.total ? ` · ${job.percent.toFixed(0)}%` : ""}`);
        await pause(400);
        job = await api.fewshotSampleBankJob(created.job_id);
      }
      if (job.state !== "completed" || !job.result) {
        throw new Error(job.error?.message || job.message || "建立樣本集失敗。");
      }
      activateBank(job.result);
      setNotice("樣本集已儲存，可用樣本集 ID 重新讀回。");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "建立樣本集失敗。");
    } finally {
      setWorking(false);
      setProgress("");
    }
  }

  async function reloadBank(source: "saved" | "legacy" = "saved") {
    if (busyStep || !connected) return;
    const id = source === "legacy" ? legacyBankFolder.trim() : bankIdInput.trim();
    if (!id) {
      setError(source === "legacy" ? "請選擇舊版樣本集資料夾。" : "請輸入樣本集 ID。");
      return;
    }
    setWorking(true);
    setError("");
    setNotice("");
    try {
      const response = source === "legacy" ? await api.importFewshotSampleBank(id, api.folderGrantIds([id])[0] || undefined)
        : await api.getFewshotSampleBank(id);
      activateBank(response.sample_bank);
      modelChosenManually.current = true;
      setModelId(response.sample_bank.model_id);
      setObjectSource(response.sample_bank.object_source);
      setNotice(source === "legacy" ? "已匯入舊版樣本集並保存副本，原始樣本集未變更。" : "已從 LV_CACHE_DIR 重新讀回樣本集摘要。");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "無法讀回樣本集。");
    } finally {
      setWorking(false);
    }
  }

  async function scanTargets(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busyStep || !connected) return;
    const folders = splitLines(targetFolders);
    if (!bank || !folders.length) {
      setScanError("請先讀回樣本集並輸入至少一個目標資料夾。");
      return;
    }
    setScanWorking(true);
    setScanError("");
    setScanNotice("");
    setScanProgress("排入海掃工作…");
    try {
      const created = await api.createFewshotScanJob({
        sample_bank_id: bank.sample_bank_id,
        target_folders: folders,
        folder_grant_ids: api.folderGrantIds(folders),
        k: topK,
        min_proposal_conf: minProposalConfidence,
      });
      let job = await api.fewshotScanJob(created.job_id);
      while (["queued", "running", "cancelling"].includes(job.state)) {
        setScanProgress(`${job.message}${job.total ? ` · ${job.percent.toFixed(0)}%` : ""}`);
        await pause(400);
        job = await api.fewshotScanJob(created.job_id);
      }
      if (job.state !== "completed" || !job.result) {
        throw new Error(job.error?.message || job.message || "海掃失敗。");
      }
      setScan(job.result);
      const candidateIds = new Set(job.result.candidates.map((candidate) => candidate.item_id));
      setAccepted((current) => Object.fromEntries(Object.entries(current).filter(([itemId]) => candidateIds.has(itemId))));
      setClassOverrides((current) => Object.fromEntries(Object.entries(current).filter(([itemId]) => candidateIds.has(itemId))));
      setCandidateLimit(40);
      setScanNotice(`已評分 ${job.result.objects_scored} 個候選；請逐項確認建議類別與框後再採納。`);
    } catch (reason) {
      setScanError(reason instanceof Error ? reason.message : "海掃失敗。");
    } finally {
      setScanWorking(false);
      setScanProgress("");
    }
  }

  function isAccepted(candidate: FewshotCandidate) {
    return accepted[candidate.item_id] ?? true;
  }

  const eligibleCandidates = scan?.candidates.filter(
    (candidate) => candidate.similarity >= similarityThreshold,
  ) || [];
  const selectedCandidates = eligibleCandidates.filter(isAccepted);

  async function addCandidates() {
    if (busyStep || !connected || !bank || !scan || !selectedCandidates.length) return;
    setAdding(true);
    setAddError("");
    setScanNotice("");
    try {
      const result = await api.addFewshotCandidates({
        sample_bank_id: bank.sample_bank_id,
        scan_id: scan.scan_id,
        item_ids: selectedCandidates.map((candidate) => candidate.item_id),
        theta: similarityThreshold,
        class_overrides: Object.fromEntries(selectedCandidates.flatMap((candidate) => {
          const label = classOverrides[candidate.item_id];
          return label && label !== candidate.suggested_class ? [[candidate.item_id, label]] : [];
        })),
      });
      setBank(result.sample_bank);
      setScanNotice(`已加入 ${result.added} 個樣本，略過 ${result.skipped} 個。下次掃描會使用更新後的樣本集。`);
    } catch (reason) {
      setAddError(reason instanceof Error ? reason.message : "加入樣本集失敗。");
    } finally {
      setAdding(false);
    }
  }

  async function exportCandidates() {
    if (busyStep || !connected || !bank || !scan) return;
    const destination = exportDirectory.trim();
    setExporting(true);
    setExportError("");
    setExportNotice("");
    try {
      const result = await api.exportFewshotCandidates({
        sample_bank_id: bank.sample_bank_id,
        scan_id: scan.scan_id,
        accepted_item_ids: selectedCandidates.map((candidate) => candidate.item_id),
        theta: similarityThreshold,
        class_overrides: Object.fromEntries(selectedCandidates.flatMap((candidate) => {
          const label = classOverrides[candidate.item_id];
          return label && label !== candidate.suggested_class ? [[candidate.item_id, label]] : [];
        })),
        output_dir: destination || undefined,
        output_folder_grant_id: destination ? api.folderGrantIds([destination])[0] : undefined,
        copy_images: copyImages,
      });
      setExportNotice(
        `已匯出 ${result.objects} 個 YOLO 標註、CSV ${result.csv_rows} 列`
        + (copyImages ? `、影像 ${result.images_copied} 張` : "")
        + ` → ${result.out_dir}`,
      );
    } catch (reason) {
      setExportError(reason instanceof Error ? reason.message : "匯出失敗。請確認輸出資料夾安全且可寫入。");
    } finally {
      setExporting(false);
    }
  }

  function monitorLocation() {
    const folders = splitLines(targetFolders);
    const workspace = monitorDirectoryForRequest;
    if (!bank || !folders.length) {
      setMonitorError("請先建立樣本集並選擇目標資料夾。");
      return null;
    }
    return {
      sample_bank_id: bank.sample_bank_id,
      target_folders: folders,
      folder_grant_ids: api.folderGrantIds(folders),
      workspace_dir: workspace || undefined,
      workspace_folder_grant_id: workspace ? api.folderGrantIds([workspace])[0] : undefined,
    };
  }

  function showMonitor(status: FewshotMonitorStatus, location: NonNullable<ReturnType<typeof monitorLocation>>) {
    setMonitorWorkspaceId(status.monitor_workspace_id);
    setMonitorStatus(status);
    setMonitorK(status.k);
    setMonitorConfig(JSON.stringify([location.sample_bank_id, location.target_folders, location.workspace_dir || "", status.k]));
    setMonitorLabels({});
    setMonitorQueueLimit(30);
    return status.monitor_workspace_id;
  }

  async function initializeMonitor() {
    const location = monitorLocation();
    if (!location) return null;
    const status = await api.createFewshotMonitorWorkspace({ ...location, k: monitorK });
    return showMonitor(status, location);
  }

  async function openMonitor() {
    const location = monitorLocation();
    if (!location) return null;
    const { monitor } = await api.openFewshotMonitorWorkspace(location);
    return monitor ? showMonitor(monitor, location) : null;
  }

  async function initializeMonitorAction() {
    if (busyStep || !connected) return;
    setMonitorWorking(true);
    setMonitorError("");
    setMonitorNotice("");
    try {
      const workspaceId = await initializeMonitor();
      if (workspaceId) setMonitorNotice("監看工作區已初始化，可立即掃描或匯出設定。");
    } catch (reason) {
      setMonitorError(reason instanceof Error ? reason.message : "無法初始化監看工作區。");
    } finally {
      setMonitorWorking(false);
    }
  }

  async function runMonitorScan() {
    if (busyStep || !connected) return;
    setMonitorWorking(true);
    setMonitorError("");
    setMonitorNotice("");
    setMonitorProgress("正在讀取監看設定…");
    try {
      const workspaceId = monitorCurrent && monitorWorkspaceId ? monitorWorkspaceId : await openMonitor() ?? await initializeMonitor();
      if (!workspaceId) return;
      const created = await api.createFewshotMonitorScanJob(workspaceId);
      let job = await api.fewshotMonitorScanJob(created.job_id);
      while (["queued", "running", "cancelling"].includes(job.state)) {
        setMonitorProgress(`${job.message}${job.total ? ` · ${job.percent.toFixed(0)}%` : ""}`);
        await pause(400);
        job = await api.fewshotMonitorScanJob(created.job_id);
      }
      if (job.state !== "completed" || !job.result) {
        throw new Error(job.error?.message || job.message || "監看掃描失敗。");
      }
      const status = await api.fewshotMonitorStatus(workspaceId);
      setMonitorStatus(status);
      setMonitorNotice(`監看掃描完成 · 新增 ${job.result.new} 張 · 評分 ${job.result.objects_scored} 個 · 佇列 ${status.queue_len}`);
    } catch (reason) {
      setMonitorError(reason instanceof Error ? reason.message : "監看掃描失敗。");
    } finally {
      setMonitorWorking(false);
      setMonitorProgress("");
    }
  }

  async function labelMonitorItem(item: FewshotMonitorQueueItem, decision: "defect" | "skip") {
    if (busyStep || !connected || !monitorWorkspaceId || !monitorCurrent) return;
    setMonitorLabeling(true);
    setMonitorError("");
    try {
      const label = monitorLabels[item.item_id] || item.suggested_class;
      await api.labelFewshotMonitorItem(monitorWorkspaceId, {
        item_id: item.item_id,
        decision,
        label,
      });
      const status = await api.fewshotMonitorStatus(monitorWorkspaceId);
      setMonitorStatus(status);
      setMonitorNotice(decision === "defect"
        ? `已採納 ${label}；下次監看掃描會將此項移出待標佇列。`
        : "已略過；此項會保留在後續待標佇列。");
    } catch (reason) {
      setMonitorError(reason instanceof Error ? reason.message : "無法更新監看標記。");
    } finally {
      setMonitorLabeling(false);
    }
  }

  const stepLabels = {
    samples: t("Sample bank", "樣本集"),
    scan: t("Scan, review, and export", "掃描、確認與匯出"),
    monitor: t("Monitor", "監看"),
  };
  const bankSummary = bank && <div className="anomaly-model-status" data-testid="fewshot-bank-summary">
    <strong>目前使用的樣本集</strong>
    <span>{bank.sample_count} 個樣本 · {bank.object_source === "whole_image" ? "整張影像語義" : "YOLO 物件語義"} · {bank.model_id} · {bank.target_res}px</span>
    <span>特徵維度 D={bank.feature_dimension} · {Object.entries(bank.class_counts).map(([label, count]) => label + " " + count).join("、")}</span>
    <small>樣本集 ID {bank.sample_bank_id}</small>
    <span>{bank.training_head_ready
      ? "已達至少兩類、每類八個樣本，可到「瑕疵偵測」訓練分類頭。"
      : "分類頭樣本進度：" + Object.entries(bank.class_counts).map(([label, count]) => label + " " + count + "/8").join("、")
        + "。至少兩類各八個樣本才能訓練。"}</span>
  </div>;

  return (
    <main className="anomaly-workspace" aria-labelledby="fewshot-title" data-testid="fewshot-sample-workspace">
      <header className="anomaly-card">
        <h1 id="fewshot-title">以樣搜樣</h1>
        <p>用少量有標記的範例，在其他資料夾找出相似物件，再人工確認建議類別。</p>
        <div className="anomaly-workflow-steps" role="tablist" aria-label={t("Search by example steps", "以樣搜樣步驟")}
          onKeyDown={(event) => {
            const index = stepOrder.indexOf(step);
            const keyIndexes: Partial<Record<string, number>> = { ArrowLeft: (index + 2) % 3, ArrowRight: (index + 1) % 3, Home: 0, End: 2 };
            const next = keyIndexes[event.key];
            if (next === undefined) return;
            event.preventDefault();
            openStep(stepOrder[next]);
          }}>
          {stepOrder.map((item, index) => <button key={item} type="button" role="tab"
            id={"fewshot-step-" + item} data-testid={"fewshot-step-" + item}
            className="secondary-action" aria-selected={step === item} aria-current={step === item ? "step" : undefined}
            aria-controls={"fewshot-panel-" + item} tabIndex={step === item ? 0 : -1} onClick={() => setStep(item)}>
            {index + 1}. {stepLabels[item]}
          </button>)}
        </div>
        {busyStep && busyStep !== step && <p role="status">{stepLabels[busyStep]}正在處理。完成後即可繼續操作。</p>}
      </header>

      {step === "samples" && <section className="anomaly-card" role="tabpanel" tabIndex={0} id="fewshot-panel-samples" aria-labelledby="fewshot-step-samples">
        <h2 id="fewshot-sample-title" tabIndex={-1}>建立樣本集</h2>
        <form className="anomaly-build-form" onSubmit={(event) => void build(event)}>
          <LocalFolderListInput caption="樣本資料夾（每行一個本機路徑）" aria-label="以樣搜樣樣本資料夾" data-testid="fewshot-sample-folders"
            rows={3} placeholder="選擇資料夾，或貼上本機路徑" value={sampleFolders} disabled={working}
            onChangeValue={setSampleFolders} description="有標註框時選 YOLO 物件，否則可選整張影像。" />
          <button type="button" className="secondary-action anomaly-wide" disabled={working}
            onClick={() => void chooseFewshotFolder("sample")}>選擇樣本資料夾</button>
          <fieldset className="fewshot-source-field">
            <legend>樣本框來源</legend>
            <div className="anomaly-workflow-steps" role="group" aria-label="以樣搜樣樣本框來源" data-testid="fewshot-object-source">
              <button type="button" aria-pressed={objectSource === "yolo"} disabled={working}
                onClick={() => setObjectSource("yolo")}>物件(YOLO 框)</button>
              <button type="button" aria-pressed={objectSource === "whole_image"} disabled={working}
                onClick={() => setObjectSource("whole_image")}>整張影像</button>
            </div>
          </fieldset>
          <p className="fewshot-model-caption">特徵器：{availableModels.find((model) => model.model_id === modelId)?.name || modelId}。預設使用 DINOv2；已載入模型時會沿用同一特徵器，免先到「瑕疵偵測」建模。</p>
          <details className="fewshot-advanced-controls anomaly-wide">
            <summary>進階設定：特徵模型與類別名稱</summary>
            <div className="anomaly-build-form">
              <label>特徵模型
                <select aria-label="以樣搜樣特徵模型" data-testid="fewshot-model" value={modelId}
                  disabled={working || availableModels.length === 0}
                  onChange={(event) => { modelChosenManually.current = true; setModelId(event.target.value); }}>
                  {availableModels.map((model) => <option key={model.model_id} value={model.model_id}>{model.name}</option>)}
                </select>
              </label>
              <label>類別名稱（選填，逗號或換行分隔）
                <input aria-label="以樣搜樣類別名稱" data-testid="fewshot-class-names" value={classNames}
                  disabled={working || objectSource === "whole_image"}
                  onChange={(event) => setClassNames(event.target.value)} />
              </label>
            </div>
          </details>
          <button type="submit" className="run-button anomaly-wide" data-testid="fewshot-build-bank"
            disabled={!!busyStep || !connected || !modelId || !splitLines(sampleFolders).length}>
            {working ? "正在處理…" : "建立樣本集"}
          </button>
        </form>
        {progress && <div className="anomaly-progress" role="status" data-testid="fewshot-progress">{progress}</div>}
        {error && <div className="coverage-error" role="alert" data-testid="fewshot-error">{error}</div>}
        {notice && <div className="coverage-notice" role="status" data-testid="fewshot-notice">{notice}</div>}
        <details className="fewshot-advanced-controls">
          <summary>讀回或匯入已保存樣本集</summary>
          <h2 id="fewshot-reopen-title">讀回已保存樣本集</h2>
          <p>輸入先前儲存的樣本集 ID，即可在這台電腦繼續使用。</p>
          <div className="anomaly-persist-controls">
            <label>樣本集 ID
              <input aria-label="已保存樣本集 ID" data-testid="fewshot-bank-id" value={bankIdInput}
                disabled={working} onChange={(event) => setBankIdInput(event.target.value)} />
            </label>
            <button type="button" className="secondary-action" data-testid="fewshot-reload-bank"
              disabled={!!busyStep || !connected || !bankIdInput.trim()} onClick={() => void reloadBank()}>
              從本機讀回
            </button>
          </div>
          <h3>匯入舊版樣本集</h3>
          <div className="anomaly-persist-controls">
            <label>舊版樣本集資料夾<LocalFolderInput value={legacyBankFolder} disabled={working} onChangeValue={setLegacyBankFolder} /></label>
            <button type="button" className="secondary-action" disabled={working} onClick={() => void chooseFewshotFolder("legacy")}>選擇舊版樣本集資料夾</button>
            <button type="button" className="run-button" disabled={!!busyStep || !connected || !legacyBankFolder.trim()} onClick={() => void reloadBank("legacy")}>匯入樣本集</button>
          </div>
        </details>
        {bank ? <>
          {bankSummary}
          <button type="button" className="secondary-action" onClick={() => openStep("scan")}>前往掃描</button>
        </> : <p role="status">尚未建立樣本集。</p>}
      </section>}

      {step === "scan" && <section className="anomaly-card" role="tabpanel" tabIndex={0} id="fewshot-panel-scan" aria-labelledby="fewshot-step-scan" data-testid="fewshot-scan-workspace">
        <h2 id="fewshot-scan-title" tabIndex={-1}>掃描候選、確認與匯出</h2>
        {!bank ? <>
          <p role="status">請先建立、讀回或匯入樣本集。</p>
          <button type="button" className="secondary-action" onClick={() => openStep("samples")}>前往樣本集</button>
        </> : <>
        {bankSummary}
        <p>候選預設全部勾選。取消勾選即可略過物件。</p>
        <form className="anomaly-build-form" onSubmit={(event) => void scanTargets(event)}>
          <LocalFolderListInput caption="目標資料夾（每行一個本機路徑）" aria-label="以樣搜樣目標資料夾" data-testid="fewshot-target-folders"
            rows={3} placeholder="選擇資料夾，或貼上本機路徑" value={targetFolders} disabled={scanWorking || adding || exporting}
            onChangeValue={setTargetFolders} />
          <button type="button" className="secondary-action anomaly-wide" disabled={scanWorking || adding || exporting}
            onClick={() => void chooseFewshotFolder("scan")}>選擇目標資料夾</button>
          <label>粗框信心預篩（低於此值的粗框略過；0＝不篩）
            <input aria-label="以樣搜樣粗框信心" data-testid="fewshot-min-confidence" type="range" min={0} max={1} step={0.05}
              value={minProposalConfidence} disabled={scanWorking || adding || exporting}
              onChange={(event) => setMinProposalConfidence(Number(event.target.value))} />
            <output>{minProposalConfidence.toFixed(2)}</output>
          </label>
          <label>相似度門檻（佇列只留大於等於此值）
            <input aria-label="以樣搜樣相似度門檻" data-testid="fewshot-theta" type="range" min={0} max={1} step={0.05}
              value={similarityThreshold} disabled={scanWorking || adding || exporting}
              onChange={(event) => setSimilarityThreshold(Number(event.target.value))} />
            <output>{similarityThreshold.toFixed(2)}</output>
          </label>
          <label>取前幾個
            <input aria-label="以樣搜樣前 K 個" data-testid="fewshot-top-k" type="range" min={10} max={500} step={10}
              value={topK} disabled={scanWorking || adding || exporting} onChange={(event) => setTopK(Number(event.target.value))} />
            <output>{topK}</output>
          </label>
          <button type="submit" className="run-button anomaly-wide" data-testid="fewshot-scan"
            disabled={!!busyStep || !connected || !splitLines(targetFolders).length}>
            {scanWorking ? "正在海掃…" : "海掃目標資料夾"}
          </button>
        </form>
        {scanProgress && <div className="anomaly-progress" role="status" data-testid="fewshot-scan-progress">{scanProgress}</div>}
        {scanError && <div className="coverage-error" role="alert" data-testid="fewshot-scan-error">{scanError}</div>}
        {addError && <div className="coverage-error" role="alert" data-testid="fewshot-add-error">{addError}</div>}
        {exportError && <div className="coverage-error" role="alert" data-testid="fewshot-export-error">{exportError}</div>}
        {scanNotice && <div className="coverage-notice" role="status" data-testid="fewshot-scan-notice">{scanNotice}</div>}
        {exportNotice && <div className="coverage-notice" role="status" data-testid="fewshot-export-notice">{exportNotice}</div>}
        {scan && <>
          <div className="anomaly-model-status" data-testid="fewshot-scan-summary">
            <strong>{scan.done ? "以樣搜樣掃描完成" : "以樣搜樣掃描未完成"}</strong>
            <span>候選 {scan.candidate_count} · 已評分 {scan.objects_scored} 個 · 相似度 ≥ {similarityThreshold.toFixed(2)} 顯示 {eligibleCandidates.length} 個</span>
            <small>{t("Scan", "掃描編號")} {scan.scan_id} · {t("Sample bank", "樣本集")} {scan.sample_bank_id}</small>
          </div>
          <div className="anomaly-review-actions" aria-label="以樣搜樣匯出" data-testid="fewshot-export-workspace">
            <label>YOLO＋CSV 輸出資料夾
              <LocalFolderInput aria-label="以樣搜樣輸出資料夾" data-testid="fewshot-export-directory" value={exportDirectory}
                placeholder="預設使用應用程式快取" disabled={exporting || scanWorking || adding}
                onChangeValue={setExportDirectory} />
            </label>
            <button type="button" className="secondary-action" disabled={exporting || scanWorking || adding}
              onClick={() => void chooseFewshotFolder("export")}>選擇輸出資料夾</button>
            <label className="anomaly-curation-choice">
              <input type="checkbox" data-testid="fewshot-export-copy-images" checked={copyImages}
                disabled={exporting || scanWorking || adding}
                onChange={(event) => setCopyImages(event.target.checked)} />
              一併複製影像，輸出成可直接訓練的 YOLO 資料集
            </label>
            <button type="button" className="run-button" data-testid="fewshot-export"
              disabled={!!busyStep || !connected}
              onClick={() => void exportCandidates()}>
              {exporting ? "正在輸出…" : "匯出 YOLO＋CSV"}
            </button>
          </div>
          {eligibleCandidates.length > 0 && <>
            <div className="fewshot-candidate-grid" data-testid="fewshot-candidate-list">
              {eligibleCandidates.slice(0, candidateLimit).map((candidate) => {
                const preview = api.fewshotCandidatePreviewUrl(scan.scan_id, candidate.index);
                return <article className="fewshot-candidate-tile" key={candidate.item_id} data-testid="fewshot-candidate"
                  data-item-id={candidate.item_id}>
                  <img className="fewshot-candidate-preview" src={preview} alt={`${candidate.filename} 候選框預覽`}
                    loading="lazy" data-testid="fewshot-candidate-preview" />
                  <label className="fewshot-candidate-decision">
                    <input type="checkbox" aria-label={`採納 ${candidate.filename} ${candidate.suggested_class}`}
                      checked={isAccepted(candidate)} disabled={adding || exporting}
                      onChange={(event) => setAccepted((current) => ({ ...current, [candidate.item_id]: event.target.checked }))} />
                    <span>採納 · {candidate.suggested_class} {candidate.similarity.toFixed(2)}</span>
                  </label>
                </article>;
              })}
            </div>
            <div className="anomaly-review-actions">
              <span>已勾選 {selectedCandidates.length} 個候選</span>
              <button type="button" className="run-button" data-testid="fewshot-add-selected"
                disabled={!!busyStep || !connected || !selectedCandidates.length}
                onClick={() => void addCandidates()}>
                {adding ? "正在重新擷取特徵…" : `把已採納的加入樣本集 (${selectedCandidates.length})`}
              </button>
            </div>
            {candidateLimit < eligibleCandidates.length && <details className="fewshot-more-candidates">
              <summary>其他候選（尚有 {eligibleCandidates.length - candidateLimit} 個）</summary>
              <button type="button" className="secondary-action" data-testid="fewshot-load-more"
                onClick={() => setCandidateLimit((current) => Math.min(current + 40, eligibleCandidates.length))}>
                顯示接下來 40 個候選
              </button>
            </details>}
          </>}
          {eligibleCandidates.length === 0 && <p data-testid="fewshot-no-hits">沒有候選達門檻；可調低相似度或增加樣本。</p>}
        </>}
        </>}
      </section>}

      {step === "monitor" && <section className="anomaly-card" role="tabpanel" tabIndex={0} id="fewshot-panel-monitor" aria-labelledby="fewshot-step-monitor" data-testid="fewshot-monitor-workspace">
        <h2 id="fewshot-monitor-title" tabIndex={-1}>監看新影像</h2>
        {!bank ? <>
          <p role="status">請先建立、讀回或匯入樣本集。</p>
          <button type="button" className="secondary-action" onClick={() => openStep("samples")}>前往樣本集</button>
        </> : !splitLines(targetFolders).length ? <>
          <p role="status">請先在「掃描、確認與匯出」選擇目標資料夾。</p>
          <button type="button" className="secondary-action" onClick={() => openStep("scan")}>前往選擇目標資料夾</button>
        </> : <>
        <p>以目前樣本集搜尋目標資料夾的新影像。監看設定和待確認項目會儲存在工作區。</p>
        <div className="anomaly-build-form">
          <label className="anomaly-wide">監看工作區（設定、佇列與人工標記儲存位置）
          <LocalFolderInput aria-label="以樣搜樣監看工作區" data-testid="fewshot-monitor-directory" value={monitorDirectory}
              placeholder="預設使用應用程式快取" disabled={!!busyStep} onChangeValue={(value) => {
                setMonitorDirectory(value);
                setMonitorDirectoryIsDefault(false);
              }} />
          </label>
          {window.cimHost?.chooseFile && <button type="button" className="secondary-action" disabled={!!busyStep}
            onClick={() => void chooseFewshotFolder("monitor")}>選擇監看工作區資料夾</button>}
          <label>每次最多保留的待確認項目數 · {monitorK}
            <input className="fewshot-monitor-top-k-slider" aria-label="以樣搜樣監看前 K 個" data-testid="fewshot-monitor-top-k" type="range" min={10} max={500} step={10}
              value={monitorK} disabled={!!busyStep}
              onChange={(event) => setMonitorK(Number(event.target.value))} />
          </label>
          <div className="anomaly-review-actions anomaly-wide">
            <button type="button" className="secondary-action" data-testid="fewshot-monitor-init"
              disabled={!!busyStep || !connected}
              onClick={() => void initializeMonitorAction()}>
              初始化監看
            </button>
            <button type="button" className="run-button" data-testid="fewshot-monitor-scan"
              disabled={!!busyStep || !connected}
              onClick={() => void runMonitorScan()}>
              {monitorWorking ? "正在監看掃描…" : "立即掃描一次"}
            </button>
            {monitorWorkspaceId && monitorCurrent ? <a className="secondary-action" data-testid="fewshot-monitor-export-profile"
              href={api.fewshotMonitorProfileUrl(monitorWorkspaceId)} download>
              匯出監看設定（profile.yaml）
            </a> : <button type="button" className="secondary-action" data-testid="fewshot-monitor-export-profile" disabled>
              匯出監看設定（profile.yaml）
            </button>}
          </div>
        </div>
        {monitorProgress && <div className="anomaly-progress" role="status" data-testid="fewshot-monitor-progress">{monitorProgress}</div>}
        {monitorError && <div className="coverage-error" role="alert" data-testid="fewshot-monitor-error">{monitorError}</div>}
        {monitorNotice && monitorCurrent && <div className="coverage-notice" role="status" data-testid="fewshot-monitor-notice">{monitorNotice}</div>}
        {!monitorCurrent && !monitorWorking && !monitorError && <p role="status">尚未初始化監看；可初始化後立即掃描，或直接立即掃描以自動初始化。</p>}
        {monitorWorking && !monitorStatus && <p role="status">正在讀取既有監看狀態…</p>}
        {monitorStatus && monitorCurrent && <>
          <div className="anomaly-model-status" data-testid="fewshot-monitor-summary">
            <strong>{monitorStatus.last_run ? "監看掃描已執行" : "監看已初始化，尚未執行"}</strong>
            <span>待確認 {monitorStatus.queue_len} 項
              {monitorStatus.last_run ? ` · 上次新增 ${monitorStatus.last_run.new || 0} 張 · 評分 ${monitorStatus.last_run.objects_scored || 0} 個` : ""}</span>
            {monitorStatus.last_run?.run_id && <small>掃描編號 {monitorStatus.last_run.run_id}</small>}
          </div>
          {monitorStatus.items.length > 0 && <div className="anomaly-object-list" data-testid="fewshot-monitor-queue">
            {monitorStatus.items.slice(0, monitorQueueLimit).map((item) => (
              <article className="anomaly-object" key={`${item.item_id}:${item.index}`} data-testid="fewshot-monitor-queue-item">
                <img className="anomaly-object-preview" src={api.fewshotMonitorPreviewUrl(monitorStatus.monitor_workspace_id, item.index)}
                  alt={`${item.filename} 監看佇列預覽`} loading="lazy" data-testid="fewshot-monitor-preview" />
                <div className="anomaly-object-details">
                  <strong>{item.filename} · 物件 {item.obj_index + 1}</strong>
                  <span>建議 {item.suggested_class} · 相似度 {item.similarity.toFixed(2)}</span>
                  <span>人工狀態：{item.human_decision === "defect"
                    ? `已採納 ${item.human_label}`
                    : item.human_decision === "skip" ? "已略過（下輪仍保留）" : "待確認"}</span>
                  <label>確認類別
                    <select aria-label={`監看候選類別 ${item.filename}`}
                      value={monitorLabels[item.item_id] || item.human_label || item.suggested_class}
                      disabled={!!busyStep}
                      onChange={(event) => setMonitorLabels((current) => ({ ...current, [item.item_id]: event.target.value }))}>
                      {Object.keys(bank?.class_counts || {}).map((label) => <option key={label} value={label}>{label}</option>)}
                    </select>
                  </label>
                  <div className="anomaly-review-actions">
                    <button type="button" className="run-button" data-testid={`fewshot-monitor-accept-${item.index}`}
                      disabled={!!busyStep || !connected}
                      onClick={() => void labelMonitorItem(item, "defect")}>採納</button>
                    <button type="button" className="secondary-action" data-testid={`fewshot-monitor-skip-${item.index}`}
                      disabled={!!busyStep || !connected}
                      onClick={() => void labelMonitorItem(item, "skip")}>略過</button>
                  </div>
                </div>
              </article>
            ))}
            {monitorQueueLimit < monitorStatus.items.length && <button type="button" className="secondary-action"
              data-testid="fewshot-monitor-load-more"
              onClick={() => setMonitorQueueLimit((current) => Math.min(current + 30, monitorStatus.items.length))}>
              載入更多待標項目（+30）
            </button>}
          </div>}
          {monitorStatus.queue_len === 0 && <p data-testid="fewshot-monitor-empty">目前沒有待確認項目。</p>}
        </>}
        </>}
      </section>}

    </main>
  );
}

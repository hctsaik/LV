import { lazy, Suspense, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { api, type AnomalyModel, type AnomalyObject, type AnomalyObjectFilters, type AnomalyPrelabelPreview, type AnomalyRun, type ModelOption } from "./api";
import AnomalySelectionWorkspace from "./AnomalySelectionWorkspace";
import AnomalyInteractiveSampling from "./AnomalyInteractiveSampling";
import AnomalyPatchPredictions from "./AnomalyPatchPredictions";
import AnomalyObjectExplanation from "./AnomalyObjectExplanation";
import { LocalFolderInput, LocalFolderListInput } from "./AnomalyFolderFields";
import { useUiLanguage } from "./UiLanguage";
import AvailableImage from "./AvailableImage";

const AnomalyScoreCharts = lazy(() => import("./AnomalyScoreCharts"));
const AnomalyTrainingScatter = lazy(() => import("./AnomalyScoreCharts").then(({ AnomalyTrainingScatter }) => ({ default: AnomalyTrainingScatter })));

type Props = {
  active: boolean;
  models: ModelOption[];
  connected: boolean;
  curationCount: number | null;
  onCurationCountChange: (count: number) => void;
  onOpenPatchPredictions?: (predictionFolder: string, scoredFolders: string[]) => void;
};
type ObjectSource = "yolo" | "whole_image";

function splitLines(value: string) {
  return value.split(/\r?\n/).map((item) => item.trim()).filter(Boolean);
}

function pause(ms: number) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

export default function AnomalyBankWorkspace({ active, models, connected, curationCount, onCurationCountChange, onOpenPatchPredictions }: Props) {
  const { t } = useUiLanguage();
  const [step, setStep] = useState<"build" | "apply" | "sample">("build");
  const [settingsOpen, setSettingsOpen] = useState(true);
  const [foldersText, setFoldersText] = useState("");
  const [modelId, setModelId] = useState("");
  const [scoreMode, setScoreMode] = useState<"patch" | "object">("patch");
  const [buildMode, setBuildMode] = useState<"two_stage" | "one_stage">("two_stage");
  const [targetRes, setTargetRes] = useState(224);
  const [sampleN, setSampleN] = useState(64);
  const [semantic, setSemantic] = useState<"object" | "defect">("object");
  const [nMin, setNMin] = useState(8);
  const [objectSource, setObjectSource] = useState<ObjectSource>("yolo");
  const [classNames, setClassNames] = useState("");
  const [classFile, setClassFile] = useState<{ name: string; names: string[] } | null>(null);
  const [offerWholeImage, setOfferWholeImage] = useState(false);
  const [savedModels, setSavedModels] = useState<AnomalyModel[]>([]);
  const [selectedSavedId, setSelectedSavedId] = useState("");
  const [legacyModelFolder, setLegacyModelFolder] = useState("");
  const [modelExportFolder, setModelExportFolder] = useState("");
  const [activeModel, setActiveModel] = useState<AnomalyModel | null>(null);
  const [trainingReviewOpen, setTrainingReviewOpen] = useState(false);
  const [trainingMarks, setTrainingMarks] = useState<{ modelId: string; verdicts: Record<string, "good" | "bad"> } | null>(null);
  const [working, setWorking] = useState(false);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [targetFoldersText, setTargetFoldersText] = useState("");
  const [contamination, setContamination] = useState(0.05);
  const [scoreWorking, setScoreWorking] = useState(false);
  const [run, setRun] = useState<AnomalyRun | null>(null);
  const [scoredFolders, setScoredFolders] = useState<string[]>([]);
  const [objects, setObjects] = useState<AnomalyObject[]>([]);
  const [objectOffset, setObjectOffset] = useState(0);
  const [objectTotal, setObjectTotal] = useState(0);
  const [filterVerdict, setFilterVerdict] = useState<"" | "good" | "bad">("");
  const [filterClasses, setFilterClasses] = useState<string[]>([]);
  const [filterMin, setFilterMin] = useState("");
  const [filterMax, setFilterMax] = useState("");
  const [rankJump, setRankJump] = useState("");
  const [appliedFilters, setAppliedFilters] = useState<AnomalyObjectFilters>({});
  const objectRequest = useRef(0);
  const objectFilterTimer = useRef<number | null>(null);
  const [draftConfirmed, setDraftConfirmed] = useState<Record<string, "good" | "bad" | "">>({});
  const [heatmapIndex, setHeatmapIndex] = useState<number | null>(null);
  const [heatmapDownloadError, setHeatmapDownloadError] = useState("");
  const [selectedCuration, setSelectedCuration] = useState<Set<number>>(() => new Set());
  const [semanticHintFolders, setSemanticHintFolders] = useState("");
  const [curationWorking, setCurationWorking] = useState(false);
  const [anomalyCurationCount, setAnomalyCurationCount] = useState(0);
  const [prelabelMinConf, setPrelabelMinConf] = useState(0.5);
  const [prelabelClasses, setPrelabelClasses] = useState<string[]>([]);
  const [prelabelOutputDir, setPrelabelOutputDir] = useState("");
  const [prelabelPreview, setPrelabelPreview] = useState<AnomalyPrelabelPreview | null>(null);
  const [prelabelOffset, setPrelabelOffset] = useState(0);
  const [prelabelWorking, setPrelabelWorking] = useState(false);
  const [prelabelOpen, setPrelabelOpen] = useState(false);
  const prelabelRequest = useRef(0);
  const previousTargetFolders = useRef("");

  const availableModels = useMemo(() => models.filter((item) => item.available), [models]);
  const anomalyModels = useMemo(() => {
    const dinoModels = availableModels.filter((item) => item.model_id.startsWith("dinov2"));
    return dinoModels.length ? dinoModels : availableModels;
  }, [availableModels]);
  const trainingVerdicts = trainingMarks?.modelId === activeModel?.model_id && trainingMarks
    ? trainingMarks.verdicts : activeModel?.training_confirmed ?? {};
  const trainingMarkedGood = Object.values(trainingVerdicts).filter((verdict) => verdict === "good").length;
  const trainingMarkedBad = Object.keys(trainingVerdicts).length - trainingMarkedGood;
  const chosenClassNames = classFile?.names ?? classNames.split(/[\n,，]/).map((name) => name.trim()).filter(Boolean);

  useEffect(() => {
    if (active) setSettingsOpen(true);
  }, [active]);

  useEffect(() => {
    const signature = JSON.stringify(splitLines(targetFoldersText));
    if (previousTargetFolders.current === signature) return;
    previousTargetFolders.current = signature;
    if (objectFilterTimer.current !== null) window.clearTimeout(objectFilterTimer.current);
    objectFilterTimer.current = null;
    objectRequest.current += 1;
    setDraftConfirmed({});
    setFilterVerdict("");
    setFilterClasses([]);
    setFilterMin("");
    setFilterMax("");
    setAppliedFilters({});
    setHeatmapIndex(null);
  }, [targetFoldersText]);

  useEffect(() => () => {
    if (objectFilterTimer.current !== null) window.clearTimeout(objectFilterTimer.current);
  }, []);

  async function chooseClassesFile(file: File) {
    const invalid = t("Choose a classes.txt file with at least one name.", "請選擇至少包含一個類別名稱的 classes.txt。");
    try {
      const names = splitLines(await file.text());
      if (!names.length) throw new Error(invalid);
      setClassFile({ name: file.name, names });
      setError("");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not read classes.txt.", "無法讀取 classes.txt。"));
    }
  }

  async function chooseAnomalyFolder(target: "training" | "score" | "prelabel" | "legacy" | "export-model") {
    setError("");
    setNotice("");
    if (!window.cimHost?.chooseFile) {
      setNotice("目前無法開啟本機資料夾選擇視窗。可在欄位輸入資料夾路徑。");
      return;
    }
    try {
      const chosen = await api.chooseNativeFolders();
      if (!chosen.length) return;
      if (chosen.length !== 1) throw new Error("請一次選擇一個本機資料夾。");
      const path = chosen[0];
      if (target === "prelabel") {
        setPrelabelOutputDir(path);
      } else if (target === "legacy") {
        setLegacyModelFolder(path);
      } else if (target === "export-model") {
        setModelExportFolder(path);
      } else {
        const update = target === "training" ? setFoldersText : setTargetFoldersText;
        update((value) => [...new Set([...splitLines(value), path])].join("\n"));
        if (target === "training") setOfferWholeImage(false);
      }
      setNotice(`已選擇「${api.folderName(path)}」。`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "NativeApp 資料夾選擇失敗。");
    }
  }

  async function refreshModels() {
    const response = await api.anomalyModels();
    setSavedModels(response.items);
    setSelectedSavedId((current) => current || response.items[0]?.model_id || "");
    const current = response.items.find((item) => item.active);
    if (current) setActiveModel((previous) => previous
      ? response.items.find((item) => item.model_id === previous.model_id) ?? previous
      : current);
  }

  useEffect(() => {
    if (anomalyModels.some((model) => model.model_id === modelId)) return;
    const preferred = anomalyModels.find((model) => model.model_id === "dinov2_vits14") || anomalyModels[0];
    if (modelId !== (preferred?.model_id ?? "")) setModelId(preferred?.model_id ?? "");
  }, [anomalyModels, modelId]);

  useEffect(() => {
    void refreshModels().catch((reason: unknown) => {
      setError(reason instanceof Error ? reason.message : "無法讀取已儲存的模型。");
    });
  }, []);

  useEffect(() => {
    if (!connected || step !== "apply" || !run) return;
    let current = true;
    void api.anomalyCurationItems().then(({ total }) => {
      if (current) setAnomalyCurationCount(total);
    }).catch((reason: unknown) => {
      if (current) setError(reason instanceof Error ? reason.message : t("Could not read the curation list.", "無法讀取策展清單。"));
    });
    return () => { current = false; };
  }, [connected, curationCount, run, step, t]);

  async function build(source: ObjectSource) {
    const folders = splitLines(foldersText);
    if (!folders.length || !modelId) {
      setError("請輸入至少一個訓練資料夾並選擇模型。");
      return;
    }
    setWorking(true);
    setOfferWholeImage(false);
    setError("");
    setNotice("");
    setProgress("排入建模工作…");
    try {
      if (run && Object.keys(draftConfirmed).length) await api.preserveAnomalyReviewDraft(run.run_id, run.revision, draftConfirmed);
      const created = await api.createAnomalyModelJob({
        train_folders: folders,
        folder_grant_ids: api.folderGrantIds(folders),
        model_id: modelId,
        score_mode: scoreMode,
        mode: buildMode,
        target_res: targetRes,
        sample_n: sampleN,
        label_semantic: source === "yolo" ? semantic : "object",
        n_min: nMin,
        object_source: source,
        class_names: source === "yolo" ? chosenClassNames : [],
        ...(activeModel?.training_available && activeModel.meta.object_source === source && (trainingMarkedGood || trainingMarkedBad) ? {
          training_model_id: activeModel.model_id,
          confirmed: trainingVerdicts,
        } : {}),
      });
      let job = await api.anomalyJob(created.job_id);
      while (job.state === "queued" || job.state === "running" || job.state === "cancelling") {
        const message = job.message === "Preparing anomaly model" ? "正在準備建模…" : job.message;
        setProgress(`${message}${job.total ? ` · ${job.percent.toFixed(0)}%` : ""}`);
        await pause(500);
        job = await api.anomalyJob(created.job_id);
      }
      if (job.state !== "completed" || !job.result) {
        setOfferWholeImage(source === "yolo" && job.error?.code === "ANOMALY_MISSING_YOLO");
        throw new Error(job.error?.message || job.message || "無法建立模型。");
      }
      setActiveModel(job.result);
      setSemanticHintFolders(foldersText);
      setRun(null);
      setObjects([]);
      setPrelabelPreview(null);
      setPrelabelClasses(job.result.summary.eligible_classes);
      setDraftConfirmed({});
      setSelectedCuration(new Set());
      setNotice("模型已建立。儲存模型後，下次開啟應用程式可直接載入。");
      await refreshModels();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "無法建立模型。");
    } finally {
      setWorking(false);
      setProgress("");
    }
  }

  async function save() {
    if (!activeModel) return;
    setWorking(true);
    setError("");
    setNotice("");
    try {
      const result = await api.saveAnomalyModel(activeModel.model_id);
      setActiveModel(result.model);
      setNotice(result.model.default_model_location
        ? `模型及人工標記已儲存，並關聯至訓練資料夾（${result.model.default_model_location}）。`
        : result.model.default_location_unavailable
          ? "模型已儲存至模型清單，但無法更新資料集暫存位置；請從清單載入。"
          : "模型及人工標記已儲存，可在下次開啟時載入。");
      await refreshModels();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "無法儲存模型。");
    } finally {
      setWorking(false);
    }
  }

  async function exportModel() {
    const folder = modelExportFolder.trim();
    if (!activeModel || !folder) return;
    setWorking(true); setError(""); setNotice("");
    try {
      const result = await api.exportAnomalyModel(activeModel.model_id, folder, api.folderGrantIds([folder])[0]);
      setNotice(t(`Created the model package in ${result.folder_name}.`, `已建立模型套件資料夾 ${result.folder_name}。`));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Unable to export the model.", "無法匯出模型。"));
    } finally { setWorking(false); }
  }

  async function load(source: "saved" | "legacy" | "dataset" = "saved") {
    const folder = source === "dataset" ? splitLines(foldersText)[0] || "" : legacyModelFolder.trim();
    if (source === "saved" ? !selectedSavedId : !folder) return;
    setWorking(true);
    setError("");
    setNotice("");
    try {
      if (run && Object.keys(draftConfirmed).length) await api.preserveAnomalyReviewDraft(run.run_id, run.revision, draftConfirmed);
      const result = source === "saved" ? await api.loadAnomalyModel(selectedSavedId)
        : source === "dataset" ? await api.loadDatasetAnomalyModel(folder, api.folderGrantIds([folder])[0])
        : await api.importAnomalyModel(folder, api.folderGrantIds([folder])[0] || undefined);
      setActiveModel(result.model);
      setSelectedSavedId(result.model.model_id);
      setRun(null);
      setObjects([]);
      setPrelabelPreview(null);
      setPrelabelClasses(result.model.summary.eligible_classes);
      setDraftConfirmed({});
      setSelectedCuration(new Set());
      setNotice(source === "dataset" ? "已載入此訓練資料夾對應的模型。" : source === "legacy" ? "已匯入舊版模型並將副本保存在 LV_CACHE_DIR。原始模型資料夾未變更。"
        : "已從 LV_CACHE_DIR 載入模型；建模時的模型、解析度、分數依據與語義已鎖定。");
      await refreshModels();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "無法載入模型。");
    } finally {
      setWorking(false);
    }
  }

  function draftObjectFilters(overrides: Partial<AnomalyObjectFilters> = {}): AnomalyObjectFilters {
    return {
      verdict: filterVerdict || undefined,
      class_labels: filterClasses.length ? filterClasses : undefined,
      score_min: filterMin === "" ? undefined : Number(filterMin),
      score_max: filterMax === "" ? undefined : Number(filterMax),
      ...overrides,
    };
  }

  function scheduleObjectFilters(filters: AnomalyObjectFilters) {
    if (!run) return;
    objectRequest.current += 1;
    setObjectOffset(0);
    setRankJump("");
    if (objectFilterTimer.current !== null) window.clearTimeout(objectFilterTimer.current);
    const runId = run.run_id;
    objectFilterTimer.current = window.setTimeout(() => {
      objectFilterTimer.current = null;
      setAppliedFilters(filters);
      void loadObjects(0, runId, filters).catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "讀取評分清單失敗。"));
    }, 180);
  }

  async function loadObjects(nextOffset = 0, runId = run?.run_id, filters = appliedFilters) {
    if (!runId) return;
    const request = ++objectRequest.current;
    const page = await api.anomalyRunObjects(runId, { offset: nextOffset, limit: 40, ...filters });
    if (objectRequest.current !== request) return;
    setObjects(page.items);
    setObjectOffset(page.offset);
    setObjectTotal(page.total);
    setAppliedFilters(filters);
  }

  async function scoreTargets(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!activeModel) return;
    const folders = splitLines(targetFoldersText);
    if (!folders.length) {
      setError("請輸入至少一個目標資料夾。");
      return;
    }
    setScoreWorking(true);
    setError("");
    setNotice("");
    setProgress("排入套用工作…");
    let receivedResult = false;
    try {
      const created = await api.createAnomalyScoreJob({
        model_id: activeModel.model_id,
        target_folders: folders,
        folder_grant_ids: api.folderGrantIds(folders),
        contamination,
        class_names: activeModel.meta.object_source === "yolo" ? chosenClassNames : [],
        previous_run_id: run?.run_id,
        confirmed: draftConfirmed,
      });
      let job = await api.anomalyScoreJob(created.job_id);
      while (job.state === "queued" || job.state === "running" || job.state === "cancelling") {
        setProgress(`${job.message}${job.total ? ` · ${job.percent.toFixed(0)}%` : ""}`);
        await pause(500);
        job = await api.anomalyScoreJob(created.job_id);
      }
      if (job.state !== "completed" || !job.result) {
        throw new Error(job.error?.message || job.message || "套用瑕疵偵測模型失敗。");
      }
      receivedResult = true;
      if (objectFilterTimer.current !== null) window.clearTimeout(objectFilterTimer.current);
      objectFilterTimer.current = null;
      objectRequest.current += 1;
      setSettingsOpen(false);
      setRun(job.result);
      setObjects([]);
      setFilterVerdict("");
      setFilterClasses([]);
      setFilterMin("");
      setFilterMax("");
      setAppliedFilters({});
      setSelectedCuration(new Set());
      setScoredFolders(folders);
      setPrelabelClasses(activeModel.summary.eligible_classes);
      setPrelabelPreview(null);
      setDraftConfirmed({});
      setHeatmapIndex(null);
      await loadObjects(0, job.result.run_id, {});
      setNotice("已完成目標資料夾評分。可在下方確認標籤，或前往挑樣送標註。");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "套用瑕疵偵測模型失敗。");
      if (run && !receivedResult) {
        setNotice(t("Showing the last completed scoring result.", "目前仍顯示上一次完成的評分結果。"));
      }
    } finally {
      setScoreWorking(false);
      setProgress("");
    }
  }

  async function reapply() {
    if (!run) return;
    setWorking(true);
    setError("");
    setNotice("");
    try {
      const updated = await api.reapplyAnomalyRun(run.run_id, {
        expected_revision: run.revision,
        contamination,
        confirmed: draftConfirmed,
      });
      setRun(updated);
      setPrelabelPreview(null);
      setDraftConfirmed({});
      setSelectedCuration(new Set());
      await loadObjects(0, updated.run_id);
      setNotice("已依人工確認的標籤與預估異常比例重算門檻和排序。");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "重算瑕疵標籤失敗。");
    } finally {
      setWorking(false);
    }
  }

  async function stageReviewSeeds(clear: boolean) {
    if (!run) return;
    setWorking(true); setError(""); setNotice("");
    try {
      const seeds = await api.anomalyReviewSeeds(run.run_id, run.revision);
      if (clear) {
        setDraftConfirmed(Object.fromEntries(seeds.confirmed.map((index) => [String(index), "" as const])));
        setNotice(t("Cleared the draft marks. Apply the review to remove previously saved marks.", "已清除草稿標記。套用標註後即可移除先前保存的標記。"));
      } else {
        setDraftConfirmed((current) => ({ ...current, ...Object.fromEntries(seeds.lowest.map((index) => [String(index), "good" as const])) }));
        setNotice(t(`Marked the ${seeds.lowest.length} lowest scores as normal. Review them before applying.`, `已把分數最低的 ${seeds.lowest.length} 個物件標為正常草稿。請覆核後套用。`));
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Unable to update review marks.", "無法更新標註草稿。"));
    } finally { setWorking(false); }
  }

  async function addToCuration(indices: number[] | "all_bad") {
    if (!run) return;
    setCurationWorking(true);
    setError("");
    setNotice("");
    try {
      const result = await api.addAnomalyCuration(run.run_id, {
        expected_revision: run.revision,
        indices,
      });
      setSelectedCuration(new Set());
      setAnomalyCurationCount(result.anomaly_originals);
      onCurationCountChange(result.total);
      setNotice(t(`Added ${result.added} original-image candidates to curation. Skipped ${result.skipped} duplicates.`,
        `已加入策展清單 ${result.added} 個原圖候選，略過 ${result.skipped} 個重複項目。`));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "加入策展清單失敗。");
    } finally {
      setCurationWorking(false);
    }
  }

  async function exportCuration() {
    setCurationWorking(true);
    setError("");
    try {
      const blob = await api.exportAnomalyCuration();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "anomaly_subset.zip";
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 0);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Could not export original images.", "無法匯出原始影像。"));
    } finally {
      setCurationWorking(false);
    }
  }

  async function downloadHeatmap(index: number, format: "png" | "json") {
    if (!run) return;
    setHeatmapDownloadError("");
    try {
      const blob = await api.anomalyHeatmapDownload(run.run_id, index, format);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `anomaly_heatmap.${format}`;
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason) {
      setHeatmapDownloadError(reason instanceof Error ? reason.message : t("Could not download the heatmap.", "無法下載異常熱圖。"));
    }
  }

  async function previewPrelabels(offset = 0) {
    if (!run) return;
    const request = ++prelabelRequest.current;
    setPrelabelWorking(true);
    setError("");
    setNotice("");
    try {
      const result = await api.previewAnomalyPrelabels(run.run_id, {
        expected_revision: run.revision,
        min_conf: prelabelMinConf,
        target_classes: prelabelClasses,
        offset,
        limit: 40,
      });
      if (prelabelRequest.current === request) {
        setPrelabelPreview(result);
        setPrelabelOffset(result.offset);
      }
    } catch (reason) {
      if (prelabelRequest.current === request) {
        setPrelabelPreview(null);
        setError(reason instanceof Error ? reason.message : "計算瑕疵預標失敗。");
      }
    } finally {
      if (prelabelRequest.current === request) setPrelabelWorking(false);
    }
  }

  async function exportPrelabels() {
    if (!run || !prelabelPreview) return;
    const outputDir = prelabelOutputDir.trim();
    setPrelabelWorking(true);
    setError("");
    setNotice("");
    try {
      const result = await api.exportAnomalyPrelabels(run.run_id, {
        expected_revision: run.revision,
        min_conf: prelabelMinConf,
        target_classes: prelabelClasses,
        ...(outputDir ? { output_dir: outputDir, output_folder_grant_id: api.folderGrantIds([outputDir])[0] ?? null } : {}),
      });
      setNotice(`預標匯出完成：接受 ${result.accepted} 個物件，寫入 ${result.written} 個標註檔${outputDir ? "。" : "至應用程式快取。"}`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "預標匯出失敗。");
    } finally {
      setPrelabelWorking(false);
    }
  }

  const canPrelabel = Boolean(run && activeModel?.summary.has_head && activeModel.model_id === run.model_bundle_id);
  useEffect(() => {
    if (!prelabelOpen || !canPrelabel || !connected || !run) return;
    setPrelabelPreview(null);
    setPrelabelOffset(0);
    void previewPrelabels(0);
    return () => {
      prelabelRequest.current += 1;
      setPrelabelWorking(false);
    };
  }, [prelabelOpen, canPrelabel, connected, run?.run_id, run?.revision, prelabelMinConf, prelabelClasses.join("\u0000")]);

  const prelabelSection = run && (
    <details className="anomaly-prelabel-disclosure" data-testid="anomaly-prelabel-disclosure"
      onToggle={(event) => setPrelabelOpen(event.currentTarget.open)}>
      <summary>🏷️ 預標（模型代填瑕疵種類，人工最終確認）</summary>
      <section aria-labelledby="anomaly-prelabel-title" data-testid="anomaly-prelabel-workspace">
        <h2 id="anomaly-prelabel-title">瑕疵預標與 YOLO 匯出</h2>
        <p>分類頭只提供預標建議；檢查預覽後可匯出到來源資料夾以外的位置，人工仍需確認標註。</p>
        {!canPrelabel ? <div className="alert alert-info" role="status" data-testid="anomaly-prelabel-unavailable">
          {activeModel?.model_id !== run.model_bundle_id
            ? "目前載入的模型與這次偵測結果不同，請重新套用模型。"
            : "此模型沒有瑕疵分類頭，無法分辨瑕疵類別，因此不提供預標匯出。請以瑕疵類別語義建立並載入分類頭模型。"}
        </div> : <>
          <div className="anomaly-prelabel-controls">
            <label>最低信心 <strong>{prelabelMinConf.toFixed(2)}</strong>
              <input aria-label="預標最低信心" data-testid="anomaly-prelabel-min-conf" type="range" min={0} max={1} step={0.05} value={prelabelMinConf} disabled={prelabelWorking} onChange={(event) => setPrelabelMinConf(Number(event.target.value))} />
            </label>
            <fieldset className="anomaly-prelabel-classes">
              <legend>接受的目標類別</legend>
              {activeModel?.summary.eligible_classes.map((label) => <label key={label}>
                <input type="checkbox" aria-label={`預標類別 ${label}`} checked={prelabelClasses.includes(label)} disabled={prelabelWorking} onChange={(event) => {
                  setPrelabelClasses((current) => event.target.checked
                    ? [...current, label]
                    : current.filter((item) => item !== label));
                }} />
                {label}
              </label>)}
              {activeModel?.summary.eligible_classes.length === 0 && <small>模型沒有可用的瑕疵類別。</small>}
            </fieldset>
          </div>
          {prelabelWorking && <p className="field-note" role="status">正在更新預標預覽…</p>}
          {prelabelPreview && <>
            <div className="anomaly-prelabel-summary" role="status" data-testid="anomaly-prelabel-summary">
              接受 {prelabelPreview.accepted} / {prelabelPreview.total} 個物件 · 分頁 {prelabelPreview.total ? `${prelabelOffset + 1}–${Math.min(prelabelOffset + prelabelPreview.items.length, prelabelPreview.total)}` : "0 筆"}
            </div>
            <div className="anomaly-prelabel-list" data-testid="anomaly-prelabel-list">
              {prelabelPreview.items.map((item) => <article key={item.index} className="anomaly-prelabel-item" data-testid={`anomaly-prelabel-item-${item.index}`}>
                <img className="anomaly-object-preview" src={api.anomalyObjectImageUrl(run.run_id, item.index, "preview")} alt={`${item.filename} 預標物件預覽`} loading="lazy" />
                <div>
                  <strong>{item.filename} · 物件 {item.obj_index + 1}</strong>
                  <span>原標籤 {item.label || "未命名"} · 異常分數 {item.score.toFixed(5)}</span>
                  <span>預測 {item.pred} · 信心 {item.confidence.toFixed(3)} · {item.accept ? "接受" : "不接受"}</span>
                  <span>框 [ {item.bbox.map((value) => value.toFixed(3)).join(", ")} ]</span>
                </div>
              </article>)}
              {prelabelPreview.items.length === 0 && <p className="anomaly-empty-results">目前沒有物件可預覽。</p>}
            </div>
            <div className="anomaly-pagination">
              <button type="button" className="secondary-action" disabled={prelabelWorking || prelabelOffset <= 0} onClick={() => void previewPrelabels(Math.max(0, prelabelOffset - 40))}>上一頁</button>
              <span>{prelabelPreview.total ? `${prelabelOffset + 1}–${Math.min(prelabelOffset + prelabelPreview.items.length, prelabelPreview.total)} / ${prelabelPreview.total}` : "0 筆"}</span>
              <button type="button" className="secondary-action" disabled={prelabelWorking || prelabelOffset + prelabelPreview.items.length >= prelabelPreview.total} onClick={() => void previewPrelabels(prelabelOffset + 40)}>下一頁</button>
            </div>
            <div className="anomaly-prelabel-export">
              <label>YOLO 標註輸出資料夾（須位於來源資料夾之外）
                <LocalFolderInput aria-label="預標輸出資料夾" data-testid="anomaly-prelabel-output-dir" value={prelabelOutputDir} disabled={prelabelWorking}
                  onChangeValue={setPrelabelOutputDir} placeholder="預設儲存在應用程式快取" />
              </label>
              <button type="button" className="secondary-action" disabled={prelabelWorking} onClick={() => void chooseAnomalyFolder("prelabel")}>選擇輸出資料夾</button>
              <button type="button" className="run-button" data-testid="anomaly-prelabel-export" disabled={prelabelWorking || !connected} onClick={() => void exportPrelabels()}>
                {prelabelWorking ? "正在匯出…" : `匯出接受的預標（${prelabelPreview.accepted}）`}
              </button>
            </div>
          </>}
        </>}
      </section>
    </details>
  );
  const steps = [
    ["build", t("Build or load a model", "建模／載入模型")],
    ["apply", t("Apply detection", "套用偵測")],
    ["sample", t("Select samples for labeling", "挑樣送人工標註")],
  ] as const;
  const scoreLabels = {
    patch: t("Patch-level score", "局部區塊分數"),
    object: t("Object-level score", "物件級分數"),
  };
  const resolutionOptions = [
    [224, t("224 (16×16 patches, fast)", "224（16×16 patch，快）")],
    [336, t("336 (24×24 patches, finer)", "336（24×24 patch，較細）")],
    [448, t("448 (32×32 patches, finer)", "448（32×32 patch，更細）")],
    [560, t("560 (40×40 patches, finest, slower)", "560（40×40 patch，最細、較慢）")],
  ] as const;
  const anomalyScoreForm = activeModel && <form className="anomaly-score-form" onSubmit={(event) => void scoreTargets(event)}>
    <p className="muted-line">散點評分沿用上方目標資料夾、評分方式、解析度與物件來源。</p>
    <label>預估異常比例
      <input aria-label="瑕疵偵測污染率" data-testid="anomaly-contamination" type="number" min={0} max={1} step={0.01} value={contamination} disabled={working || scoreWorking} onChange={(event) => setContamination(Number(event.target.value))} />
    </label>
    <button type="submit" className="run-button anomaly-wide" data-testid="anomaly-score" disabled={working || scoreWorking || !connected || !activeModel || !splitLines(targetFoldersText).length}>
      {scoreWorking ? "正在評分…" : "套用目前模型"}
    </button>
  </form>;

  return (
    <main className={`anomaly-workspace${settingsOpen ? " anomaly-settings-open" : ""}`} aria-labelledby="anomaly-title" data-testid="anomaly-bank-workspace">
      <aside className="anomaly-settings-sidebar" id="anomaly-settings" aria-label={t("Anomaly detection settings", "瑕疵偵測設定")} hidden={!settingsOpen}>
        <section className="anomaly-card anomaly-settings-card">
          <h2>{t("Anomaly detection settings", "瑕疵偵測設定")}</h2>
          <button type="button" className="workspace-secondary anomaly-settings-toggle" aria-controls="anomaly-settings" aria-expanded={settingsOpen}
            onClick={() => setSettingsOpen(false)}>{t("Hide settings", "收起設定")}</button>
          <p>{t("These settings apply the next time you build a model.", "以下設定只作用於下次建立模型。")}</p>
          <label className="anomaly-setting-field">{t("Feature model", "DINOv2 模型")}
            <select aria-label="瑕疵偵測模型" data-testid="anomaly-model" value={modelId} disabled={working || anomalyModels.length === 0}
              onChange={(event) => setModelId(event.target.value)}>
              {anomalyModels.map((model) => <option key={model.model_id} value={model.model_id}>{model.name}</option>)}
            </select>
          </label>
          <details className="anomaly-settings-class-source" data-testid="anomaly-class-source">
            <summary>{t("Class source (auto-detect classes.txt by default)", "類別來源（預設自動偵測 classes.txt）")}</summary>
            <label className="anomaly-setting-field">{t("Choose classes.txt (optional)", "選擇 classes.txt（選填）")}
              <input type="file" accept=".txt,text/plain" disabled={working} onChange={(event) => {
                const file = event.currentTarget.files?.[0];
                event.currentTarget.value = "";
                if (file) void chooseClassesFile(file);
              }} />
            </label>
            {classFile && <div className="anomaly-class-file">
              <span>{classFile.name} · {classFile.names.length} 類</span>
              <button type="button" className="secondary-action" disabled={working}
                onClick={() => setClassFile(null)}>{t("Clear file", "清除類別檔")}</button>
            </div>}
            <label className="anomaly-setting-field">{t("Class names — used when no classes.txt is selected", "手動類別名稱（未選擇 classes.txt 時使用）")}
              <input aria-label="瑕疵偵測手動類別" value={classNames} disabled={working}
                onChange={(event) => setClassNames(event.target.value)} placeholder="apple,banana,orange" />
            </label>
            <small>{t("Leave both fields empty to detect classes.txt from the dataset.", "兩者都留空時會從資料集自動偵測 classes.txt。")}</small>
          </details>
          <fieldset className="anomaly-radio-group">
            <legend>{t("Workflow", "流程")}</legend>
            <label><input type="radio" name="anomaly-build-mode" value="two_stage" checked={buildMode === "two_stage"} disabled={working}
              onChange={() => setBuildMode("two_stage")} />{t("Two stages (sample, confirm, then process)", "2-stage（抽樣→確認→整批）")}</label>
            <label><input type="radio" name="anomaly-build-mode" value="one_stage" checked={buildMode === "one_stage"} disabled={working}
              onChange={() => setBuildMode("one_stage")} />{t("One stage (process all images)", "1-stage（直接整批）")}</label>
          </fieldset>
          <fieldset className="anomaly-radio-group">
            <legend>{t("Score basis", "分數依據")}</legend>
            <label><input type="radio" name="anomaly-score-mode" value="patch" checked={scoreMode === "patch"} disabled={working}
              onChange={() => setScoreMode("patch")} />{t("Patch level (fine defects, more accurate)", "patch 級（抓細微瑕疵，較準）")}</label>
            <label><input type="radio" name="anomaly-score-mode" value="object" checked={scoreMode === "object"} disabled={working}
              onChange={() => setScoreMode("object")} />{t("Object level (fast, coarse)", "物件級（快、粗）")}</label>
          </fieldset>
          {scoreMode === "patch" && <label className="anomaly-setting-field">{t("Resolution (patch detail)", "解析度（每物件 patch 細緻度）")}
            <select aria-label="局部分析解析度" data-testid="anomaly-resolution" value={targetRes} disabled={working}
              onChange={(event) => setTargetRes(Number(event.target.value))}>
              {resolutionOptions.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
            </select>
          </label>}
          {buildMode === "two_stage" && <label className="anomaly-setting-field anomaly-sample-setting">{t("Two-stage sample count", "2-stage 抽樣數")}
            <input type="range" min={16} max={256} value={sampleN} disabled={working}
              onChange={(event) => setSampleN(Number(event.target.value))} />
            <output>{sampleN}</output>
          </label>}
        </section>
      </aside>

      <div className="anomaly-workflow">
      {!settingsOpen && <button type="button" className="workspace-secondary anomaly-settings-toggle"
        aria-controls="anomaly-settings" aria-expanded={settingsOpen} onClick={() => setSettingsOpen(true)}>
        {t("Show settings", "展開設定")}
      </button>}
      <section className="anomaly-card">
        <h1 id="anomaly-title">瑕疵偵測</h1>
        <p>用良品建立正常參考，再找出與良品不同的物件。</p>
        <nav className="anomaly-workflow-steps" aria-label={t("Anomaly detection steps", "瑕疵偵測步驟")}>
          {steps.map(([id, label], index) => <button key={id} type="button" className="secondary-action"
            data-testid={`anomaly-step-${id}`} aria-current={step === id ? "step" : undefined} aria-pressed={step === id}
            aria-controls={`anomaly-step-panel-${id}`} onClick={() => setStep(id)}>{index + 1}. {label}</button>)}
        </nav>
        {!connected && <div className="alert alert-error" role="alert">本機分析服務尚未連線。</div>}
        {error && <div className="alert alert-error" role="alert" data-testid="anomaly-error">{error}</div>}
        {notice && <div className="alert alert-info" role="status" data-testid="anomaly-notice">{notice}</div>}
        {progress && <div className="anomaly-progress" role="status" aria-live="polite" data-testid="anomaly-progress">{progress}</div>}
      </section>

      <div className="anomaly-step-panel" id="anomaly-step-panel-build" hidden={step !== "build"}>
      <section className="anomaly-card" aria-labelledby="anomaly-model-title">
        <h2 id="anomaly-model-title" tabIndex={-1}>建模／載入模型</h2>
        <form className="anomaly-build-form" onSubmit={(event) => { event.preventDefault(); void build(objectSource); }}>
          <LocalFolderListInput caption="訓練／參考資料夾（每行一個本機路徑）" aria-label="瑕疵偵測訓練資料夾"
            data-testid="anomaly-train-folders" rows={3} value={foldersText} disabled={working} onChangeValue={(value) => {
              setFoldersText(value);
              setOfferWholeImage(false);
            }}
            placeholder="選擇資料夾，或貼上本機路徑" description="YOLO 模式需有 images/ 與 labels/。沒有標註框時，可改用整張影像。" />
          <button type="button" className="secondary-action anomaly-wide" disabled={working} onClick={() => void chooseAnomalyFolder("training")}>選擇訓練／參考資料夾</button>
          <fieldset className="anomaly-build-radio-group" data-testid="anomaly-object-source" disabled={working}>
            <legend>物件來源：這個資料夾要怎麼當「偵測對象」？</legend>
            <label><input type="radio" name="anomaly-object-source" value="yolo" checked={objectSource === "yolo"}
              onChange={() => { setObjectSource("yolo"); setOfferWholeImage(false); }} />
              <span><strong>YOLO 物件</strong><small>讀取 labels/，逐物件偵測</small></span></label>
            <label><input type="radio" name="anomaly-object-source" value="whole_image" checked={objectSource === "whole_image"}
              onChange={() => { setObjectSource("whole_image"); setOfferWholeImage(false); }} />
              <span><strong>整張影像</strong><small>無需 labels/，每張圖當一個偵測對象</small></span></label>
          </fieldset>
          {objectSource === "whole_image" && <p className="anomaly-build-note">整張影像模式：每張圖一個對象，只做異常偵測，不區分瑕疵種類，也不需要框標註。</p>}
          {objectSource === "yolo" && <><fieldset className="anomaly-build-radio-group" data-testid="anomaly-label-semantic" disabled={working}>
            <legend>YOLO 標籤名稱（classes.txt）指的是什麼？</legend>
            <label><input type="radio" name="anomaly-label-semantic" value="object" checked={semantic === "object"}
              onChange={() => setSemantic("object")} />
              <span><strong>物件類別</strong><small>名稱指物件本身（如門、窗、螺絲）；只找異常，不區分瑕疵種類</small></span></label>
            <label><input type="radio" name="anomaly-label-semantic" value="defect" checked={semantic === "defect"}
              onChange={() => setSemantic("defect")} />
              <span><strong>瑕疵類別</strong><small>名稱指缺陷本身（如刮傷、污漬）；資料達門檻時訓練分類頭</small></span></label>
          </fieldset>
          {semantic === "defect" && semanticHintFolders === foldersText && activeModel?.meta.semantic_hint?.suggested === "object" &&
            <p className="alert alert-warning" role="status">{activeModel.meta.semantic_hint.hint} 確定是瑕疵類別嗎？</p>}
          <details className="comparison-disclosure">
            <summary>{t("Classification-head training settings", "分類頭訓練進階設定")}</summary>
            <label>分類頭最小樣本數
              <input aria-label="分類頭最小樣本數" type="number" min={2} max={30} value={nMin} disabled={working || semantic !== "defect"} onChange={(event) => setNMin(Number(event.target.value))} />
            </label>
          </details></>}
          <button type="submit" className="run-button anomaly-wide" data-testid="anomaly-build" disabled={working || scoreWorking || !connected || !modelId || !splitLines(foldersText).length}>
            {working ? "正在處理…" : "建立模型"}
          </button>
          {offerWholeImage && <button type="button" className="secondary-action anomaly-wide" data-testid="anomaly-retry-whole-image"
            disabled={working || scoreWorking || !connected || !splitLines(foldersText).length} onClick={() => {
              setObjectSource("whole_image");
              void build("whole_image");
            }}>{t("Rebuild with whole images", "改用整張影像重新建模")}</button>}
        </form>
      </section>

      <section className="anomaly-card" aria-labelledby="anomaly-persist-title">
        <h2 id="anomaly-persist-title">儲存或載入模型</h2>
        <p>儲存模型和人工標記，下次開啟時即可載入。</p>
        <p>儲存時會關聯第一個訓練資料夾，下次重新選擇該資料夾即可載入對應模型。</p>
        <button type="button" className="secondary-action" data-testid="anomaly-load-dataset-model" disabled={working || scoreWorking || !connected || !splitLines(foldersText).length} onClick={() => void load("dataset")}>載入此訓練資料夾的模型</button>
        <div className="anomaly-persist-controls">
          <label>已保存模型
            <select aria-label="已保存瑕疵偵測模型" data-testid="anomaly-saved-model" value={selectedSavedId} disabled={working || scoreWorking || savedModels.filter((item) => item.saved).length === 0} onChange={(event) => setSelectedSavedId(event.target.value)}>
              {savedModels.filter((item) => item.saved).length === 0 && <option value="">沒有已保存模型</option>}
              {savedModels.filter((item) => item.saved).map((item) => <option key={item.model_id} value={item.model_id}>
                {item.meta.model} · {scoreLabels[item.meta.score_mode]}{item.meta.score_mode === "patch" ? ` · ${item.meta.target_res} px` : ""} · {item.model_id}
              </option>)}
            </select>
          </label>
          <button type="button" className="secondary-action" data-testid="anomaly-load" disabled={working || scoreWorking || !selectedSavedId || !connected} onClick={() => void load()}>載入模型</button>
          <button type="button" className="run-button" data-testid="anomaly-save" disabled={working || scoreWorking || !activeModel || activeModel.saved || !connected} onClick={() => void save()}>{activeModel?.saved ? "模型已儲存" : "儲存模型"}</button>
        </div>
        <details>
          <summary>匯入舊版模型</summary>
          <div className="anomaly-persist-controls">
            <label>舊版模型資料夾<LocalFolderInput value={legacyModelFolder} disabled={working || scoreWorking} onChangeValue={setLegacyModelFolder} /></label>
            <button type="button" className="secondary-action" disabled={working || scoreWorking} onClick={() => void chooseAnomalyFolder("legacy")}>選擇舊版模型資料夾</button>
            <button type="button" className="run-button" disabled={working || scoreWorking || !connected || !legacyModelFolder.trim()} onClick={() => void load("legacy")}>匯入並載入模型</button>
          </div>
        </details>
        <details data-testid="anomaly-export-model-folder">
          <summary>{t("Export model to a folder", "匯出模型至指定資料夾")}</summary>
          <div className="anomaly-persist-controls">
            <label>{t("Destination folder", "輸出資料夾")}<LocalFolderInput value={modelExportFolder} disabled={working || scoreWorking} onChangeValue={setModelExportFolder} /></label>
            <button type="button" className="secondary-action" disabled={working || scoreWorking} onClick={() => void chooseAnomalyFolder("export-model")}>{t("Choose destination", "選擇輸出資料夾")}</button>
            <button type="button" className="run-button" disabled={working || scoreWorking || !activeModel || !connected || !modelExportFolder.trim()} onClick={() => void exportModel()}>{t("Export model package", "匯出模型套件")}</button>
          </div>
        </details>
        {activeModel && <div className="anomaly-model-status" data-testid="anomaly-model-status">
          <strong>{activeModel.source === "loaded" ? "模型已載入" : activeModel.saved ? "模型已儲存" : "模型已建立"}</strong>
          <span>{activeModel.meta.model} · {scoreLabels[activeModel.meta.score_mode]} · {activeModel.meta.target_res} px · {activeModel.summary.n_objects} 個物件</span>
          <span>{activeModel.summary.head_status}{activeModel.summary.eligible_classes.length ? ` · ${activeModel.summary.eligible_classes.join(", ")}` : ""}</span>
          <span>{activeModel.summary.has_normal_bank ? "已建立正常參考庫" : "使用物件特徵評分"} · {t("embedding", "特徵維度")} D={activeModel.meta.obj_dim ?? "—"}</span>
          <small>模型 ID {activeModel.model_id}</small>
        </div>}
        {activeModel?.training_available && <details data-testid="anomaly-training-review"
          onToggle={(event) => setTrainingReviewOpen(event.currentTarget.open)}>
          <summary>{t("Review Normal Bank training samples", "框選訓練資料中的正常／瑕疵範例")}</summary>
          <div className="anomaly-review-actions">
            <span>{t(
              `${trainingMarkedGood} normal · ${trainingMarkedBad} defects. Build the Normal Bank again to use the reviewed samples.`,
              `已標記正常 ${trainingMarkedGood} · 瑕疵 ${trainingMarkedBad}。重新建模即可套用這些人工確認的範例。`,
            )}</span>
            <button type="button" className="secondary-action" disabled={working || scoreWorking || !(trainingMarkedGood || trainingMarkedBad)}
              onClick={() => setTrainingMarks({ modelId: activeModel.model_id, verdicts: {} })}>{t("Clear marks", "清除標記")}</button>
          </div>
          {trainingReviewOpen && <Suspense fallback={<p role="status">{t("Loading training plot…", "正在載入訓練散點圖…")}</p>}>
            <AnomalyTrainingScatter key={activeModel.model_id} modelId={activeModel.model_id} disabled={working || scoreWorking}
              onQueueCandidates={(indices) => void api.addAnomalyTrainingCuration(activeModel.model_id, indices).then((result) => {
                setAnomalyCurationCount(result.anomaly_originals);
                onCurationCountChange(result.total);
                setNotice(`已加入 ${result.added} 筆訓練物件至策展清單。`);
              }).catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "無法加入策展清單。"))}
              onMarkSelection={(indices, verdict) => setTrainingMarks({
                modelId: activeModel.model_id,
                verdicts: { ...trainingVerdicts, ...Object.fromEntries(indices.map((index) => [String(index), verdict])) },
              })} />
          </Suspense>}
        </details>}
      </section>
      </div>

      <div className="anomaly-step-panel" id="anomaly-step-panel-apply" hidden={step !== "apply"}>
      {activeModel && <section className="anomaly-card" aria-labelledby="anomaly-target-title">
        <h2 id="anomaly-target-title">選目標資料夾</h2>
        <LocalFolderListInput caption="要偵測異常的資料夾（每行一個本機路徑）" aria-label="瑕疵偵測目標資料夾"
          data-testid="anomaly-target-folders" rows={3} value={targetFoldersText} disabled={scoreWorking || working}
          onChangeValue={setTargetFoldersText} placeholder="選擇資料夾，或貼上本機路徑"
          description="分批掃描與散點評分共用此資料夾。" />
        <button type="button" className="secondary-action anomaly-wide" disabled={working || scoreWorking}
          onClick={() => void chooseAnomalyFolder("score")}>選擇目標資料夾</button>
      </section>}
      {activeModel && <AnomalySelectionWorkspace model={activeModel} targets={splitLines(targetFoldersText)} run={run}
        disabled={!connected || working || scoreWorking} onCurationCountChange={onCurationCountChange} onModelSaved={refreshModels}
        afterBatch={anomalyScoreForm} />}

      <section className="anomaly-card" aria-labelledby="anomaly-score-title" data-testid="anomaly-score-workspace">
        <h2 id="anomaly-score-title" tabIndex={-1}>散點探索／門檻校準</h2>
        <p>上方「掃描選樣」是主要分批工作流程。需要查看全量散點或校準門檻時，再使用此區。</p>
        {!activeModel && <p role="status">請先在「建模／載入模型」建立或載入模型。</p>}
        {run && <div className="anomaly-run-summary" data-testid="anomaly-run-summary">
          <div><strong>{run.n_objects}</strong><span>個物件</span></div>
          <div><strong>{run.verdict_counts.bad}</strong><span>異常候選</span></div>
          <div><strong>{run.threshold.toFixed(5)}</strong><span>目前門檻</span></div>
          <div><strong>{run.auroc === null ? "—" : run.auroc.toFixed(3)}</strong><span>確認標籤 AUROC</span></div>
          <small>結果 {run.run_id.slice(0, 12)} · {t("bank SHA-256", "參考庫 SHA-256")} {run.model_bank_sha256.slice(0, 16)}… · {t("revision", "評分版本")} {run.revision} · 已對應 {run.fewshot_aligned} 筆人工標記 · 未對應 {run.fewshot_unmatched} 筆</small>
        </div>}
        {run && run.skipped_count > 0 && <p className="alert alert-warning" role="status">已略過 {run.skipped_count} 張無法讀取的影像。</p>}
        {run && run.n_objects > 0 && run.n_bad === run.n_objects && run.confirmed_count === 0 && !Object.values(draftConfirmed).some(Boolean) &&
          <p className="alert alert-warning" role="status">全部物件都判為可疑，門檻尚未經人工確認校準。可框選確定正常的物件並套用標註，重新估計門檻。</p>}
      </section>

      {run && <AnomalyPatchPredictions key={`${run.run_id}-${run.revision}`} run={run} disabled={!connected || working || scoreWorking}
        onOpen={onOpenPatchPredictions ? (predictionFolder) => onOpenPatchPredictions(predictionFolder, scoredFolders) : undefined} />}

      {run && <section className="anomaly-card" aria-labelledby="anomaly-review-title" data-testid="anomaly-review-workspace">
        <h2 id="anomaly-review-title">分數清單與確認標註</h2>
        <div className="anomaly-run-filters">
          <label>結果
            <select aria-label="瑕疵結果篩選" value={filterVerdict} onChange={(event) => {
              const value = event.target.value as "" | "good" | "bad";
              setFilterVerdict(value);
              scheduleObjectFilters(draftObjectFilters({ verdict: value || undefined }));
            }}>
              <option value="">全部</option><option value="bad">異常候選</option><option value="good">正常候選</option>
            </select>
          </label>
          <details className="anomaly-class-filter">
            <summary aria-label="瑕疵類別篩選">類別{filterClasses.length ? "（" + filterClasses.length + "）" : "（全部）"}</summary>
            <div className="anomaly-class-filter-options">
              {run.class_labels.map((label) => <label key={label}>
                <input type="checkbox" checked={filterClasses.includes(label)} onChange={(event) => {
                  const next = event.target.checked
                    ? [...filterClasses, label]
                    : filterClasses.filter((item) => item !== label);
                  setFilterClasses(next);
                  scheduleObjectFilters(draftObjectFilters({ class_labels: next.length ? next : undefined }));
                }} />
                <span>{label}</span>
              </label>)}
              {filterClasses.length > 0 && <button type="button" className="secondary-action" onClick={() => {
                setFilterClasses([]);
                scheduleObjectFilters(draftObjectFilters({ class_labels: undefined }));
              }}>清除類別</button>}
            </div>
          </details>
          {run.score_min !== null && run.score_max !== null && run.score_max > run.score_min && <fieldset className="anomaly-score-range" data-testid="anomaly-run-score-range">
            <legend>篩選：異常分數範圍［低–高］</legend>
            <output>{(filterMin === "" ? run.score_min : Number(filterMin)).toFixed(3)}–{(filterMax === "" ? run.score_max : Number(filterMax)).toFixed(3)}</output>
            <div className="anomaly-dual-range" role="group" aria-label="異常分數範圍"
              style={{ "--range-start": `${((filterMin === "" ? run.score_min : Number(filterMin)) - run.score_min) / (run.score_max - run.score_min) * 100}%`,
                "--range-end": `${((filterMax === "" ? run.score_max : Number(filterMax)) - run.score_min) / (run.score_max - run.score_min) * 100}%` } as CSSProperties}>
              <div className="anomaly-dual-range-track" aria-hidden="true" />
              <input className="anomaly-dual-range-low" type="range" min={run.score_min} max={filterMax === "" ? run.score_max : Number(filterMax)} step="any"
                value={filterMin === "" ? run.score_min : Number(filterMin)} aria-label="瑕疵分數下限" onChange={(event) => {
                  const value = event.currentTarget.value;
                  setFilterMin(value);
                  scheduleObjectFilters(draftObjectFilters({ score_min: Number(value) }));
                }} />
              <input className="anomaly-dual-range-high" type="range" min={filterMin === "" ? run.score_min : Number(filterMin)} max={run.score_max} step="any"
                value={filterMax === "" ? run.score_max : Number(filterMax)} aria-label="瑕疵分數上限" onChange={(event) => {
                  const value = event.currentTarget.value;
                  setFilterMax(value);
                  scheduleObjectFilters(draftObjectFilters({ score_max: Number(value) }));
                }} />
            </div>
            <div className="anomaly-dual-range-labels"><span>{run.score_min.toFixed(3)}</span><span>{run.score_max.toFixed(3)}</span></div>
          </fieldset>}
        </div>
        <Suspense fallback={<p role="status">正在載入分數圖表…</p>}>
          <AnomalyScoreCharts key={run.run_id} run={run} filters={appliedFilters} disabled={working || scoreWorking}
            draftConfirmed={draftConfirmed}
            onQueueCandidates={(indices) => setSelectedCuration((current) => new Set([...current, ...indices]))}
            onAddToCuration={(indices) => void addToCuration(indices)}
            onMarkSelection={(indices, verdict) => setDraftConfirmed((current) => ({
              ...current, ...Object.fromEntries(indices.map((index) => [String(index), verdict])),
            }))} />
        </Suspense>
        <div className="anomaly-review-actions">
          <span>依異常分數由高至低排列 · 篩選結果 {objectTotal} 筆。確認標籤用來重估門檻，單筆結果仍依分數與門檻分類。</span>
          <div className="anomaly-review-buttons">
            <button type="button" className="secondary-action" data-testid="anomaly-seed-normal" disabled={working || scoreWorking || run.n_objects === 0}
              onClick={() => void stageReviewSeeds(false)}>{t("Mark the 12 lowest scores as normal", "標記分數最低的 12 個為正常")}</button>
            <button type="button" className="secondary-action" disabled={working || scoreWorking || !(run.confirmed_count || Object.keys(draftConfirmed).length)}
              onClick={() => void stageReviewSeeds(true)}>{t("Clear review marks", "清除人工標記")}</button>
            <button type="button" className="secondary-action" data-testid="anomaly-add-all-bad" disabled={!connected || working || scoreWorking || curationWorking || run.n_bad === 0} onClick={() => void addToCuration("all_bad")}>
              {t(`Add all ${run.n_bad} anomaly candidates to curation`, `將全部 ${run.n_bad} 個異常候選加入策展清單`)}
            </button>
            <button type="button" className="secondary-action" data-testid="anomaly-add-selected-curation" disabled={!connected || working || scoreWorking || curationWorking || selectedCuration.size === 0} onClick={() => void addToCuration([...selectedCuration])}>
              {t(`Add selected to curation (${selectedCuration.size})`, `加入策展清單（${selectedCuration.size}）`)}
            </button>
            <button type="button" className="secondary-action" data-testid="anomaly-export-originals" disabled={!connected || curationWorking || anomalyCurationCount === 0} onClick={() => void exportCuration()}>
              {t(`Export original images ZIP (${anomalyCurationCount})`, `匯出原圖 ZIP（${anomalyCurationCount}）`)}
            </button>
            <button type="button" className="run-button" data-testid="anomaly-reapply" disabled={working || scoreWorking || Object.keys(draftConfirmed).length === 0} onClick={() => void reapply()}>
              套用標註並重算門檻{Object.keys(draftConfirmed).length ? `（${Object.keys(draftConfirmed).length} 筆變更）` : ""}
            </button>
          </div>
        </div>
        <form className="anomaly-rank-jump" onSubmit={(event) => {
          event.preventDefault();
          const rank = Number(rankJump);
          if (!Number.isInteger(rank) || rank < 1 || rank > objectTotal) return;
          void loadObjects(rank - 1).catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "讀取評分清單失敗。"));
        }}>
          <label>前往目前篩選結果的排名<input aria-label="前往異常分數排名" type="number" min={1} max={objectTotal} step={1}
            value={rankJump} placeholder={`1–${objectTotal}`} onChange={(event) => setRankJump(event.target.value)} /></label>
          <button type="submit" className="secondary-action" disabled={!rankJump || Number(rankJump) < 1 || Number(rankJump) > objectTotal}>前往該筆</button>
        </form>
        <div className="anomaly-object-list">
          {objects.map((item) => {
            const confirmation = draftConfirmed[String(item.index)] ?? item.confirmed;
            return <article key={item.index} className="anomaly-object" data-testid={`anomaly-object-${item.index}`}>
              <AvailableImage className="anomaly-object-preview" src={api.anomalyObjectImageUrl(run.run_id, item.index, "preview")} alt={`${item.filename} 物件裁切`} loading="lazy" />
              <div className="anomaly-object-details">
                <strong>{item.filename}</strong>
                <span>{item.label || "未命名類別"} · 物件 {item.obj_index + 1} · {item.verdict === "bad" ? "異常候選" : "正常候選"}</span>
                <span>異常分數 {item.score.toFixed(6)} · 框 [ {item.bbox.map((value) => value.toFixed(3)).join(", ")} ]</span>
                {item.verdict === "bad" && <label className="anomaly-curation-choice">
                  <input
                    type="checkbox"
                    aria-label={`選取 ${item.filename} 物件 ${item.obj_index + 1} 加入策展清單`}
                    checked={selectedCuration.has(item.index)}
                    disabled={working || scoreWorking || curationWorking}
                    onChange={(event) => setSelectedCuration((current) => {
                      const next = new Set(current);
                      if (event.target.checked) next.add(item.index);
                      else next.delete(item.index);
                      return next;
                    })}
                  />
                  選取異常候選加入策展清單
                </label>}
                <label>人工確認
                  <select aria-label={`${item.filename} 人工確認`} value={confirmation} disabled={working || scoreWorking} onChange={(event) => setDraftConfirmed((current) => ({ ...current, [String(item.index)]: event.target.value as "good" | "bad" | "" }))}>
                    <option value="">未確認</option><option value="good">正常</option><option value="bad">異常</option>
                  </select>
                </label>
                {run.score_mode === "patch" && <button type="button" className="secondary-action" data-testid="anomaly-toggle-heatmap" aria-expanded={heatmapIndex === item.index} onClick={() => { setHeatmapDownloadError(""); setHeatmapIndex((current) => current === item.index ? null : item.index); }}>
                  {heatmapIndex === item.index ? "隱藏異常熱圖" : "顯示異常熱圖"}
                </button>}
                {heatmapIndex === item.index && <figure className="anomaly-heatmap-figure">
                  <img className="anomaly-object-heatmap" src={api.anomalyObjectImageUrl(run.run_id, item.index, "heatmap")} alt={`${item.filename} 的局部異常熱圖`} />
                  <figcaption>顏色越紅，表示該區域和正常參考的差距越大。</figcaption>
                  <button type="button" className="secondary-action" onClick={() => void downloadHeatmap(item.index, "png")}>下載熱圖 PNG</button>{" "}
                  <button type="button" className="secondary-action" onClick={() => void downloadHeatmap(item.index, "json")}>下載 metadata JSON</button>
                  {heatmapDownloadError && <p className="alert alert-error" role="alert">{heatmapDownloadError}</p>}
                </figure>}
                <AnomalyObjectExplanation key={`${run.run_id}-${run.revision}-${item.index}`} run={run} index={item.index} filename={item.filename}
                  classes={activeModel?.summary.eligible_classes ?? []} hasHead={activeModel?.summary.has_head ?? false} />
              </div>
            </article>;
          })}
          {objects.length === 0 && <p className="anomaly-empty-results">目前篩選沒有符合的物件。</p>}
        </div>
        <div className="anomaly-pagination">
          <button type="button" className="secondary-action" disabled={objectOffset <= 0} onClick={() => void loadObjects(Math.max(0, objectOffset - 40)).catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "讀取評分清單失敗。"))}>上一頁</button>
          <span>{objectTotal ? `${objectOffset + 1}–${Math.min(objectOffset + objects.length, objectTotal)} / ${objectTotal}` : "0 筆"}</span>
          <button type="button" className="secondary-action" disabled={objectOffset + objects.length >= objectTotal} onClick={() => void loadObjects(objectOffset + 40).catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "讀取評分清單失敗。"))}>下一頁</button>
        </div>
      </section>}
      </div>

      <div className="anomaly-step-panel" id="anomaly-step-panel-sample" hidden={step !== "sample"}>
      {run && activeModel ? <AnomalyInteractiveSampling key={run.run_id} run={run} trainingModelId={activeModel.training_available ? activeModel.model_id : undefined}
        active={step === "sample"} disabled={!connected || working || scoreWorking} onCurationCountChange={onCurationCountChange} />
        : <section className="anomaly-card"><h2 id="anomaly-sampling-title" tabIndex={-1}>挑樣送人工標註</h2>
          <p role="status">{activeModel ? "先選擇目標資料夾並套用偵測，完成評分後即可挑選要送標註的物件。" : "請先建立或載入模型，再套用偵測。"}</p></section>}
      {prelabelSection}
      </div>
      <p className="anomaly-boundary" data-testid="anomaly-boundary">{t("Review candidate images before labeling or exporting.", "送標或匯出前，請人工覆核候選影像。")}</p>
      </div>
    </main>
  );
}

import { useEffect, useMemo, useState } from "react";
import { api, localApiUrl, type EmbeddingPoint, type RankingMetric, type RankingResult, type RunRecord } from "./api";
import { useUiLanguage } from "./UiLanguage";
import "./selectionGallery.css";

const pageSize = 60;
const galleryCap = 240;
const defaultRankLimit = 50;
const spatialBands = 12;

type GallerySort = "spatial" | RankingMetric | "filename";
type GalleryScores = {
  scope: string;
  byMetric: Partial<Record<RankingMetric, RankingResult | null>>;
};

function spatialOrder(selection: number[], points: readonly EmbeddingPoint[] | undefined) {
  const byIndex = new Map(points?.map((point) => [point.index, point]));
  const positioned = selection.flatMap((index) => {
    const point = byIndex.get(index);
    return point ? [point] : [];
  });
  let bottom = Infinity;
  let top = -Infinity;
  for (const point of positioned) {
    bottom = Math.min(bottom, point.y);
    top = Math.max(top, point.y);
  }
  const row = (point: EmbeddingPoint) => top === bottom ? 0 : Math.floor((top - point.y) / (top - bottom) * (spatialBands - 1e-9));
  return [...positioned.sort((a, b) => row(a) - row(b) || a.x - b.x).map((point) => point.index),
    ...selection.filter((index) => !byIndex.has(index))];
}

export function useSelectionGallery({ runId, modelId, selection, records, points, split, sharedRanking, sharedMetric, sharedLoading }: {
  runId: string | null;
  modelId: string;
  selection: number[];
  records: readonly RunRecord[] | undefined;
  points: readonly EmbeddingPoint[] | undefined;
  split: string;
  sharedRanking: RankingResult | null;
  sharedMetric: RankingMetric | null;
  sharedLoading: boolean;
}) {
  const [sort, setSort] = useState<GallerySort>("spatial");
  const [page, setPage] = useState<{ selection: number[]; limit: number } | null>(null);
  const [scoreCache, setScoreCache] = useState<GalleryScores | null>(null);
  const scopedSelection = useMemo(() => selection.filter((index) => records?.[index]
    && (split === "all" || records[index].split === split)), [selection, records, split]);
  const hasSelection = selection.length > 0;
  const defaultMetric = sort === "disagreement" ? "disagreement" : "outlier";
  const selectedMetric = sort === "outlier" || sort === "disagreement" ? sort : null;
  const metric = hasSelection ? selectedMetric : defaultMetric;
  const scope = JSON.stringify([runId, modelId]);
  const available = metric && sharedRanking?.metric === metric && sharedRanking.model_id === modelId ? sharedRanking : null;
  const cached = metric && scoreCache?.scope === scope ? scoreCache.byMetric[metric] : undefined;
  const canRequestScores = Boolean(metric && runId && modelId && (records?.length ?? 0) >= 3
    && (!hasSelection || scopedSelection.length));
  const usesSharedRanking = metric !== null && metric === sharedMetric;

  useEffect(() => {
    if (!sharedRanking) return;
    setScoreCache((previous) => ({ scope, byMetric: {
      ...(previous?.scope === scope ? previous.byMetric : {}), [sharedRanking.metric]: sharedRanking,
    } }));
  }, [scope, sharedRanking]);

  useEffect(() => {
    if (!canRequestScores || !runId || !metric || usesSharedRanking || cached !== undefined) return;
    let current = true;
    function cache(result: RankingResult | null) {
      if (!current || !metric) return;
      setScoreCache((previous) => ({ scope, byMetric: { ...(previous?.scope === scope ? previous.byMetric : {}), [metric]: result } }));
    }
    api.rankings(runId, { model_id: modelId, metric }).then(cache).catch(() => cache(null));
    return () => { current = false; };
  }, [cached, canRequestScores, metric, modelId, runId, scope, usesSharedRanking]);

  const ranking = available ?? cached;
  const scores = useMemo(() => {
    if (!hasSelection || !ranking) return null;
    const byIndex = new Map(ranking.results.map(({ index, score }) => [index, score]));
    return scopedSelection.every((index) => byIndex.has(index)) ? byIndex : null;
  }, [hasSelection, ranking, scopedSelection]);
  const ordered = useMemo(() => {
    if (!hasSelection) return ranking?.results.slice(0, defaultRankLimit).map(({ index }) => index) ?? [];
    if (sort === "filename" && records) {
      return [...scopedSelection].sort((a, b) => {
        const left = records[a].filename, right = records[b].filename;
        return left < right ? -1 : left > right ? 1 : 0;
      });
    }
    if (scores) return [...scopedSelection].sort((a, b) => (scores.get(b) ?? 0) - (scores.get(a) ?? 0));
    return spatialOrder(scopedSelection, points);
  }, [hasSelection, points, ranking, records, scores, scopedSelection, sort]);

  const limit = page?.selection === selection ? page.limit : pageSize;
  const scoresLoading = canRequestScores && (usesSharedRanking ? sharedLoading : cached === undefined);
  return {
    sort,
    setSort,
    defaultMetric,
    indices: ordered.slice(0, limit),
    visibleCount: scopedSelection.length,
    scoreStatus: metric && !(hasSelection ? scores : ranking) ? scoresLoading ? "loading" : "unavailable" : "ready",
    loadMore: () => setPage({ selection, limit: Math.min(galleryCap, limit + pageSize) }),
  } as const;
}

export default function SelectionGallery({ runId, unit, records, selectedIndex, selectedCount, cartCount, gallery, onOpen, showSort = true }: {
  runId: string;
  unit: "image" | "object";
  records: readonly RunRecord[];
  selectedIndex: number | null;
  selectedCount: number;
  cartCount: number | null;
  gallery: ReturnType<typeof useSelectionGallery>;
  onOpen: (index: number) => void;
  showSort?: boolean;
}) {
  const { t } = useUiLanguage();
  const [curatedIndices, setCuratedIndices] = useState<Set<number>>(() => new Set());
  const hasSelection = selectedCount > 0;
  const objectMode = unit === "object";
  const sorts: Record<GallerySort, string> = {
    spatial: t("Spatial order", "空間順序"), outlier: t("Outlier score", "離群度"),
    disagreement: t("Label disagreement", "標籤分歧"), filename: t("Filename", "檔名"),
  };
  const { indices, visibleCount, sort, setSort, defaultMetric, scoreStatus, loadMore } = gallery;
  const visibleIndicesKey = indices.join(",");
  const visibleIndices = visibleIndicesKey ? visibleIndicesKey.split(",").map(Number) : [];

  useEffect(() => {
    if (!runId || !visibleIndices.length) {
      setCuratedIndices(new Set());
      return;
    }
    const controller = new AbortController();
    setCuratedIndices(new Set());
    void api.runCurationStatus(runId, visibleIndices, controller.signal)
      .then(({ in_curation }) => setCuratedIndices(new Set(in_curation)))
      .catch(() => { if (!controller.signal.aborted) setCuratedIndices(new Set()); });
    return () => controller.abort();
  }, [cartCount, runId, visibleIndicesKey]);
  const rankDescription = defaultMetric === "disagreement"
    ? t("Disagreement measures nearby label differences.", "分歧度反映鄰近樣本的標籤差異。")
    : t("Outlier scores measure distance from nearby records.", "離群度反映樣本與鄰近資料的距離。");
  const selectedLabel = objectMode ? t("Selected object thumbnails", "選取物件縮圖") : t("Selected image thumbnails", "選取影像縮圖");
  const rankedLabel = t("Default ranked thumbnails", "預設排序縮圖");
  return <section className="selection-gallery visualize-thumbnail-gallery" data-testid={hasSelection ? "selection-gallery" : "default-ranking-gallery"} aria-label={hasSelection ? selectedLabel : rankedLabel}>
    <div className="selection-gallery-heading">
      <strong>{hasSelection ? (objectMode ? t("Selected objects", "已選取物件") : t("Selected images", "已選取影像")) : rankedLabel}</strong>{hasSelection && <span>{selectedCount}</span>}
      {showSort && <label>{hasSelection ? t("Sort selected images", "選取影像排序") : t("Sort image thumbnails", "影像縮圖排序")}
        <select value={sort} onChange={(event) => setSort(event.target.value as GallerySort)}>
          {Object.entries(sorts).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
        </select>
      </label>}
    </div>
    {hasSelection ? <>
      <p className="selection-gallery-status" role="status" data-testid="selection-gallery-status">
        {t(`Showing ${indices.length} of ${visibleCount} · ${sorts[sort]}`, `顯示 ${indices.length}／${visibleCount} 筆・${sorts[sort]}`)}
        {visibleCount !== selectedCount && t(` · ${selectedCount} selected across all splits`, `・所有分割合計已選 ${selectedCount} 筆`)}
      </p>
      {scoreStatus !== "ready" && <p className="selection-gallery-status" role="status">
        {scoreStatus === "loading" ? t("Loading scores. Showing spatial order…", "正在載入分數，暫依空間順序顯示…")
          : t("Scores are unavailable. Showing spatial order.", "目前沒有可用分數，依空間順序顯示。")}
      </p>}
      <p className="selection-gallery-status">{t("Spatial order follows the scatter plot. Outlier and disagreement scores help prioritize review.", "空間順序依散點圖排列。離群度與標籤分歧分數可用來安排覆核順序。")}</p>
    </> : <p className="selection-gallery-status" role="status" data-testid="default-ranking-gallery-status">
      {indices.length > 0 ? <>{t(`No selection · Top ${indices.length} by ${sorts[defaultMetric]}`, `未選取・預設顯示${sorts[defaultMetric]}前 ${indices.length} 張`)} · {rankDescription}</>
        : scoreStatus === "loading" ? t("Loading ranked thumbnails…", "正在載入排序縮圖…") : t("No selection", "未選取")}
    </p>}
    {visibleCount > galleryCap && <p className="selection-gallery-status" data-testid="selection-gallery-cap">
      {t(`Preview limited to ${galleryCap}. Batch actions use all ${selectedCount} selected records.`, `預覽最多 ${galleryCap} 筆。批次操作會使用全部 ${selectedCount} 筆已選資料。`)}
    </p>}
    {indices.length > 0 ? <div className="selection-gallery-items">
      {indices.map((index) => {
        const record = records[index];
        const object = record.obj_index == null ? "" : t(` · Object ${record.obj_index + 1}`, `・物件 ${record.obj_index + 1}`);
        const inCuration = curatedIndices.has(index);
        return <button type="button" key={index} data-testid={hasSelection ? "selection-thumbnail" : "default-ranking-thumbnail"} data-index={index}
          aria-label={(inCuration ? t("Already in curation · ", "已加入策展清單・") : "") + t(`Open ${record.filename}`, `開啟 ${record.filename}`) + object}
          aria-pressed={selectedIndex === index} data-in-curation={inCuration || undefined} onClick={() => onOpen(index)}>
          <img src={localApiUrl(`/api/v1/runs/${encodeURIComponent(runId)}/images/${index}/${objectMode ? "crop" : "thumbnail"}`)} alt="" loading="lazy" />
          <span title={`${inCuration ? "✓ " : ""}${record.label} ｜ ${record.filename}${object}`}>{inCuration ? "✓ " : ""}{record.label}{object} ｜ {record.filename}</span>
        </button>;
      })}
    </div> : hasSelection && <p className="selection-gallery-status">{t("The current split has no selected records.", "目前的資料分割沒有已選取項目。")}</p>}
    {indices.length < visibleCount && <button className="workspace-secondary" type="button" onClick={loadMore} disabled={indices.length >= galleryCap}>
      {t(`Load more (+${pageSize})`, `載入更多（+${pageSize}）`)}
    </button>}
    <details className="selection-gallery-table" data-testid={hasSelection ? "selection-gallery-table" : "default-ranking-gallery-table"}>
      <summary>{t("Detailed table", "詳細表格")}</summary>
      <div className="selection-gallery-table-scroll" role="region" tabIndex={0} aria-label={hasSelection ? t("Selected records table", "選取紀錄表格") : t("Ranked records table", "排序紀錄表格")}>
        <table><thead><tr><th scope="col">{t("Index", "索引")}</th><th scope="col">{t("Filename", "檔名")}</th><th scope="col">{t("Class", "類別")}</th><th scope="col">{t("Split", "資料分割")}</th></tr></thead>
          <tbody>{indices.map((index) => <tr key={index}><td>{index}</td><td>{records[index].filename}</td><td>{records[index].label}</td><td>{records[index].split}</td></tr>)}</tbody>
        </table>
      </div>
    </details>
  </section>;
}

import { request } from "./api";

const path = "/api/v1/fp-reference-datasets";

export type AnnotationRole = "prediction" | "ground_truth";
export type ReferenceImportOptions = {
  case_intake?: boolean;
  annotation_role: AnnotationRole;
  annotation_format: "yolo" | "csv" | "json";
  coordinates: "normalized" | "pixels";
  box_format: "cxcywh" | "xyxy";
  class_map: Record<string, string>;
  field_map: Record<string, string>;
  pairings: Record<string, string>;
  annotation_roles: Record<string, AnnotationRole>;
};
export type ReferenceDatasetSummary = { id: string; name: string; created_at: string; image_count: number };
export type ReferenceImage = {
  id: string;
  name: string;
  sha256: string;
  size: [number, number];
  duplicate_of: string | null;
  annotation_name: string | null;
  annotation: {
    status: "missing" | "empty" | "provided" | "error";
    role: AnnotationRole;
    boxes: { class: string; box: [number, number, number, number]; score?: number }[];
    error: string | null;
  };
};
type ReferenceDatasetContents = { images: ReferenceImage[]; errors: { name: string; error: string }[]; unpaired: string[] };
export type ReferenceDataset = ReferenceDatasetSummary & ReferenceDatasetContents;
export type ReferenceDatasetPreview = ReferenceDatasetContents & { preview_id: string };

const previewPath = (previewId: string) => `${path}/previews/${encodeURIComponent(previewId)}`;
const datasetPath = (datasetId: string) => `${path}/${encodeURIComponent(datasetId)}`;
const apiBase = () => window.NATIVEAPP_LOCAL_API || "";

export const referenceDatasetApi = {
  list: () => request<{ items: ReferenceDatasetSummary[] }>(path),
  get: (datasetId: string) => request<ReferenceDataset>(datasetPath(datasetId)),
  async preview(files: File[], options: ReferenceImportOptions): Promise<ReferenceDatasetPreview> {
    const body = new FormData();
    files.forEach((file) => body.append("files", file, file.webkitRelativePath || file.name));
    body.append("options", JSON.stringify(options));
    const response = await fetch(`${apiBase()}${path}/previews`, { method: "POST", body });
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const fallback = document.documentElement.lang === "en" ? "Dataset import failed" : "無法匯入資料集";
      const message = [data?.message, data?.detail].find((value): value is string => typeof value === "string" && Boolean(value.trim()));
      throw new Error(message ?? `${fallback}（${response.status}）`);
    }
    return data;
  },
  save: (previewId: string, name: string) =>
    request<ReferenceDataset>(previewPath(previewId), { method: "POST", body: JSON.stringify({ name }) }),
  discard: (previewId: string) => request<null>(previewPath(previewId), { method: "DELETE" }),
  previewImage: (previewId: string, imageId: string) =>
    `${apiBase()}${previewPath(previewId)}/images/${encodeURIComponent(imageId)}`,
  datasetImage: (datasetId: string, imageId: string) =>
    `${apiBase()}${datasetPath(datasetId)}/images/${encodeURIComponent(imageId)}`,
};

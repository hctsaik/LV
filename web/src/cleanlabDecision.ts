import type { CleanLabDecision } from "./api";

export function decisionText(decision: CleanLabDecision | null | undefined, t: (en: string, zh: string) => string) {
  if (decision === "accept_suggestion") return t("Accepted suggestion", "接受建議");
  if (decision === "keep_original") return t("Kept original label", "保留原標籤");
  if (decision === "relabel") return t("Relabeled", "改標");
  if (decision === "defer") return t("Deferred for review", "留待覆核");
  if (decision === "exclude") return t("Excluded", "已排除");
  return t("Not reviewed", "未覆核");
}

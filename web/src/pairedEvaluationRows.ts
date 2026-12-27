import type { FalsePositiveEvaluation } from "./api";

export type Decision = "correct" | "miss" | "false_alarm" | "abstain" | "unknown";

function decision(truth: unknown, prediction: unknown): Decision {
  if (truth !== "normal" && truth !== "defect") return "unknown";
  if (!prediction || typeof prediction !== "object") return "unknown";
  if ("decision" in prediction && prediction.decision === "abstain") return "abstain";
  if (!("alarm" in prediction) || typeof prediction.alarm !== "boolean") return "unknown";
  if (prediction.alarm === (truth === "defect")) return "correct";
  return prediction.alarm ? "false_alarm" : "miss";
}

function change(before: Decision, after: Decision): "review" | "stable" | "regression" | "recovered" | "persistent" {
  if ([before, after].some(value => value === "abstain" || value === "unknown")) return "review";
  if (before === "correct") return after === "correct" ? "stable" : "regression";
  return after === "correct" ? "recovered" : "persistent";
}

export function compareImages(evaluation: Pick<FalsePositiveEvaluation, "per_image">) {
  return evaluation.per_image.map(item => {
    const before = decision(item.truth, item.baseline);
    const after = decision(item.truth, item.candidate);
    return {
      id: String(item.id ?? ""), sha: String(item.sha256 ?? ""),
      group: String(item.group_id ?? ""), truth: String(item.truth ?? ""),
      before, after, change: change(before, after),
    };
  });
}

export type ComparedImage = ReturnType<typeof compareImages>[number];

// Keep arbitrary group names, user-entered IDs, free text, paths and model names
// local. The full content hash is searchable in the original LV evaluation.
function identifier(input: unknown) {
  return typeof input === "string" && /^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/.test(input) ? input : "";
}

export function comparisonCsv(evaluation: FalsePositiveEvaluation, rows: ComparedImage[]) {
  const profile = (p: FalsePositiveEvaluation["baseline_profile"]) =>
    p ? [identifier(p.id), Number.isInteger(p.revision) ? p.revision : "", identifier(p.asset_sha256)]
      : ["", "", ""];
  const context = [
    identifier(evaluation.id), identifier(evaluation.dataset_fingerprint),
    ["independent", "case_regression"].includes(String(evaluation.manifest.purpose))
      ? String(evaluation.manifest.purpose) : "unknown",
    ...profile(evaluation.baseline_profile), ...profile(evaluation.candidate_profile),
  ];
  const columns = [
    "evaluation_id", "dataset_fingerprint", "purpose",
    "baseline_profile_id", "baseline_revision", "baseline_asset_sha256",
    "candidate_profile_id", "candidate_revision", "candidate_asset_sha256",
    "image_id", "truth", "baseline_result", "candidate_result", "transition", "image_count",
  ];
  return [columns, ...rows.map(row => [
    ...context, identifier(row.sha),
    row.truth === "normal" || row.truth === "defect" ? row.truth : "unknown",
    row.before, row.after, row.change, 1,
  ])].map(row => row.join(",")).join("\r\n") + "\r\n";
}

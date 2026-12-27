import assert from "node:assert/strict";
import { test } from "node:test";
import { compareImages, comparisonCsv } from "../web/src/pairedEvaluationRows.ts";

test("paired image transitions keep abstentions out of recoveries and flag new misses", () => {
  const normal = { alarm: false };
  const alarm = { alarm: true };
  const refuse = { alarm: false, decision: "abstain" };
  const rows = compareImages({ per_image: [
    { truth: "defect", baseline: alarm, candidate: normal },
    { truth: "normal", baseline: normal, candidate: alarm },
    { truth: "normal", baseline: alarm, candidate: refuse },
    { truth: "defect", baseline: normal, candidate: normal },
    { truth: "defect", baseline: normal, candidate: alarm },
    { truth: "normal", baseline: normal, candidate: normal },
    { truth: "normal", baseline: normal },
  ] });
  assert.deepEqual(rows.map(row => row.change),
    ["regression", "regression", "review", "persistent", "recovered", "stable", "review"]);
  assert.deepEqual(rows.map(row => row.after),
    ["miss", "false_alarm", "abstain", "miss", "correct", "correct", "unknown"]);
});

test("CSV keeps the full lookup key and model revisions, without user text or local paths", () => {
  const profile = { id: "model_001", name: "/private/example", revision: 4, asset_sha256: "a".repeat(64) };
  const evaluation = {
    id: "evaluation_001", dataset_fingerprint: "b".repeat(64),
    manifest: { purpose: "case_regression" }, baseline_profile: profile, candidate_profile: profile,
    per_image: [{ id: "=unsafe()", group_id: "/private/group", sha256: "c".repeat(64),
      truth: "defect", baseline: {alarm: true}, candidate: {alarm: false} }],
  };
  const csv = comparisonCsv(evaluation, compareImages(evaluation));
  assert.match(csv, /case_regression,model_001,4,/);
  assert.match(csv, /c{64},defect,correct,miss,regression,1/);
  assert.doesNotMatch(csv, /private|unsafe|inferred_at/);
});

test("evaluations without saved profiles preserve the CSV column positions", () => {
  const evaluation = {
    id: "eval", manifest: { purpose: "independent" }, dataset_fingerprint: "d",
    per_image: [{ sha256: "a".repeat(64), truth: "normal", baseline: { alarm: false }, candidate: { alarm: true } }],
  };
  const rows = compareImages(evaluation);
  const fields = () => comparisonCsv(evaluation, rows).split("\r\n")[1].split(",");
  assert.deepEqual(fields().slice(3, 10), ["", "", "", "", "", "", "a".repeat(64)]);
  evaluation.candidate_profile = { id: "candidate", revision: 2, asset_sha256: "b".repeat(64) };
  assert.deepEqual(fields().slice(3, 10), ["", "", "", "candidate", "2", "b".repeat(64), "a".repeat(64)]);
});

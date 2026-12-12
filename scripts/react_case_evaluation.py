"""Durable evaluation of two model revisions against the same images."""
import copy
import hashlib
from pathlib import Path
from fp_case_store import FalsePositiveCaseStore
from fp_external_evaluation import (
    case_content_hashes, evaluation_runtime_config, paired_evaluation, validate_evaluation_manifest,
)
from fp_external_models import ExternalModelRegistry
from fp_reference_evaluation import ReferenceEvaluationSelection, resolve_reference_evaluation


TASK = "react_case_evaluation"


def _model_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_case_evaluation(store, model_registry, reference_registry, case_id, request):
    if (request.manifest is None) == (request.reference_dataset is None):
        raise ValueError("請選擇已覆核的資料集或提供一份進階 JSON 清單。")
    if request.reference_dataset is not None and request.base_dir.strip():
        raise ValueError("已保存資料集會使用原本的影像，不需要另設基準資料夾。")
    selection = request.reference_dataset
    manifest = resolve_reference_evaluation(reference_registry, selection) if selection else request.manifest
    snapshot, fingerprint = validate_evaluation_manifest(manifest, store, request.base_dir or None)
    profiles = []
    case_configs = []
    case = store.load(case_id)
    for profile_id, revision in ((request.baseline_profile_id, request.baseline_profile_revision),
                                 (request.candidate_profile_id, request.candidate_profile_revision)):
        if request.model_source == "case":
            role = "baseline" if not profiles else "candidate"
            config = copy.deepcopy((case.get("runtime_profiles") or {}).get(role))
            if not isinstance(config, dict):
                raise ValueError(f"案件未保存{role}模型設定。")
            path = Path(config.get("model_path") or "").expanduser()
            if path.suffix.lower() != ".onnx" or not path.is_file():
                raise ValueError(f"案件的 {role} ONNX 模型無法讀取。")
            sha = _model_sha(path)
            profiles.append({"id": f"case:{role}", "revision": 1, "name": f"案件{'改善前' if role == 'baseline' else '改善後'}設定", "asset_sha256": sha})
            case_configs.append(config)
            continue
        profile = model_registry.get(profile_id, revision)
        profiles.append({"id": profile["id"], "revision": profile["revision"], "name": profile["name"],
                         "asset_sha256": profile["asset"]["sha256"]})
    return {
        "case_id": case_id, "case_revision": request.expected_revision, "profiles": profiles,
        "case_configs": case_configs,
        "manifest": snapshot, "dataset_fingerprint": fingerprint,
        "reference_dataset": selection.model_dump(mode="json") if selection else None,
        "policy": request.model_dump(include={"min_support", "max_miss_increase", "min_fp_reduction"}),
    }


def check_evaluation_input(store, reference_registry, payload):
    manifest = payload["manifest"]
    if selection := payload["reference_dataset"]:
        manifest = resolve_reference_evaluation(reference_registry, ReferenceEvaluationSelection.model_validate(selection))
    snapshot, fingerprint = validate_evaluation_manifest(manifest, store)
    if fingerprint != payload["dataset_fingerprint"]:
        raise ValueError("評估資料已變更，請重新核對並建立評估清單。")
    return snapshot


def evaluate(store, model_registry, reference_registry, case, payload, *, progress=None):
    manifest = check_evaluation_input(store, reference_registry, payload)
    configs = []
    for index, known in enumerate(payload["profiles"]):
        if known["id"].startswith("case:"):
            config = payload["case_configs"][index]
            if _model_sha(config["model_path"]) != known["asset_sha256"]:
                raise ValueError("案件模型檔案已變更，請重新確認設定。")
            configs.append(config)
            continue
        profile = model_registry.get(known["id"], known["revision"])
        if profile["asset"]["sha256"] != known["asset_sha256"]:
            raise ValueError("模型版本的權重已變更，請重新選擇評估模型。")
        configs.append(evaluation_runtime_config(model_registry, known["id"], known["revision"]))
    evaluation = paired_evaluation(
        case, store, *configs, manifest, **payload["policy"],
        baseline_profile=payload["profiles"][0], candidate_profile=payload["profiles"][1], progress=progress,
    )
    for role, known in zip(("baseline", "candidate"), payload["profiles"]):
        identity = evaluation.get(f"{role}_identity") or {}
        contract = identity.get("contract") or {}
        if contract and contract.get("model_sha256") != known["asset_sha256"]:
            raise ValueError("評估執行時的模型指紋與選取版本不一致，請重新評估。")
    if evaluation["dataset_fingerprint"] != payload["dataset_fingerprint"]:
        raise ValueError("評估資料已變更，請重新核對並建立評估清單。")
    return evaluation


def work(payload, context):
    from fp_reference_datasets import ReferenceDatasetRegistry

    context.progress(0, "核對評估清單與模型設定")
    store = FalsePositiveCaseStore(context.workspace_root)
    case = store.load(payload["case_id"])
    evaluation = evaluate(
        store, ExternalModelRegistry(store.root), ReferenceDatasetRegistry(store), case, payload,
        progress=lambda done, total: context.progress(done / total, f"比較改善前後模型 {done}/{total}"),
    )
    evidence = next(row for row in case["evidence"] if row["id"] == evaluation["evidence_id"])
    return {"evaluation": evaluation, "evidence": evidence}


def attach_result(store, case, payload, result):
    evaluation, evidence = result["evaluation"], result["evidence"]
    if any(row["id"] == evaluation["id"] for row in case.get("evaluations", [])):
        return False
    if (evaluation["dataset_fingerprint"] != payload["dataset_fingerprint"]
            or [evaluation["baseline_profile"], evaluation["candidate_profile"]] != payload["profiles"]
            or evidence["id"] != evaluation["evidence_id"]
            or evidence["evaluation_id"] != evaluation["id"]):
        raise ValueError("評估結果的清單或模型身分不一致。")
    manifest = evaluation["manifest"]
    if manifest["purpose"] == "independent":
        overlap = case_content_hashes(store).intersection(row["sha256"] for row in manifest["items"])
        if overlap:
            raise ValueError("獨立資料在工作期間已與案件資料重疊，請重新建立評估清單。")
    case.setdefault("evaluations", []).append(evaluation)
    case.setdefault("evidence", []).append(evidence)
    return True

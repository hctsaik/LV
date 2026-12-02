"""Saved comparison searches for false-positive cases."""
from fp_case_search import search_case
from fp_case_store import FalsePositiveCaseStore
from fp_reference_datasets import ReferenceDatasetRegistry
from react_detector_attribution import resolve_target, target_identity
from react_detector_heatmap_region import validate_heatmap_search


TASK = "react_case_comparison"


def comparison_target(store, case, item_id, evidence_id):
    try:
        item, source, _, _ = resolve_target(case, item_id)
    except KeyError as exc:
        raise ValueError(exc.args[0]) from exc
    store.image_path(source)
    return {
        "identity": target_identity(item, source),
        "item_id": item_id,
        "source_sha256": source["sha256"],
        "roi": list(item["roi"]),
        "attribution": validate_heatmap_search(store, case, item_id, evidence_id),
    }


def load_datasets(registry, ids):
    datasets = {}
    for category, dataset_id in ids.items():
        try:
            datasets[category] = registry.load(dataset_id)
        except (KeyError, ValueError) as exc:
            raise ValueError("找不到所選的對照資料集，請重新選擇。") from exc
    return datasets


def validate_target(store, case, payload):
    if comparison_target(store, case, payload["item_id"], payload["attribution_evidence_id"]) != payload["target"]:
        raise ValueError("搜尋起點已變更，請重新選擇區域後搜尋。")


def work(payload, context):
    context.progress(0, "讀取搜尋來源與本機模型")
    store = FalsePositiveCaseStore(context.workspace_root)
    case = store.load(payload["case_id"])
    validate_target(store, case, payload)
    datasets = load_datasets(ReferenceDatasetRegistry(store), payload["datasets"])
    return search_case(
        case, payload["item_id"], store, **payload["settings"], datasets=datasets, record_result=False,
        progress=lambda done, total: context.progress(done / total, f"搜尋對照 {done}/{total}"),
    )

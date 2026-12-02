"""Verify heatmap comparison source identity and durable attribution lineage."""

from copy import deepcopy

import pytest

from fp_case_region_revision import RegionRevisionRequest, revise_region
from fp_case_store import FalsePositiveCaseStore
from react_detector_attribution import bind_detection, target_identity
from react_detector_heatmap_region import (
    prepare_heatmap_comparison,
    record_heatmap_search,
    validate_heatmap_search,
)
from test_react_detector_attribution import png_bytes


@pytest.fixture
def detector_case(tmp_path):
    store = FalsePositiveCaseStore(tmp_path / "cases")
    source = store.ingest(png_bytes(), "source.png", "original")
    case = store.create(source, "熱圖對照")
    box = {"class": "scratch", "score": 0.8, "box": [0.4, 0.4, 0.7, 0.8], "output_index": 12}
    run = {"id": "run_test", "profile_id": "profile_test", "profile_revision": 2, "source_id": source["id"],
           "source_context_id": source["sha256"], "prediction": {"detections": [box]}}
    case["external_runs"].append(run)
    target, _ = bind_detection(store, case, run, 12, "scratch")
    report = {
        "id": "heatmap_first", "case_id": case["id"], "item_id": target["id"], "run_id": run["id"],
        "source_id": source["id"], "source_sha256": source["sha256"], "profile_id": run["profile_id"],
        "profile_revision": 2, "target_identity": target_identity(target, source), "correspondence": {},
    }
    return store, case, source, target, report


def test_heatmap_region_reuses_coordinates_without_losing_either_attribution(detector_case):
    store, case, source, target, report = detector_case
    roi = [0.1, 0.15, 0.25, 0.3]
    first, changed = prepare_heatmap_comparison(store, case, target["id"], "job_first", report, "a" * 64, roi)
    assert changed and first["item_id"] != target["id"]
    drawn = case["items"][1]
    assert drawn["roi"] == roi and drawn["origin"] == "cam_region" and drawn["source_id"] == source["id"]
    assert drawn["review"]["verdict"] == "pending" and "external_target" not in drawn
    assert target["roi"] == [0.4, 0.4, 0.7, 0.8] and target["external_target"]["output_index"] == 12
    unchanged_case = deepcopy(case)
    repeat, changed = prepare_heatmap_comparison(store, case, target["id"], "job_first", report, "a" * 64, roi)
    assert repeat == first and not changed and case == unchanged_case

    report = {**report, "id": "heatmap_second"}
    second, changed = prepare_heatmap_comparison(store, case, target["id"], "job_second", report, "b" * 64, roi)
    assert changed and second["item_id"] == first["item_id"] and len(case["items"]) == 2
    assert second["region_evidence_id"] != first["region_evidence_id"]
    assert second["attribution_evidence_id"] != first["attribution_evidence_id"]
    assert drawn["evidence_id"] == second["region_evidence_id"]

    # Existing cases may use either evidence shape. The explicit first reference
    # still follows its own record after a second heatmap reuses the geometry.
    first_link = next(row for row in case["evidence"] if row["id"] == first["region_evidence_id"])
    first_link["details"] = {key: first_link.pop(key) for key in ("item_id", "roi", "attribution_evidence_id")}
    association = validate_heatmap_search(store, case, drawn["id"], first["attribution_evidence_id"])
    assert association["region_evidence_id"] == first["region_evidence_id"]
    search = {"id": "search_test", "query_item_id": drawn["id"], "query_sha256": source["sha256"], "query_roi": roi}
    search_row = {"id": "e_search", "role": "lv_auxiliary", "search_id": search["id"]}
    unrelated = {"id": "e_else", "role": "lv_auxiliary", "search_id": "unrelated"}
    case["evidence"].extend((search_row, unrelated))
    record_heatmap_search(case, search, association)
    assert search["attribution_evidence_id"] == first["attribution_evidence_id"]
    assert search_row["region_evidence_id"] == first["region_evidence_id"]
    assert "attribution_evidence_id" not in unrelated


def test_heatmap_comparison_guards_overlay_region_and_current_source(detector_case):
    store, case, source, target, report = detector_case
    result, changed = prepare_heatmap_comparison(store, case, target["id"], "job_first", report, "a" * 64, None)
    assert changed and result["item_id"] == target["id"] and result["region_evidence_id"] is None
    assert len(case["attributions"]) == 1 and len(case["items"]) == 1
    evidence = result["attribution_evidence_id"]
    assert validate_heatmap_search(store, case, target["id"], evidence)["query_roi"] == target["roi"]
    before = deepcopy(case)
    with pytest.raises(ValueError, match="指紋不符"):
        prepare_heatmap_comparison(store, case, target["id"], "job_first", report, "b" * 64, None)
    with pytest.raises(ValueError, match="右下座標"):
        prepare_heatmap_comparison(store, case, target["id"], "job_first", report, "a" * 64, [0.2, 0.5, 0.2, 0.8])
    assert case == before
    with pytest.raises(ValueError, match="找不到此案件"):
        validate_heatmap_search(store, case, target["id"], "e_fabricated")
    manual = store.add_region(case, source["id"], [0.1, 0.2, 0.3, 0.5], "手動區域")
    with pytest.raises(ValueError, match="關聯已變更"):
        validate_heatmap_search(store, case, manual["id"], evidence)

    target["roi"] = [0.2, 0.2, 0.7, 0.8]
    with pytest.raises(ValueError, match="模型框或來源影像已變更"):
        validate_heatmap_search(store, case, target["id"], evidence)
    target["roi"] = before["items"][0]["roi"]
    store.image_path(source).write_bytes(b"different bytes")
    with pytest.raises(ValueError, match="影像副本指紋不符"):
        prepare_heatmap_comparison(store, case, target["id"], "job_first", report, "a" * 64, None)


def test_revised_heatmap_region_requires_fresh_link_and_keeps_old_evidence(detector_case):
    store, case, source, target, report = detector_case
    roi = [0.1, 0.15, 0.25, 0.3]
    linked, _ = prepare_heatmap_comparison(store, case, target["id"], "job_first", report, "a" * 64, roi)
    drawn_id = linked["item_id"]
    attribution_id = linked["attribution_evidence_id"]
    first_link = deepcopy(next(row for row in case["evidence"] if row["id"] == linked["region_evidence_id"]))

    for operation in ("withdraw", "restore"):
        revise_region(case, drawn_id, RegionRevisionRequest(expected_revision=case["revision"],
                                                              operation=operation, reason="再次檢查"))
    with pytest.raises(ValueError, match="關聯已變更"):
        validate_heatmap_search(store, case, drawn_id, attribution_id)
    fresh, changed = prepare_heatmap_comparison(store, case, target["id"], "job_first", report, "a" * 64, roi)
    assert changed and fresh["item_id"] == drawn_id and fresh["region_evidence_id"] != first_link["id"]
    assert validate_heatmap_search(store, case, drawn_id, attribution_id)["region_evidence_id"] == fresh["region_evidence_id"]
    assert next(row for row in case["evidence"] if row["id"] == first_link["id"]) == first_link

    derived_search = {"id": "search_derived", "query_item_id": drawn_id, "query_sha256": source["sha256"], "query_roi": roi}
    evidence = {"id": "e_derived", "role": "lv_auxiliary", "search_id": derived_search["id"]}
    case["evidence"].append(evidence)
    record_heatmap_search(case, derived_search, validate_heatmap_search(store, case, drawn_id, attribution_id))
    case["searches"].append(derived_search)
    case["claims"].append({"id": "claim_derived", "refs": [evidence["id"]]})
    revise_region(case, target["id"], RegionRevisionRequest(expected_revision=case["revision"], operation="withdraw", reason="重取來源"))
    assert derived_search["query_revision_stale"] and case["claims"][-1]["needs_review"]

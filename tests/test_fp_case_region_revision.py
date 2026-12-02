from __future__ import annotations

import copy
import io
from threading import RLock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from fp_case_region_revision import case_region_revision_router
from fp_case_search import add_candidate
from fp_case_review import review_candidate
from fp_case_store import FalsePositiveCaseStore
from react_detector_attribution import attach_case_evidence, resolve_target, target_identity


def sample():
    output = io.BytesIO()
    Image.new("RGB", (24, 16), (20, 55, 120)).save(output, format="PNG")
    return output.getvalue()


def stored_case(tmp_path):
    store = FalsePositiveCaseStore(tmp_path)
    source = store.ingest(sample(), "樣本.png", "original")
    case = store.create(source, "案件修正")
    item = store.add_region(case, source["id"], [.12, .22, .8, .9], "刮痕", .7)
    item["external_target"] = {"run_id": "run_x", "output_index": 0, "class": "刮痕"}
    store.review_region(case, item["id"], "defect", "甲", "原覆核依據")
    case["evidence"].extend([
        {"id": "e_legacy", "role": "external_run", "details": {"item_id": item["id"]}},
        {"id": "e_search", "role": "lv_auxiliary", "query_item_id": item["id"]},
        {"id": "e_other", "role": "source", "source_id": source["id"]},
    ])
    for evidence_id in (item["evidence_id"], "e_legacy", "e_search", "e_other"):
        case["claims"].append({"id": "claim_" + evidence_id, "refs": [evidence_id]})
    case["searches"] = [{"id": "search_1", "query_item_id": item["id"], "query_roi": list(item["roi"]), "groups": {}}]
    app = FastAPI()
    app.include_router(case_region_revision_router(store, RLock()))
    return TestClient(app), store, store.save(case), item, source


def mutate(client, case, item_id, operation, *, kind="regions", reason="客戶補充", **fields):
    path = f"/api/v1/fp-cases/{case['id']}/{kind}/{item_id}/revision"
    payload = {"expected_revision": case["revision"], "operation": operation, "reason": reason, **fields}
    return client.patch(path, json=payload)


def test_revision_preserves_evidence_and_blocks_old_target_even_after_revert(tmp_path):
    client, store, case, item, source = stored_case(tmp_path)
    item_id = item["id"]
    original = copy.deepcopy(case)
    original_identity = target_identity(item, source)
    assert mutate(client, case, item_id, "revise", reason="  ").status_code == 422
    assert mutate(client, case, item_id, "revise", roi=[.5, .5, .25, .8]).status_code == 422
    assert mutate(client, case, item_id, "restore").status_code == 422
    assert store.load(case["id"]) == original

    response = mutate(client, case, item_id, "revise", roi=[.2, .25, .7, .85], label="折痕")
    assert response.status_code == 200, response.text
    updated = response.json()["case"]
    assert updated["revision"] == original["revision"] + 1
    corrected = updated["items"][0]
    assert corrected["label"] == "折痕" and corrected["review"]["verdict"] == "pending"
    assert corrected["review"]["reviewer"] == "" and "external_target" not in corrected
    assert target_identity(corrected, source) != original_identity
    assert updated["region_history"][0]["item"] == original["items"][0]
    assert updated["evidence"][:-1] == original["evidence"]
    assert updated["evidence"][-1]["before"] == original["items"][0]
    assert updated["evidence"][-1]["operation"] == "revise" and "asset" not in response.text
    assert [claim.get("needs_review", False) for claim in updated["claims"]] == [True, True, True, False]
    assert updated["searches"][0]["query_revision_stale"]
    with pytest.raises(ValueError, match="重新搜尋"):
        add_candidate(updated, "search_1", "anything", "normal")
    conflict = mutate(client, case, item_id, "withdraw")
    assert conflict.status_code == 409 and conflict.json()["detail"]["code"] == "CASE_REVISION_CONFLICT"

    withdrawn = mutate(client, updated, item_id, "withdraw").json()["case"]
    assert withdrawn["items"][0]["withdrawn"]
    with pytest.raises(KeyError, match="已撤回"):
        resolve_target(withdrawn, item_id)
    with pytest.raises(ValueError, match="已撤回"):
        store.review_region(withdrawn, item_id, "normal", "乙", "舊連結")
    restored = mutate(client, withdrawn, item_id, "restore").json()["case"]
    assert not restored["items"][0]["withdrawn"]
    assert restored["items"][0]["review"]["verdict"] == "pending"
    assert restored["items"][0]["region_version"] == 3
    assert "external_target" not in restored["items"][0]
    restored = mutate(client, restored, item_id, "revise", roi=item["roi"], label=item["label"]).json()["case"]
    restored["items"][0]["external_target"] = item["external_target"]
    assert target_identity(restored["items"][0], source) != original_identity
    with pytest.raises(ValueError, match="案件區域已變更"):
        attach_case_evidence(restored, {"item_id": item_id, "target_identity": original_identity}, "old overlay")
    assert [event["operation"] for event in restored["region_history"]] == ["revise", "withdraw", "restore", "revise"]


def test_candidate_rectangle_bound_to_search_and_restore_needs_new_review(tmp_path):
    client, store, case, item, source = stored_case(tmp_path)
    candidate_id = "candidate_1"
    case["candidates"].append({"id": candidate_id, "source": source, "roi": [.1, .2, .5, .7],
                               "evidence_id": "e_search", "reference_category": "normal"})
    review_candidate(case, candidate_id, "normal", "陳", "參照覆核")
    case = store.save(case)
    assert mutate(client, case, candidate_id, "revise", kind="candidates", roi=[0, 0, 1, 1]).status_code == 422
    result = mutate(client, case, candidate_id, "revise", kind="candidates", label="補充名稱")
    assert result.status_code == 200, result.text
    updated = result.json()["case"]
    assert updated["candidates"][0]["roi"] == [.1, .2, .5, .7]
    assert updated["candidates"][0]["review"]["verdict"] == "pending"
    assert updated["region_history"][-1]["item"]["review"]["verdict"] == "normal"
    assert next(claim for claim in updated["claims"] if claim["id"] == "claim_e_search")["needs_review"]
    assert not updated["searches"][0].get("query_revision_stale")
    updated = store.load(case["id"])
    updated["claims"].append({"id": "newer_claim", "refs": ["e_search"]})
    updated = store.save(updated)
    withdrawn = mutate(client, updated, candidate_id, "withdraw", kind="candidates").json()["case"]
    assert withdrawn["claims"][-1]["needs_review"]
    with pytest.raises(ValueError, match="已撤回"):
        review_candidate(withdrawn, candidate_id, "normal", "乙", "舊連結")
    restored = mutate(client, withdrawn, candidate_id, "restore", kind="candidates").json()["case"]
    assert restored["candidates"][0]["review"]["verdict"] == "pending"
    assert not restored["candidates"][0]["withdrawn"]
    assert [entry["operation"] for entry in restored["region_history"]] == ["revise", "withdraw", "restore"]


def test_restoring_original_conflicts_with_active_duplicate(tmp_path):
    client, store, case, item, source = stored_case(tmp_path)
    withdrawn = mutate(client, case, item["id"], "withdraw").json()["case"]
    mutable = store.load(case["id"])
    assert mutable["revision"] == withdrawn["revision"]
    store.add_region(mutable, source["id"], item["roi"], item["label"])
    created = store.save(mutable)
    assert mutate(client, created, item["id"], "restore").status_code == 422
    assert store.load(created["id"]) == created

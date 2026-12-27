"""Reconcile actual receipts across the four applications without retaining private paths."""

import hashlib
import json
from pathlib import Path


def reconcile(folder: Path):
    def read(stem):
        return json.loads((folder / (stem + ".json")).read_bytes())

    if not __debug__:
        raise RuntimeError("This verifier requires assertions")
    first, second, third = [read(f"s{i}") for i in range(1, 4)]
    native = [read(f"native{i}") for i in range(1, 4)]
    assert [s["number"] for s in native] == [1, 2, 3]
    assert [s["count"] for s in native] == [2, 2, 2]
    assert (
        native[2]["before"] == native[0]["id"] and native[2]["after"] == native[1]["id"]
    )
    assert second["parent"] == first["revision"] == third["restored_from"]
    assert third["parent"] == second["revision"] and third["items"] == first["items"]
    assert all(
        v["name"].endswith(s["revision"]) for v, s in zip(native[1:], (second, third))
    )
    partial = read("partial")
    review = read("review")
    receipt = read("receipt")
    assert partial["task_id"] == review["task_id"] == second["batches"][0]["task_id"]
    assert second["batches"][0]["receipt"] == receipt
    assert review["items"][0] == partial["items"][0]
    assert partial["items"][1]["status"] == "cancelled"
    assert partial["items"][1]["attempt_id"] != review["items"][1]["attempt_id"]
    assert second["revision"] == receipt["revision"]
    mapping = {r["item_id"]: r for r in receipt["mapping"]}
    viewer = {row["sourceName"]: row for row in read("evidenceFinal")["items"]}
    linked = []
    for src in first["items"]:
        name = src["relative"].removeprefix("images/train/")
        task = viewer[name]
        assert src["sha256"] == task["sourceSha256"]
        assert task["run"]["originalDetections"] == (
            [
                dict(
                    xyxy=[10.4, 20.8, 110.1, 80.2],
                    label="defect",
                    score=0.91,
                    roi=[10, 20, 111, 81],
                )
            ]
            if src["route"] == "revise"
            else []
        )
        decisions = {r["transferId"]: r["status"] for r in task["decisions"]}
        trace = []
        for attempt in task["attempts"]:
            transfer = attempt["transferId"]
            status = decisions.get(transfer, attempt["status"])
            link = dict(attempt=transfer, status=status)
            if status != "cancelled":
                label = (
                    "rejectA"
                    if status == "rejected"
                    else ("acceptA" if task["base"] else "acceptB")
                )
                response = read(label)
                assert response["annotation"]["imagePath"] == transfer + ".png"
                link["candidate"] = response["candidate_id"]
            trace.append(link)
        assert [t["status"] for t in trace] == (
            ["rejected", "accepted"] if task["base"] else ["cancelled", "accepted"]
        )
        row = mapping[src["item_id"]]
        assert row["attempt_id"] == trace[-1]["attempt"]
        linked.append(
            dict(
                relative=src["relative"],
                sha256=src["sha256"],
                task=task["taskId"],
                attempts=trace,
                mapping=row,
            )
        )
    assert len(linked) == len(mapping) == len(viewer) == 2
    summary = dict(
        batch=review["task_id"],
        items=linked,
        versions=[
            dict(number=v["number"], native=v["id"], lv=s["revision"])
            for v, s in zip(native, (first, second, third))
        ],
        native_diff=read("native-diff"),
        archive_sha256=hashlib.sha256(
            (folder / "accepted.zip").read_bytes()
        ).hexdigest(),
    )
    (folder / "crosswalk.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary

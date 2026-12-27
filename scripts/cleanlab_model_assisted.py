"""Local grouped out-of-fold label scoring. No filesystem or review-store writes."""
from __future__ import annotations

import hashlib
import json
import re
import warnings
from dataclasses import dataclass

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold


ALGORITHM = "grouped-logistic-v1"
TRAIN = {"train", "training"}
HELD_OUT = {"val", "valid", "validation", "test", "testing"}


class ModelInputError(ValueError):
    def __init__(self, code, message, count=None):
        self.code = code
        self.count = count
        super().__init__(message)


@dataclass(frozen=True)
class ModelInputs:
    snapshot_id: str
    scope: str
    indices: np.ndarray
    ids: np.ndarray
    groups: np.ndarray
    labels: np.ndarray
    classes: np.ndarray
    features: np.ndarray
    feature_hash: str
    folds: tuple
    excluded: dict


def training_mask(records, groups, scope):
    splits = [str(row.get("split") or "").strip().lower() for row in records]
    unique = set(splits)
    if scope == "confirmed_unsplit":
        if len(unique) != 1 or unique & (TRAIN | HELD_OUT):
            raise ModelInputError("INVALID_SCOPE", "Only a single unrecognized split can be confirmed.")
        training = np.ones(len(splits), dtype=bool)
    elif scope == "train_only" and unique & TRAIN:
        training = np.array([split in TRAIN for split in splits])
    elif scope == "train_only" and len(unique) == 1 and not unique & HELD_OUT:
        raise ModelInputError("CONFIRM_UNSPLIT", "Please confirm that the dataset has no held-out data.")
    else:
        raise ModelInputError("NO_TRAIN", "Include a train split. Validation and test data cannot be scored.")
    duplicate = training & np.isin(groups, groups[~training])
    return training & ~duplicate, {"non_training": int((~training).sum()),
                                   "cross_split_duplicate": int(duplicate.sum())}


def declared_overlap(run):
    """Discovery deduplicates paths. Recheck explicit YAML membership before training."""
    from yolo_layout import _yaml_images, load_dataset_yaml
    if run.get("mode") != "detector":
        return set()
    training, held = set(), set()
    for root in (run.get("_cleanlab_inventory") or {}).get("roots", []):
        config_path = root / "data.yaml"
        if not config_path.is_file() or config_path.resolve() != config_path:
            continue
        config = load_dataset_yaml(config_path)
        for split in ("train", "val", "test"):
            if split in config:
                paths = training if split == "train" else held
                spec = {"path": config.get("path"), split: config[split]}
                paths.update(p.resolve() for p, _ in _yaml_images(spec, root))
    return training & held


def prepare_inputs(run, features, identity, *, scope, reviews=None):
    if declared_overlap(run):
        raise ModelInputError("NO_TRAIN", "Overlapping train and held-out paths in data.yaml · 訓練與保留集路徑重疊，請先修正分割。")
    if (run["mode"], run["unit"]) not in {("classifier", "image"), ("detector", "object")}:
        raise ModelInputError("OBJECT_REQUIRED", "Use object mode for detection data.")
    records = run["records"]
    n = len(records)
    lookup = identity["record_ids"]
    groups = np.asarray(run["_source_sha256"], dtype=str)
    if (len(lookup) != n or set(lookup.values()) != set(range(n)) or len(groups) != n
            or any(not re.fullmatch("[0-9a-f]{64}", sha) for sha in groups)
            or any(not re.fullmatch("[0-9a-f]{64}", rid) for rid in lookup)):
        raise ModelInputError("INVALID_IDENTITY", "Every record needs a unique ID and a valid image hash.")
    selected, excluded = training_mask(records, groups, scope)
    reviews = reviews or {}
    if reviews:
        excluded["review_excluded"] = 0
        for rid, row in reviews.items():
            if rid not in lookup or row["original_label"] != records[lookup[rid]]["label"]:
                raise ModelInputError("INVALID_IDENTITY", "Reviews no longer match the dataset.")
            if row["decision"] == "exclude" and selected[lookup[rid]]:
                selected[lookup[rid]] = False
                excluded["review_excluded"] += 1
    ids = np.array([rid for rid in sorted(lookup) if selected[lookup[rid]]], dtype=str)
    indices = np.array([lookup[rid] for rid in ids], dtype=int)
    groups = groups[indices]
    labels = np.array([
        str(reviews[rid]["resolved_label"] if reviews.get(rid, {}).get("decision") in ("accept_suggestion", "relabel")
            else records[i].get("label") or "")
        for rid, i in zip(ids, indices, strict=True)
    ], dtype=str)
    blank = sum(not item.strip() for item in labels)
    if blank:
        raise ModelInputError("EMPTY_LABEL", f"Assign labels to {blank} unlabeled records.", blank)
    x = np.asarray(features)
    if x.ndim != 2 or x.shape[0] != n or not x.shape[1]:
        raise ModelInputError("FEATURE_SHAPE", f"Analyze again to obtain features for {n} records.", n)
    x = np.array(x[indices], dtype=np.float64, copy=True)
    norms = np.linalg.norm(x, axis=1)
    invalid = int((~np.isfinite(norms) | (norms <= 0)).sum())
    if invalid:
        raise ModelInputError("INVALID_FEATURES", f"Recompute {invalid} invalid feature vectors.", invalid)
    feature_hash = hashlib.sha256(x.astype("<f8", copy=False).tobytes()).hexdigest()
    x /= norms[:, None]
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ModelInputError("NEED_CLASSES", "Include at least two classes in the training set.", len(classes))
    least = min(len(set(groups[labels == label])) for label in classes)
    if least < 3:
        raise ModelInputError("NEED_GROUPS", f"Each class needs at least 3 distinct images. Fewest found: {least}.", least)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    folds = tuple(splitter.split(x, labels, groups))
    coverage = np.zeros(len(ids), dtype=int)
    for train, held in folds:
        if (not len(held) or set(labels[train]) != set(classes)
                or set(groups[train]).intersection(groups[held])):
            raise ModelInputError("INVALID_FOLD", "Add more independent images of each class to form three valid folds.")
        np.add.at(coverage, held, 1)
    if len(folds) != 3 or not np.all(coverage == 1):
        raise ModelInputError("INVALID_FOLD", "Each eligible image must be scored exactly once.")
    return ModelInputs(identity["snapshot_id"], scope, indices, ids, groups, labels, classes, x, feature_hash, folds, excluded)


def rank_predictions(ids, indices, labels, columns, probabilities):
    """Rank only clear disagreements. Own scores stay unrounded for sorting."""
    label_index = {label: i for i, label in enumerate(columns)}
    rows = []
    for rid, index, own, p in zip(ids, indices, labels, probabilities, strict=True):
        highest = int(np.argmax(p))
        score = float(p[highest])
        if score <= .5 or columns[highest] == own or score - np.partition(p, -2)[-2] <= 1e-8:
            continue
        rows.append(dict(index=int(index), record_id=str(rid), own=str(own), suggested=str(columns[highest]),
                         label_quality=float(p[label_index[own]]), suggested_score=score))
    rows.sort(key=lambda row: (row["label_quality"], row["record_id"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows


def train(inputs: ModelInputs, model_id: str, *, check_cancelled=lambda: None, progress=lambda folds: None):
    probabilities = np.empty((len(inputs.ids), len(inputs.classes)), dtype=np.float64)
    assignment = np.empty(len(inputs.ids), dtype=int)
    for number, (training, held) in enumerate(inputs.folds, 1):
        check_cancelled()
        classifier = LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000, random_state=42)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            classifier.fit(inputs.features[training], inputs.labels[training])
        check_cancelled()
        output = classifier.predict_proba(inputs.features[held])
        if (output.shape != (len(held), len(inputs.classes)) or not np.isfinite(output).all()
                or np.any((output < 0) | (output > 1)) or np.any(abs(output.sum(axis=1) - 1) > 1e-6)):
            raise ModelInputError("INVALID_PROBABILITIES", "The classifier returned invalid probabilities.")
        positions = {label: i for i, label in enumerate(classifier.classes_)}
        probabilities[held] = output[:, [positions[c] for c in inputs.classes]]
        assignment[held] = number
        check_cancelled()
        progress(number)

    scores = {}
    for rid, label, row in zip(inputs.ids, inputs.labels, probabilities, strict=True):
        scores[str(rid)] = {"label_quality": float(row[np.searchsorted(inputs.classes, label)]),
                            "suggested_score": float(row.max())}
    candidates = rank_predictions(inputs.ids, inputs.indices, inputs.labels, inputs.classes, probabilities)
    key = [ALGORITHM, sklearn.__version__, np.__version__, inputs.scope, inputs.snapshot_id, model_id,
           inputs.feature_hash, inputs.ids.tolist(), inputs.classes.tolist(), assignment.tolist(),
           hashlib.sha256(probabilities.astype("<f8", copy=False).tobytes()).hexdigest()]
    ranking_id = hashlib.sha256(json.dumps(key, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    check_cancelled()
    return dict(ranking_id=ranking_id, algorithm_version=ALGORITHM, scope=inputs.scope,
                scored_count=len(inputs.ids), excluded_by_reason=inputs.excluded,
                candidate_count=len(candidates), candidates=candidates, scores=scores)

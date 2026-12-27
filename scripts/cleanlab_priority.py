"""Reorder the complete kNN ranking without using saved review decisions."""

from collections import Counter
from math import ceil
from typing import Literal

RankingSource = Literal["knn", "oof", "consensus", "adaptive", "consensus_adaptive"]
VERSION = "knn-priority-v2"


def class_threshold(count: int, cohesion: float) -> int:
    """Minimum neighbor share in percent. Weak and sparse classes need stronger evidence."""
    return ceil(50 + 20 * (1 - cohesion) + 10 * 10 / (count + 10) - 1e-9)


def prioritize(primary, source, qualities, rankings):
    """Keep the primary suggestion and its neighbors, count at most one vote per model."""
    adaptive = source in ("adaptive", "consensus_adaptive")
    models = [primary, *sorted(set(rankings) - {primary})]
    needed = len(models) // 2 + 1
    lookup = {m: {row["index"]: row for row in rankings[m]} for m in models}
    thresholds = {
        m: {
            label: class_threshold(q["counts"][i], q["confusion"][i][i]) if adaptive else 50
            for i, label in enumerate(q["classes"])
        }
        for m, q in qualities.items()
    }
    selected, remaining = [], []
    for row in rankings[primary]:
        votes = []
        for model in models:
            other = lookup[model].get(row["index"])
            threshold = thresholds[model][row["own"]]
            # A missing mismatch is an abstention, never a reason to shrink the denominator.
            share = other["suggested_frac"] if other else None
            agrees = bool(
                other
                and other["suggested"] == row["suggested"]
                and share > 0.5
                and share >= threshold / 100
            )
            votes.append(dict(model=model, suggested=other["suggested"] if other else None,
                              share=share, threshold=threshold, agrees=agrees))
        support = [v["share"] for v in votes if v["agrees"]]
        priority = votes[0]["agrees"] and len(support) >= needed
        target = selected if priority else remaining
        target.append({**row, "model_votes": votes, "agreeing_models": len(support),
                       "is_priority": priority, "mean_support": sum(support) / len(support) if support else 0.0})
    # Preserve the previous priority order exactly, then the primary model's
    # relative order for every other record, including ties and abstentions.
    selected.sort(key=lambda row: (-row["agreeing_models"], -row["mean_support"], row["index"]))
    before = Counter(row["own"] for row in rankings[primary])
    after = Counter(row["own"] for row in selected)
    q = qualities[primary]
    classes = [
        dict(label=label, count=q["counts"][i], before=before[label], after=after[label],
             thresholds=[thresholds[m][label] for m in models])
        for i, label in enumerate(q["classes"])
    ]
    return selected + remaining, dict(models=models, required=needed, adaptive=adaptive, classes=classes,
                                      before=len(rankings[primary]), after=len(selected))

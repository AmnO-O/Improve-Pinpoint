"""Evaluation metrics (Recall@K, mAP@K, Hit@K, SubsetRecall@K) for Stage 1."""
from collections import defaultdict


def metrics_at_k(ranked, positives, k):
    positives = set(positives)
    if not positives:
        raise ValueError("Cannot evaluate a query without relevance labels")
    hits, ap = 0, 0.0
    for rank, item in enumerate(ranked[:k], 1):
        if item in positives:
            hits += 1
            ap += hits / rank
    return {
        "recall": hits / len(positives),
        "ap": ap / min(k, len(positives)),
        "hit": float(hits > 0),
    }


def evaluate_predictions(predictions, queries, ks=(1, 5, 10, 25, 50), subset_predictions=None):
    if not queries:
        raise ValueError("No queries to evaluate")
    totals = defaultdict(float)
    for q in queries:
        ranked = predictions[q.query_id]
        for k in ks:
            vals = metrics_at_k(ranked, q.positive_ids, k)
            totals[f"Recall@{k}"] += vals["recall"]
            totals[f"mAP@{k}"] += vals["ap"]
            totals[f"Hit@{k}"] += vals["hit"]

    result = {key: val / len(queries) for key, val in totals.items()}
    if subset_predictions is not None:
        sub_qs = [q for q in queries if q.subset_ids]
        if sub_qs:
            for k in (1, 2, 3):
                result[f"SubsetRecall@{k}"] = (
                    sum(metrics_at_k(subset_predictions[q.query_id], q.positive_ids, k)["hit"] for q in sub_qs)
                    / len(sub_qs)
                )
            result["subset_queries"] = len(sub_qs)
    result["queries"] = len(queries)
    return result


def evaluate_by_group(predictions, queries, ks=(1, 5, 10, 20, 30, 50)):
    """Break down retrieval metrics by Query.group (category) and reference image count, plus Oracle Hit@K."""
    by_cat_qs = defaultdict(list)
    by_refs_qs = defaultdict(list)
    for q in queries:
        by_cat_qs[q.group].append(q)
        ref_key = "1_image" if len(q.reference_ids) == 1 else f"{len(q.reference_ids)}_images"
        by_refs_qs[ref_key].append(q)

    overall = evaluate_predictions(predictions, queries, ks=ks)
    return {
        "oracle_hit": {f"Hit@{k}": overall[f"Hit@{k}"] for k in ks if f"Hit@{k}" in overall},
        "by_category": {cat: evaluate_predictions(predictions, qs, ks=ks) for cat, qs in sorted(by_cat_qs.items())},
        "by_num_refs": {rk: evaluate_predictions(predictions, qs, ks=ks) for rk, qs in sorted(by_refs_qs.items())},
    }

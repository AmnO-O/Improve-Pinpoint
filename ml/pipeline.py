"""End-to-end retrieval pipeline: Stage 0 (pooler cache) -> Stage 1 (search) -> [Stage 2/3]."""
import json
import time
from pathlib import Path
import torch


def _batches(items, batch_size):
    for offset in range(0, len(items), batch_size):
        yield items[offset:offset + batch_size]


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def retrieve_top_c(retriever, data, pooler_cache, search_cls, k=50, batch_size=32, mode="composed",
                   use_faiss=False, index_dtype=torch.float32):
    """Project gallery pooler cache on-the-fly and run vectorized Stage 1 search."""
    retriever.eval()
    device = retriever.device
    gallery_emb = pooler_cache.project_gallery(
        retriever.backbone.visual_projection, device=device, out_dtype=index_dtype
    )
    search = search_cls(pooler_cache.ids, gallery_emb, use_faiss=use_faiss)

    predictions, scores_map, subsets, latencies = {}, {}, {}, []
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for records in _batches(data.queries, batch_size):
            _sync(device)
            t0 = time.perf_counter()
            q_emb = retriever.query_from_records(records, data.gallery, mode=mode)
            exclude = [set(q.reference_ids) for q in records]
            ranked_ids, ranked_scores = search.search(q_emb, k=k, exclude_ids=exclude)
            for row, (q, ids, sc) in enumerate(zip(records, ranked_ids, ranked_scores)):
                predictions[q.query_id] = ids
                scores_map[q.query_id] = sc
                if q.subset_ids:
                    sub_ids, _ = search.search(
                        q_emb[row:row + 1],
                        k=len(q.subset_ids),
                        exclude_ids=[set(q.reference_ids)],
                        allowed_ids=[set(q.subset_ids)],
                    )
                    subsets[q.query_id] = sub_ids[0]
            _sync(device)
            per_q = (time.perf_counter() - t0) / len(records)
            latencies.extend([per_q] * len(records))

    peak_vram = torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else 0
    return {
        "predictions": predictions,
        "scores": scores_map,
        "subsets": subsets,
        "timing": {
            "mean_seconds_per_query": sum(latencies) / max(1, len(latencies)),
            "peak_vram_bytes": peak_vram,
        },
    }


def save_pinpoint_json(path, predictions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {qid: {"retrieved_items": items} for qid, items in predictions.items()}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _zscore(values):
    if not values:
        return []
    t = torch.tensor(values, dtype=torch.float32)
    std = float(t.std(unbiased=False))
    if std < 1e-8:
        return [0.0] * len(values)
    mean = float(t.mean())
    return ((t - mean) / std).tolist()


def fuse_and_rerank(
    candidate_ids,
    stage1_scores,
    rerank_probs,
    alpha: float = 0.5,
    tail_ids=(),
    fusion_weights=None,
):
    """Stage 3 Score Fusion: 5-feature linear weights or alpha * z(s1) + (1 - alpha) * z(logit(p_rerank))."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    if len(candidate_ids) != len(stage1_scores) or len(candidate_ids) != len(rerank_probs):
        raise ValueError("candidate_ids, stage1_scores, and rerank_probs must match in length")

    eps = 1e-6
    logits = [float(torch.logit(torch.tensor(min(1.0 - eps, max(eps, float(p)))))) for p in rerank_probs]
    z1 = _zscore(stage1_scores)
    z2 = _zscore(logits)
    if fusion_weights is not None:
        if len(fusion_weights) != 5:
            raise ValueError("fusion_weights must have 5 floats: [w_z1, w_z2, w_rrf_s1, w_raw_s1, w_raw_s2_logit]")
        w_z1, w_z2, w_rrf, w_s1, w_s2 = [float(w) for w in fusion_weights]
        order_s1 = sorted(range(len(stage1_scores)), key=lambda i: (-float(stage1_scores[i]), i))
        rrf = [0.0] * len(stage1_scores)
        for rank_idx, orig_idx in enumerate(order_s1):
            rrf[orig_idx] = 1.0 / (rank_idx + 1)
        fused = [
            w_z1 * a + w_z2 * b + w_rrf * r + w_s1 * float(s1) + w_s2 * l2
            for a, b, r, s1, l2 in zip(z1, z2, rrf, stage1_scores, logits)
        ]
    else:
        fused = [alpha * a + (1.0 - alpha) * b for a, b in zip(z1, z2)]

    reranked = [cid for _, cid in sorted(zip(fused, candidate_ids), key=lambda x: (-x[0], x[1]))]
    seen = set(reranked)
    return reranked + [tid for tid in tail_ids if tid not in seen]

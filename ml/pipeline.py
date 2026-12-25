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


def _temp_softmax(values, temp: float):
    if not values:
        return []
    if temp <= 0.0:
        raise ValueError("temperature must be positive")
    t = torch.tensor(values, dtype=torch.float32) / float(temp)
    t = t - t.max()
    return torch.softmax(t, dim=0).tolist()


def fuse_and_rerank(
    candidate_ids,
    stage1_scores,
    rerank_probs=None,
    alpha: float = 0.5,
    tail_ids=(),
    fusion_weights=None,
    fusion_mode: str = "z_logit",
    t1: float = 0.12,
    t2: float = 5.0,
    scores_are_logits: bool = False,
    rerank_logits=None,
    ref_scores=None,
    ref_weight: float = 0.0,
):
    """Stage 3 Score Fusion: 5-feature linear weights, temp_softmax, or z_logit (default), plus optional ref similarity."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    if len(candidate_ids) != len(stage1_scores):
        raise ValueError("candidate_ids and stage1_scores must match in length")

    if rerank_logits is not None:
        if len(candidate_ids) != len(rerank_logits):
            raise ValueError("candidate_ids and rerank_logits must match in length")
        logits = [float(x) for x in rerank_logits]
    else:
        if rerank_probs is None or len(candidate_ids) != len(rerank_probs):
            raise ValueError("candidate_ids, stage1_scores, and rerank_probs must match in length")
        if scores_are_logits:
            logits = [float(x) for x in rerank_probs]
        else:
            eps = 1e-6
            logits = [float(torch.logit(torch.tensor(min(1.0 - eps, max(eps, float(p)))))) for p in rerank_probs]

    if fusion_weights is not None:
        if len(fusion_weights) != 5:
            raise ValueError("fusion_weights must have 5 floats: [w_z1, w_z2, w_rrf_s1, w_raw_s1, w_raw_s2_logit]")
        z1 = _zscore(stage1_scores)
        z2 = _zscore(logits)
        w_z1, w_z2, w_rrf, w_s1, w_s2 = [float(w) for w in fusion_weights]
        order_s1 = sorted(range(len(stage1_scores)), key=lambda i: (-float(stage1_scores[i]), i))
        rrf = [0.0] * len(stage1_scores)
        for rank_idx, orig_idx in enumerate(order_s1):
            rrf[orig_idx] = 1.0 / (rank_idx + 1)
        fused = [
            w_z1 * a + w_z2 * b + w_rrf * r + w_s1 * float(s1) + w_s2 * l2
            for a, b, r, s1, l2 in zip(z1, z2, rrf, stage1_scores, logits)
        ]
    elif fusion_mode == "temp_softmax":
        p1 = _temp_softmax(stage1_scores, t1)
        p2 = _temp_softmax(logits, t2)
        fused = [alpha * a + (1.0 - alpha) * b for a, b in zip(p1, p2)]
    elif fusion_mode == "z_logit":
        z1 = _zscore(stage1_scores)
        z2 = _zscore(logits)
        fused = [alpha * a + (1.0 - alpha) * b for a, b in zip(z1, z2)]
    else:
        raise ValueError(f"Unsupported fusion_mode: {fusion_mode!r}")

    if ref_scores is not None and float(ref_weight) != 0.0:
        if len(ref_scores) != len(candidate_ids):
            raise ValueError("candidate_ids and ref_scores must match in length")
        z_fused = _zscore(fused)
        z_ref = _zscore([float(x) for x in ref_scores])
        w_ref = float(ref_weight)
        fused = [a + w_ref * b for a, b in zip(z_fused, z_ref)]

    reranked = [cid for _, cid in sorted(zip(fused, candidate_ids), key=lambda x: (-x[0], x[1]))]
    seen = set(reranked)
    return reranked + [tid for tid in tail_ids if tid not in seen]

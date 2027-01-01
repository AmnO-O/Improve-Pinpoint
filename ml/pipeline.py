"""End-to-end retrieval pipeline: Stage 0 (pooler cache) -> Stage 1 (search) -> [Stage 2/3]."""
import json
import time
from pathlib import Path
import torch


def guard_peft_torchao() -> None:
    """Prevent PEFT from crashing on Kaggle images with preinstalled torchao<0.16 when torchao is unused."""
    import peft.import_utils as piu
    try:
        piu.is_torchao_available()
    except ImportError:
        piu.is_torchao_available = lambda: False
        try:
            import peft.tuners.lora.torchao as plt_ao
            plt_ao.is_torchao_available = lambda: False
        except Exception:
            pass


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


def count_unique_parameters(*modules) -> int:
    """Count total unique parameters across modules, deduplicating tied/shared tensors by storage."""
    seen: set[tuple[int, tuple[int, ...], torch.dtype]] = set()
    total = 0
    for mod in modules:
        if mod is None:
            continue
        for p in mod.parameters():
            key = (p.data_ptr(), tuple(p.shape), p.dtype)
            if key not in seen:
                seen.add(key)
                total += p.numel()
    return total


def _find_visual_owner(module):
    """Locate the (owner, visual_module) pair on a wrapper or HF Qwen3-VL model."""
    for cand in (module, getattr(module, "model", None), getattr(getattr(module, "model", None), "model", None)):
        if cand is not None and hasattr(cand, "visual") and getattr(cand, "visual") is not None:
            return cand, cand.visual
    return None, None


def share_qwen3_backbone_weights(retriever, reranker, verify: bool = True) -> dict:
    """Share identical vision encoder, embed_tokens, and tied lm_head from retriever into reranker.

    Call AFTER merging any LoRA adapters and placing both models on the same device.
    """
    ret_model = getattr(retriever, "model", retriever)
    rer_model = getattr(reranker, "model", reranker)
    before = count_unique_parameters(ret_model, rer_model)

    ret_embed = ret_model.get_input_embeddings()
    rer_embed = rer_model.get_input_embeddings()
    rer_head = rer_model.get_output_embeddings() if hasattr(rer_model, "get_output_embeddings") else None
    _, ret_vis = _find_visual_owner(ret_model)
    rer_vis_owner, rer_vis = _find_visual_owner(rer_model)

    if ret_embed is None or rer_embed is None:
        raise ValueError("Both models must expose get_input_embeddings() for weight sharing")
    if verify and (ret_embed.weight.shape != rer_embed.weight.shape or not torch.equal(ret_embed.weight, rer_embed.weight)):
        raise ValueError("embed_tokens weights differ between retriever and reranker; refusing to share")

    head_shares_embed = (
        rer_head is not None
        and (
            rer_head.weight is rer_embed.weight
            or rer_head.weight.data_ptr() == rer_embed.weight.data_ptr()
            or (rer_head.weight.shape == ret_embed.weight.shape and torch.equal(rer_head.weight, ret_embed.weight))
        )
    )

    if ret_vis is not None and rer_vis is not None and verify:
        ret_vp = dict(ret_vis.named_parameters())
        rer_vp = dict(rer_vis.named_parameters())
        if set(ret_vp) != set(rer_vp):
            raise ValueError("Vision encoder parameter keys differ; refusing to share")
        for k, rp in ret_vp.items():
            if rp.shape != rer_vp[k].shape or not torch.equal(rp, rer_vp[k]):
                raise ValueError(f"Vision encoder weight mismatch at {k!r}; refusing to share")

    rer_model.set_input_embeddings(ret_embed)
    if head_shares_embed:
        rer_head.weight = ret_embed.weight

    shared_visual = False
    if ret_vis is not None and rer_vis is not None and rer_vis_owner is not None:
        rer_vis_owner.visual = ret_vis
        shared_visual = True

    after = count_unique_parameters(ret_model, rer_model)
    return {
        "before_params": before,
        "after_params": after,
        "saved_params": before - after,
        "shared_embed": True,
        "shared_lm_head": bool(head_shares_embed),
        "shared_visual": shared_visual,
    }


def slerp_embeddings(v: torch.Tensor, w: torch.Tensor, alpha: float) -> torch.Tensor:
    """Spherical linear interpolation from v (alpha=0) to w (alpha=1) on the unit hypersphere."""
    vn = v.float()
    wn = w.float()
    vn = vn / (vn.norm(dim=-1, keepdim=True) + 1e-6)
    wn = wn / (wn.norm(dim=-1, keepdim=True) + 1e-6)
    dot = (vn * wn).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(dot)
    sin_t = torch.sin(theta)
    small = sin_t.abs() < 1e-5
    c1 = torch.where(small, torch.full_like(theta, 1.0 - float(alpha)), torch.sin((1.0 - float(alpha)) * theta) / (sin_t + 1e-12))
    c2 = torch.where(small, torch.full_like(theta, float(alpha)), torch.sin(float(alpha) * theta) / (sin_t + 1e-12))
    out = c1 * vn + c2 * wn
    return out / (out.norm(dim=-1, keepdim=True) + 1e-6)


def build_second_search_queries(
    q_emb: torch.Tensor,
    q_ids: list[str],
    s1_preds: dict[str, list[str]],
    s2_logits_map: dict[str, dict[str, float]],
    g_emb: torch.Tensor,
    g_id2idx: dict[str, int],
    top_c: int = 50,
    top_m: int = 3,
    seed_weight: float = 0.5,
    min_prob: float = 0.0,
    slerp_t: float | None = None,
) -> torch.Tensor:
    """Build pseudo-relevance feedback query embeddings from top-m Stage 2 candidates.

    When `min_prob > 0` (e.g. 0.5 for confidence-gated Rocchio), only candidates with
    `sigmoid(logit) > min_prob` expand the query; queries with no confident seed stay unchanged.
    When `slerp_t` is set, interpolates spherically via `slerp_embeddings(q, seed, slerp_t)`.
    """
    out = []
    min_logit = -1e8 if min_prob <= 0.0 else float(torch.logit(torch.tensor(min(1.0 - 1e-6, max(1e-6, float(min_prob))))))
    for qi, qid in enumerate(q_ids):
        s2d = s2_logits_map.get(qid, {})
        cands = s1_preds.get(qid, ())[:top_c]
        scored = sorted(
            ((float(s2d[c]), c) for c in cands if c in s2d and float(s2d[c]) > min_logit and c in g_id2idx),
            key=lambda x: -x[0],
        )[:top_m]
        if scored:
            l = torch.tensor([x[0] for x in scored], dtype=torch.float64)
            p = torch.sigmoid(l.clamp(-30.0, 30.0))
            w = (p / (p.sum() + 1e-8)).to(dtype=g_emb.dtype, device=g_emb.device)
            idxs = [g_id2idx[x[1]] for x in scored]
            seed = (g_emb[idxs] * w.unsqueeze(-1)).sum(dim=0).float()
            if slerp_t is not None:
                out.append(slerp_embeddings(q_emb[qi].float().unsqueeze(0), seed.unsqueeze(0), float(slerp_t)).squeeze(0))
            else:
                v = q_emb[qi].float() + float(seed_weight) * seed
                out.append(v / (v.norm() + 1e-6))
        else:
            out.append(q_emb[qi].float())
    return torch.stack(out, dim=0)


def mutual_knn_vote_query(
    cids: list[str],
    cand_emb: torch.Tensor,
    s1_scores: torch.Tensor | list[float],
    s2_logits_dict: dict[str, float],
    ref_emb: torch.Tensor | None = None,
    *,
    k_neighbors: int = 15,
    temp_graph: float = 0.08,
    missing_penalty: float = 0.35,
    alpha: float = 0.30,
    t1: float = 0.12,
    t2: float = 5.0,
    ref_weight: float = 0.20,
    vote_weight: float = 0.80,
    fusion_mode: str = "temp_softmax",
    top_k: int = 50,
) -> list[str]:
    """Re-rank a wide candidate pool using reference similarity, missing-S2 interpolation, and Mutual k-NN voting."""
    m = len(cids)
    if m <= 1:
        return list(cids[:top_k])

    eq32 = cand_emb.float()
    eq32 = eq32 / (eq32.norm(dim=-1, keepdim=True) + 1e-6)
    sq = torch.as_tensor(s1_scores, dtype=torch.float64, device=eq32.device)
    if ref_emb is not None:
        rq = ref_emb.float().to(device=eq32.device)
        rq = rq / (rq.norm() + 1e-6)
        ref_q = (eq32 @ rq).to(dtype=torch.float64)
    else:
        ref_q = torch.zeros(m, dtype=torch.float64, device=eq32.device)

    s_ns = (eq32 @ eq32.T).to(dtype=torch.float64)
    s_ns.fill_diagonal_(-1e9)

    # Mutual k-NN graph (k <= 0 uses nonparametric k = floor(sqrt(m)); fall back to directed k-NN for isolated nodes)
    k_eff = int(m ** 0.5) if int(k_neighbors) <= 0 else int(k_neighbors)
    k = max(1, min(k_eff, m - 1))
    top_idx = torch.topk(s_ns, k=k, dim=1).indices
    mask = torch.zeros((m, m), dtype=torch.bool, device=eq32.device)
    mask.scatter_(1, top_idx, True)
    mut = mask & mask.T
    empty = mut.sum(dim=1) == 0
    if empty.any():
        mut[empty] = mask[empty]
    s_graph = torch.where(mut, s_ns, torch.full_like(s_ns, -1e9))

    # Estimate missing Stage 2 logits from visually similar scored candidates
    has_s2 = torch.tensor(
        [c in s2_logits_dict and float(s2_logits_dict[c]) > -1e8 for c in cids],
        dtype=torch.bool,
        device=eq32.device,
    )
    l2 = torch.tensor(
        [float(s2_logits_dict[c]) if h else 0.0 for c, h in zip(cids, has_s2.tolist())],
        dtype=torch.float64,
        device=eq32.device,
    )
    if has_s2.any() and (~has_s2).any():
        seen_idx = torch.where(has_s2)[0]
        miss_idx = torch.where(~has_s2)[0]
        sim_ms = s_ns[miss_idx][:, seen_idx]
        w_ms = torch.exp(((sim_ms - sim_ms.max(dim=1, keepdim=True).values) / temp_graph).clamp(-40.0, 0.0))
        w_ms = w_ms / (w_ms.sum(dim=1, keepdim=True) + 1e-12)
        seen_std = float(l2[seen_idx].std(unbiased=False)) if seen_idx.numel() > 1 else 0.0
        l2[miss_idx] = (w_ms @ l2[seen_idx]) - float(missing_penalty) * (seen_std + 1e-6)

    def _z(x: torch.Tensor) -> torch.Tensor:
        sd = x.std(unbiased=False)
        return torch.zeros_like(x) if float(sd) < 1e-8 else (x - x.mean()) / sd

    def _tsm(x: torch.Tensor, temp: float) -> torch.Tensor:
        e = torch.exp(((x - x.max()) / temp).clamp(-50.0, 0.0))
        return e / (e.sum() + 1e-12)

    if fusion_mode == "temp_softmax":
        base = _z(alpha * _tsm(sq, t1) + (1.0 - alpha) * _tsm(l2, t2)) + float(ref_weight) * _z(ref_q)
    elif fusion_mode == "z_logit":
        base = alpha * _z(sq) + (1.0 - alpha) * _z(l2) + float(ref_weight) * _z(ref_q)
    else:
        raise ValueError(f"Unsupported fusion_mode: {fusion_mode!r}")

    a = torch.exp(((s_graph - s_graph.max(dim=1, keepdim=True).values) / temp_graph).clamp(-40.0, 0.0))
    a = torch.where(s_graph > -1e8, a, torch.zeros_like(a))
    a = a / (a.sum(dim=1, keepdim=True) + 1e-12)

    final_scores = base + float(vote_weight) * (a @ base)
    order = torch.argsort(final_scores, descending=True, stable=True)[:top_k].tolist()
    return [cids[i] for i in order]

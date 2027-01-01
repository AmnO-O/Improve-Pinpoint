"""2-GPU streaming Stage 2 reranker for PinPoint private test (reuses cached Stage 1 shards)."""
import argparse
from pathlib import Path
import shutil
import tempfile
import time

import pandas as pd
import torch
import torch.multiprocessing as mp

from ml.config import RerankerConfig
from ml.pipeline import build_second_search_queries, fuse_and_rerank, mutual_knn_vote_query, slerp_embeddings
from ml.reranker import load_stage2_reranker
from training.datasets import Query
from training.encode_pinpoint_private_s1 import download_batch
from training.predict_cirr_public import write_submission_zip


def _normalize_gallery(g_ids: list[str], g_emb: torch.Tensor, failed_g: set[str]):
    g_id2idx = {gid: i for i, gid in enumerate(g_ids)}
    g_norm = g_emb.float()
    gn = g_norm.norm(dim=-1, keepdim=True)
    bad_mask = gn.squeeze(-1) < 1e-6
    g_norm = g_norm / (gn + 1e-6)
    for f in failed_g:
        idx = g_id2idx.get(f)
        if idx is not None:
            bad_mask[idx] = True
    if bad_mask.any():
        g_norm[bad_mask] = 0.0
    return g_norm, g_id2idx, bad_mask


def _load_s2_logits_cache(paths: list[str]) -> dict[str, dict[str, float]]:
    """Merge Stage 2 logit caches supporting both list-aligned (with s1_preds) and dict-per-query formats."""
    merged: dict[str, dict[str, float]] = {}
    for p in paths:
        pl = torch.load(p, map_location="cpu", weights_only=False)
        logits_map = pl.get("logits", {})
        s1_preds = pl.get("s1_preds") or pl.get("preds") or {}
        for qid, val in logits_map.items():
            dst = merged.setdefault(qid, {})
            if isinstance(val, dict):
                for cid, sc in val.items():
                    if float(sc) > -1e8:
                        dst[cid] = float(sc)
            else:
                cids = s1_preds.get(qid, ())
                for cid, sc in zip(cids[: len(val)], val):
                    if float(sc) > -1e8:
                        dst[cid] = float(sc)
    return merged


def _ref_mean_emb(refs: tuple[str, ...], g_norm: torch.Tensor, g_id2idx: dict[str, int], bad_mask: torch.Tensor):
    idxs = [g_id2idx[r] for r in refs if r in g_id2idx and not bool(bad_mask[g_id2idx[r]])]
    if not idxs:
        return None
    rq = g_norm[idxs].mean(dim=0)
    return rq / (rq.norm() + 1e-6)


@torch.inference_mode()
def postprocess_pinpoint_mutual_knn(
    queries: list[Query],
    q_emb: torch.Tensor,
    g_ids: list[str],
    g_emb: torch.Tensor,
    failed_g: set[str],
    s1_preds: dict[str, list[str]],
    s2_logits_map: dict[str, dict[str, float]],
    *,
    top_c: int = 50,
    pool_k: int = 100,
    alpha: float = 0.30,
    fusion_mode: str = "temp_softmax",
    t1: float = 0.12,
    t2: float = 5.0,
    ref_weight: float = 0.20,
    k_neighbors: int = 15,
    vote_weight: float = 0.80,
    top_m: int = 3,
    min_prob: float = 0.0,
    temp_graph: float = 0.08,
    missing_penalty: float = 0.35,
    slerp_alpha: float | None = None,
    slerp_prf_t: float | None = None,
    neg_embs: dict[int, torch.Tensor] | None = None,
    neg_weight: float = 0.15,
    device: str = "cpu",
) -> dict[str, list[str]]:
    """Run second search + wide-pool Mutual k-NN voting with optional SLERP anchoring and Dual-Negation."""
    g_norm, g_id2idx, bad_mask = _normalize_gallery(g_ids, g_emb, failed_g)
    q_norm = q_emb.float()
    q_norm = q_norm / (q_norm.norm(dim=-1, keepdim=True) + 1e-6)
    if slerp_alpha is not None:
        q_anchored = []
        for qi, q in enumerate(queries):
            rq = _ref_mean_emb(q.reference_ids, g_norm, g_id2idx, bad_mask)
            if rq is not None:
                q_anchored.append(slerp_embeddings(rq.unsqueeze(0), q_norm[qi:qi + 1], float(slerp_alpha)).squeeze(0))
            else:
                q_anchored.append(q_norm[qi])
        q_norm = torch.stack(q_anchored, dim=0)
    q_ids = [q.query_id for q in queries]
    use_dynamic_prf = slerp_alpha is not None or bool(neg_embs)
    q_new_static = None if use_dynamic_prf else build_second_search_queries(
        q_norm, q_ids, s1_preds, s2_logits_map, g_norm, g_id2idx,
        top_c=top_c, top_m=top_m, min_prob=min_prob, slerp_t=slerp_prf_t,
    )

    g_dev = g_norm.to(device=device, dtype=torch.float16 if str(device).startswith("cuda") else torch.float32)
    bad_dev = bad_mask.to(device=device)
    has_bad = bool(bad_mask.any())
    k_eff = min(pool_k, len(g_ids))
    fused_preds: dict[str, list[str]] = {}
    bs = 256
    for start in range(0, len(queries), bs):
        batch = queries[start:start + bs]
        qb = q_norm[start:start + bs].to(device=device, dtype=g_dev.dtype)
        sim_q = torch.matmul(qb, g_dev.T).float()
        neg_pen_cache: dict[int, torch.Tensor] = {}
        if neg_embs and float(neg_weight) > 0.0:
            neg_local = [(bi, start + bi) for bi in range(len(batch)) if (start + bi) in neg_embs]
            if neg_local:
                neg_mat = torch.stack([neg_embs[gi].float() for _, gi in neg_local], dim=0)
                neg_mat = (neg_mat / (neg_mat.norm(dim=-1, keepdim=True) + 1e-6)).to(device=device, dtype=g_dev.dtype)
                neg_pen = float(neg_weight) * torch.clamp(torch.matmul(neg_mat, g_dev.T).float(), min=0.0)
                for row_i, (bi, _) in enumerate(neg_local):
                    neg_pen_cache[bi] = neg_pen[row_i]
                    sim_q[bi] = sim_q[bi] - neg_pen[row_i]
        if has_bad:
            sim_q[:, bad_dev] = -1e9
        for bi, q in enumerate(batch):
            for r in q.reference_ids:
                ri = g_id2idx.get(r)
                if ri is not None:
                    sim_q[bi, ri] = -1e9
        _, idx_q = torch.topk(sim_q, k=k_eff, dim=1)
        idx_q_cpu = idx_q.cpu().tolist()

        if use_dynamic_prf:
            batch_s1 = {q.query_id: [g_ids[j] for j in idx_q_cpu[bi][:top_c]] for bi, q in enumerate(batch)}
            qb2 = build_second_search_queries(
                q_norm[start:start + bs], [q.query_id for q in batch], batch_s1, s2_logits_map, g_norm, g_id2idx,
                top_c=top_c, top_m=top_m, min_prob=min_prob, slerp_t=slerp_prf_t,
            ).to(device=device, dtype=g_dev.dtype)
        else:
            qb2 = q_new_static[start:start + bs].to(device=device, dtype=g_dev.dtype)

        sim_2 = torch.matmul(qb2, g_dev.T).float()
        for bi, pen_v in neg_pen_cache.items():
            sim_2[bi] = sim_2[bi] - pen_v
        if has_bad:
            sim_2[:, bad_dev] = -1e9
        for bi, q in enumerate(batch):
            for r in q.reference_ids:
                ri = g_id2idx.get(r)
                if ri is not None:
                    sim_2[bi, ri] = -1e9
        _, idx_2 = torch.topk(sim_2, k=k_eff, dim=1)
        idx_2_cpu, sim_q_cpu = idx_2.cpu().tolist(), sim_q.cpu()

        for bi, q in enumerate(batch):
            seen = set(q.reference_ids) | failed_g
            p_idxs = []
            for j in idx_q_cpu[bi] + idx_2_cpu[bi]:
                gid = g_ids[j]
                if gid not in seen:
                    seen.add(gid)
                    p_idxs.append(j)
            cids = [g_ids[j] for j in p_idxs]
            rq = _ref_mean_emb(q.reference_ids, g_norm, g_id2idx, bad_mask)
            fused_preds[q.query_id] = mutual_knn_vote_query(
                cids,
                g_norm[p_idxs],
                sim_q_cpu[bi, p_idxs],
                s2_logits_map.get(q.query_id, {}),
                ref_emb=rq,
                k_neighbors=k_neighbors,
                temp_graph=temp_graph,
                missing_penalty=missing_penalty,
                alpha=alpha,
                t1=t1,
                t2=t2,
                ref_weight=ref_weight,
                vote_weight=vote_weight,
                fusion_mode=fusion_mode,
                top_k=50,
            )
    return fused_preds


def _compute_s1_top_k(queries: list[Query], q_emb: torch.Tensor, g_ids: list[str], g_emb: torch.Tensor,
                      failed_g: set[str], k: int = 100, device: str = "cuda:0",
                      slerp_alpha: float | None = None, neg_embs: dict[int, torch.Tensor] | None = None,
                      neg_weight: float = 0.15):
    g_norm_cpu, g_id2idx, bad_cpu = _normalize_gallery(g_ids, g_emb, failed_g)

    use_dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    g_dev = g_norm_cpu.to(device=device, dtype=use_dtype)
    bad_mask = bad_cpu.to(device=device)
    has_bad = bool(bad_mask.any())

    q_norm = q_emb.float()
    q_norm = q_norm / (q_norm.norm(dim=-1, keepdim=True) + 1e-6)
    if slerp_alpha is not None:
        q_anchored = []
        for qi, q in enumerate(queries):
            rq = _ref_mean_emb(q.reference_ids, g_norm_cpu, g_id2idx, bad_cpu)
            if rq is not None:
                q_anchored.append(slerp_embeddings(rq.unsqueeze(0), q_norm[qi:qi + 1], float(slerp_alpha)).squeeze(0))
            else:
                q_anchored.append(q_norm[qi])
        q_norm = torch.stack(q_anchored, dim=0)
    q_norm = q_norm.to(use_dtype)

    preds, scores = {}, {}
    bs = 512
    for start in range(0, len(queries), bs):
        batch_q = queries[start:start + bs]
        qb = q_norm[start:start + bs].to(device)
        sim = torch.matmul(qb, g_dev.T).float()
        if neg_embs and float(neg_weight) > 0.0:
            neg_local = [(bi, start + bi) for bi in range(len(batch_q)) if (start + bi) in neg_embs]
            if neg_local:
                neg_mat = torch.stack([neg_embs[gi].float() for _, gi in neg_local], dim=0)
                neg_mat = (neg_mat / (neg_mat.norm(dim=-1, keepdim=True) + 1e-6)).to(device=device, dtype=use_dtype)
                neg_pen = float(neg_weight) * torch.clamp(torch.matmul(neg_mat, g_dev.T).float(), min=0.0)
                for row_i, (bi, _) in enumerate(neg_local):
                    sim[bi] = sim[bi] - neg_pen[row_i]
        if has_bad:
            sim[:, bad_mask] = -1e9
        for bi, q in enumerate(batch_q):
            for r in q.reference_ids:
                ri = g_id2idx.get(r)
                if ri is not None:
                    sim[bi, ri] = -1e9
        vals, idxs = torch.topk(sim, k=k, dim=1)
        vals_l = vals.cpu().tolist()
        idxs_l = idxs.cpu().tolist()
        for q, v_row, i_row in zip(batch_q, vals_l, idxs_l):
            preds[q.query_id] = [g_ids[j] for j in i_row]
            scores[q.query_id] = v_row
    del g_dev
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds, scores


def _rerank_worker(rank: int, world_size: int, rcfg: RerankerConfig, queries: list[Query],
                   cand_map: dict[str, list[str]], url_map: dict[str, str],
                   chunk_queries: int, out_dir: str):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    reranker = load_stage2_reranker(
        rcfg.name, device=device, system_prompt=rcfg.system_prompt, instruct=rcfg.instruct,
        reranker_lora=rcfg.lora_path, label_multi_images=rcfg.label_multi_images,
        prune_vocab=rcfg.prune_vocab, max_pixels=rcfg.max_pixels,
    )
    s2_params = sum(p.numel() for p in reranker.parameters())
    if rank == 0:
        print(f"[rank 0] Loaded Stage 2 reranker: params={s2_params:,} (prune_vocab={rcfg.prune_vocab}, label_multi_images={rcfg.label_multi_images})", flush=True)
    sub_q = queries[rank::world_size]
    tmp_root = Path(tempfile.gettempdir()) / f"pp_s2_rank_{rank}"
    tmp_root.mkdir(parents=True, exist_ok=True)

    logits, failed_cands = {}, {}
    t0 = time.perf_counter()
    for start in range(0, len(sub_q), chunk_queries):
        batch = sub_q[start:start + chunk_queries]
        needed = set()
        for q in batch:
            needed.update(q.reference_ids)
            needed.update(cand_map[q.query_id][:rcfg.top_c])
        cdir = tmp_root / f"chunk_{start}"
        path_map, failed = download_batch([(i, url_map[i]) for i in sorted(needed)], cdir, workers=32)
        for q in batch:
            cids = cand_map[q.query_id][:rcfg.top_c]
            valid_refs = [path_map[r] for r in q.reference_ids if r not in failed and path_map[r].is_file()]
            ok_idx = [i for i, c in enumerate(cids) if c not in failed and path_map[c].is_file()]
            q_logits = [-1e9] * len(cids)
            if ok_idx:
                ok_scores = reranker.score_candidates(
                    valid_refs,
                    q.instruction,
                    [path_map[cids[i]] for i in ok_idx],
                    batch_size=rcfg.batch_size,
                    return_logits=True,
                )
                for i, sc in zip(ok_idx, ok_scores):
                    q_logits[i] = sc
            logits[q.query_id] = q_logits
            if len(ok_idx) < len(cids):
                ok_set = set(ok_idx)
                failed_cands[q.query_id] = [cids[i] for i in range(len(cids)) if i not in ok_set]
        shutil.rmtree(cdir, ignore_errors=True)
        done = min(start + chunk_queries, len(sub_q))
        print(f"[rank {rank}] Reranked {done}/{len(sub_q)} queries ({time.perf_counter()-t0:.1f}s, chunk_dl_failed={len(failed)})", flush=True)

    torch.save({
        "logits": logits,
        "failed_cands": failed_cands,
        "params": s2_params,
    }, Path(out_dir) / f"s2_rank_{rank}.pt")
    shutil.rmtree(tmp_root, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--s1-part0", required=True)
    ap.add_argument("--s1-part1", required=True)
    ap.add_argument("--reranker-model", default="Alibaba-NLP/core-reranker-2b")
    ap.add_argument("--reranker-lora", default=None, help="Optional LoRA adapter dir (omit for zero-shot reranker)")
    ap.add_argument("--prune-vocab", type=int, default=0, help="Prune Stage 2 BPE vocab to N tokens (0 to disable; 25000 for <=4B)")
    ap.add_argument("--top-c", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--chunk-queries", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--fusion-mode", choices=("temp_softmax", "z_logit"), default="temp_softmax")
    ap.add_argument("--t1", type=float, default=0.12)
    ap.add_argument("--t2", type=float, default=5.0)
    ap.add_argument("--ref-weight", type=float, default=0.20, help="Weight for reference-image cosine similarity z-score")
    ap.add_argument("--second-search", action="store_true", help="Enable second-search wide pool + Mutual k-NN voting")
    ap.add_argument("--parameter-free", action="store_true", help="Use zero-PinPoint-tuned nonparametric rules: confidence-gated Rocchio (p>0.5, top_m=5), k=floor(sqrt(|P|)), symmetric 0.5/0.5 Markov diffusion (vote_weight=1.0), temp_graph=t1, missing_penalty=0.0")
    ap.add_argument("--mutual-knn-k", type=int, default=15, help="Mutual k-NN neighborhood size when --second-search is set (<=0 for floor(sqrt(|P|)))")
    ap.add_argument("--vote-weight", type=float, default=0.80, help="Mutual k-NN voting weight when --second-search is set")
    ap.add_argument("--slerp-alpha", type=float, default=None, help="Optional SLERP reference anchoring alpha (e.g. 0.85 from CIRCO val)")
    ap.add_argument("--slerp-prf-t", type=float, default=None, help="Optional spherical Second Search interpolation t_prf (e.g. 0.25 from CIRCO val)")
    ap.add_argument("--temp-graph", type=float, default=None, help="Override Mutual k-NN graph temperature (default 0.08, or t1 in --parameter-free)")
    ap.add_argument("--missing-penalty", type=float, default=None, help="Override missing-S2 logit penalty in std units (default 0.35, or 0.0 in --parameter-free)")
    ap.add_argument("--mp-cache", default=None, help="Optional multi-prompt + Dual-Negation .pt cache (from encode_pinpoint_multiprompt.py)")
    ap.add_argument("--neg-weight", type=float, default=0.15, help="Dual-Negation subtraction weight when --mp-cache is set")
    ap.add_argument("--top-m", type=int, default=None, help="Override PRF seed count (default 5 for --parameter-free/--slerp-prf-t, else 3)")
    ap.add_argument("--s2-cache", nargs="+", default=None, help="Optional precomputed Stage 2 .pt files to skip GPU reranking")
    ap.add_argument("--sub-zip", default=None, help="Optional path to export verified submission .zip")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--out-file", required=True)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    q_df = pd.read_csv(data_dir / "queries.csv")
    i_df = pd.read_csv(data_dir / "images.csv")
    url_map = {str(r["image_id"]): str(r["location"]) for r in i_df.to_dict("records")}

    queries = []
    for r in q_df.to_dict("records"):
        refs = [str(r["reference_image_id"])]
        r2 = r.get("reference_image_id_2")
        if r2 is not None and str(r2) not in {"", "nan", "None"}:
            refs.append(str(r2))
        queries.append(Query(query_id=str(r["input_id"]), reference_ids=tuple(refs), instruction=str(r["instruction"])))

    p0 = torch.load(args.s1_part0, map_location="cpu", weights_only=True)
    p1 = torch.load(args.s1_part1, map_location="cpu", weights_only=True)
    g_ids = p0["g_ids"] + p1["g_ids"]
    g_emb = torch.cat([p0["g_emb"], p1["g_emb"]], dim=0)
    failed_g = set(p0.get("failed_g", [])) | set(p1.get("failed_g", []))
    q_emb = p0["q_emb"]
    assert p0["q_ids"] == [q.query_id for q in queries], "Query ID order mismatch!"
    neg_embs = None
    if args.mp_cache:
        mp_obj = torch.load(args.mp_cache, map_location="cpu", weights_only=False)
        assert mp_obj["q_ids"] == [q.query_id for q in queries], "Multi-prompt cache q_ids mismatch!"
        qp1 = mp_obj["q_p1"].float()
        qp1 = qp1 / (qp1.norm(dim=-1, keepdim=True) + 1e-6)
        qp3 = mp_obj["q_p3"].float()
        qp3 = qp3 / (qp3.norm(dim=-1, keepdim=True) + 1e-6)
        q_emb = qp1 + qp3
        q_emb = q_emb / (q_emb.norm(dim=-1, keepdim=True) + 1e-6)
        neg_embs = {int(k): v.float() for k, v in mp_obj.get("neg_map", {}).items()}
        print(f"Loaded multi-prompt cache: {args.mp_cache} (negation queries={len(neg_embs)})", flush=True)
    print(f"Merged Stage 1: gallery={tuple(g_emb.shape)}, failed_g={len(failed_g)}, queries={tuple(q_emb.shape)}", flush=True)

    t0 = time.perf_counter()
    s1_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    s1_preds, s1_scores = _compute_s1_top_k(
        queries, q_emb, g_ids, g_emb, failed_g, k=100, device=s1_device,
        slerp_alpha=args.slerp_alpha, neg_embs=neg_embs, neg_weight=args.neg_weight,
    )
    print(f"Computed Stage 1 Top-100 in {time.perf_counter()-t0:.1f}s", flush=True)

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if args.shard_idx == 0 and not args.s2_cache:
        torch.save({"preds": s1_preds, "scores": s1_scores, "failed_g": sorted(failed_g)}, out_file.parent / "pp_s1_top100_all.pt")
        write_submission_zip(s1_preds, queries, out_file.parent / "submission_s1_only.csv", out_file.parent / "submission_s1_only.zip")
        print("Saved pp_s1_top100_all.pt and submission_s1_only.zip", flush=True)

    keep_embs = args.second_search or float(args.ref_weight) != 0.0
    if not keep_embs:
        del p0, p1, g_emb, q_emb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n = len(queries)
    s0 = (n * args.shard_idx) // args.num_shards
    s1 = (n * (args.shard_idx + 1)) // args.num_shards
    shard_queries = queries[s0:s1]
    prune_vocab = args.prune_vocab if args.prune_vocab and args.prune_vocab > 0 else None
    rcfg = RerankerConfig(
        name=args.reranker_model,
        top_c=args.top_c,
        batch_size=args.batch_size,
        lora_path=args.reranker_lora,
        label_multi_images=True,
        prune_vocab=prune_vocab,
    )

    if args.s2_cache:
        s2_aligned = _load_s2_logits_cache(args.s2_cache)
        n_valid_s2 = sum(len(v) for v in s2_aligned.values())
        if n_valid_s2 == 0:
            raise ValueError(f"Loaded 0 valid Stage 2 logits from {args.s2_cache}; check candidate ID key ('s1_preds' or 'preds')")
        logits_map = {
            q.query_id: [s2_aligned.get(q.query_id, {}).get(c, -1e9) for c in s1_preds[q.query_id][:rcfg.top_c]]
            for q in shard_queries
        }
        failed_cands_map = {}
        s2_params = 0
        print(f"Loaded Stage 2 cache from {len(args.s2_cache)} file(s) ({len(s2_aligned)} queries, {n_valid_s2} valid logits)", flush=True)
    else:
        print(f"Stage 2 Shard {args.shard_idx}/{args.num_shards}: queries[{s0}:{s1}]={len(shard_queries)}", flush=True)
        tmp_out = out_file.parent / f"_tmp_s2_{args.shard_idx}"
        tmp_out.mkdir(parents=True, exist_ok=True)
        num_gpus = max(1, torch.cuda.device_count())

        if num_gpus > 1:
            # Pre-download HF files to disk without loading 2.13B weights into parent CPU RAM before mp.spawn.
            from huggingface_hub import snapshot_download
            snapshot_download(args.reranker_model)
            mp.spawn(
                _rerank_worker,
                args=(num_gpus, rcfg, shard_queries, s1_preds, url_map, args.chunk_queries, str(tmp_out)),
                nprocs=num_gpus, join=True,
            )
        else:
            _rerank_worker(0, 1, rcfg, shard_queries, s1_preds, url_map, args.chunk_queries, str(tmp_out))

        logits_map, failed_cands_map, s2_params = {}, {}, 0
        for r in range(num_gpus):
            pl = torch.load(tmp_out / f"s2_rank_{r}.pt", map_location="cpu", weights_only=True)
            logits_map.update(pl["logits"])
            failed_cands_map.update(pl.get("failed_cands", {}))
            s2_params = pl["params"]
        shutil.rmtree(tmp_out, ignore_errors=True)
        assert len(logits_map) == len(shard_queries), f"Expected {len(shard_queries)}, got {len(logits_map)}"
        s2_aligned = {
            q.query_id: {
                c: float(sc)
                for c, sc in zip(s1_preds[q.query_id][:rcfg.top_c], logits_map[q.query_id])
                if float(sc) > -1e8
            }
            for q in shard_queries
        }
        print(f"Stage 2 params: {s2_params:,} (prune_vocab={prune_vocab}, failed_cand_queries={len(failed_cands_map)})", flush=True)

    probs_map = {
        qid: [0.0 if sc <= -1e8 else float(torch.sigmoid(torch.tensor(sc))) for sc in vals]
        for qid, vals in logits_map.items()
    }
    if args.second_search:
        pf = bool(args.parameter_free)
        shard_neg = (
            {gi - s0: v for gi, v in neg_embs.items() if s0 <= gi < s1}
            if neg_embs else None
        )
        fused_preds = postprocess_pinpoint_mutual_knn(
            shard_queries,
            q_emb[s0:s1],
            g_ids,
            g_emb,
            failed_g,
            s1_preds,
            s2_aligned,
            top_c=rcfg.top_c,
            alpha=args.alpha,
            fusion_mode=args.fusion_mode,
            t1=args.t1,
            t2=args.t2,
            ref_weight=args.ref_weight,
            k_neighbors=0 if pf else args.mutual_knn_k,
            vote_weight=1.0 if pf else args.vote_weight,
            top_m=args.top_m if args.top_m is not None else (5 if (pf or args.slerp_prf_t is not None) else 3),
            min_prob=0.5 if (pf or args.slerp_prf_t is not None) else 0.0,
            temp_graph=args.temp_graph if args.temp_graph is not None else (args.t1 if pf else 0.08),
            missing_penalty=args.missing_penalty if args.missing_penalty is not None else (0.0 if pf else 0.35),
            slerp_alpha=args.slerp_alpha,
            slerp_prf_t=args.slerp_prf_t,
            neg_embs=shard_neg,
            neg_weight=args.neg_weight,
            device=s1_device,
        )
    else:
        g_norm, g_id2idx, bad_mask = _normalize_gallery(g_ids, g_emb, failed_g) if keep_embs else (None, {}, None)
        fused_preds = {}
        for q in shard_queries:
            top_cids = s1_preds[q.query_id][:rcfg.top_c]
            top_s1 = list(s1_scores[q.query_id][:rcfg.top_c])
            q_failed = set(failed_cands_map.get(q.query_id, ()))
            if q_failed:
                top_s1 = [-1e9 if c in q_failed else s for c, s in zip(top_cids, top_s1)]
            ref_scores = None
            if keep_embs and float(args.ref_weight) != 0.0:
                rq = _ref_mean_emb(q.reference_ids, g_norm, g_id2idx, bad_mask)
                if rq is not None:
                    c_idxs = [g_id2idx[c] for c in top_cids]
                    ref_scores = (g_norm[c_idxs] @ rq).tolist()
            fused_preds[q.query_id] = fuse_and_rerank(
                top_cids,
                top_s1,
                logits_map[q.query_id],
                alpha=args.alpha,
                tail_ids=s1_preds[q.query_id][rcfg.top_c:],
                fusion_mode=args.fusion_mode,
                t1=args.t1,
                t2=args.t2,
                scores_are_logits=True,
                ref_scores=ref_scores,
                ref_weight=args.ref_weight,
            )

    torch.save({
        "logits": logits_map,
        "probs": probs_map,
        "s1_preds": {q.query_id: s1_preds[q.query_id] for q in shard_queries},
        "s1_scores": {q.query_id: s1_scores[q.query_id] for q in shard_queries},
        "fused_preds": fused_preds,
        "failed_cands": failed_cands_map,
        "fusion_config": {
            "fusion_mode": args.fusion_mode,
            "alpha": args.alpha,
            "t1": args.t1,
            "t2": args.t2,
            "ref_weight": args.ref_weight,
            "second_search": args.second_search,
            "mutual_knn_k": args.mutual_knn_k,
            "vote_weight": args.vote_weight,
        },
        "stage2_params": s2_params,
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
    }, out_file)
    if args.sub_zip:
        sub_zip = Path(args.sub_zip)
        write_submission_zip(fused_preds, shard_queries, sub_zip.with_suffix(".csv"), sub_zip)
        print(f"Exported submission zip: {sub_zip}", flush=True)
    print(f"Saved {out_file} ({len(logits_map)} queries)", flush=True)


if __name__ == "__main__":
    main()

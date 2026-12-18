"""2-GPU streaming Stage 2 reranker for PinPoint private test (reuses cached Stage 1 shards)."""
import argparse
from pathlib import Path
import shutil
import time

import pandas as pd
import torch
import torch.multiprocessing as mp

from ml.config import RerankerConfig
from ml.reranker import load_stage2_reranker
from training.datasets import Query
from training.encode_pinpoint_private_s1 import download_batch
from training.predict_cirr_public import write_submission_zip


def _compute_s1_top_k(queries: list[Query], q_emb: torch.Tensor, g_ids: list[str], g_emb: torch.Tensor,
                      failed_g: set[str], k: int = 100, device: str = "cuda:0"):
    g_id2idx = {gid: i for i, gid in enumerate(g_ids)}
    failed_idx = [g_id2idx[f] for f in failed_g if f in g_id2idx]

    g_dev = g_emb.to(device=device, dtype=torch.float16)
    g_dev = g_dev / (g_dev.norm(dim=-1, keepdim=True) + 1e-6)
    if failed_idx:
        g_dev[failed_idx] = 0.0

    q_norm = q_emb.float()
    q_norm = (q_norm / (q_norm.norm(dim=-1, keepdim=True) + 1e-6)).to(torch.float16)

    preds, scores = {}, {}
    bs = 512
    for start in range(0, len(queries), bs):
        batch_q = queries[start:start + bs]
        qb = q_norm[start:start + bs].to(device)
        sim = torch.matmul(qb, g_dev.T).float()
        if failed_idx:
            sim[:, failed_idx] = -1e9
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
        reranker_lora=rcfg.lora_path, prune_vocab=rcfg.prune_vocab, max_pixels=rcfg.max_pixels,
    )
    sub_q = queries[rank::world_size]
    tmp_root = Path(f"/tmp/pp_s2_rank_{rank}")
    tmp_root.mkdir(parents=True, exist_ok=True)

    probs = {}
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
            probs[q.query_id] = reranker.score_candidates(
                [path_map[r] for r in q.reference_ids], q.instruction,
                [path_map[c] for c in cids], batch_size=rcfg.batch_size,
            )
        shutil.rmtree(cdir, ignore_errors=True)
        done = min(start + chunk_queries, len(sub_q))
        print(f"[rank {rank}] Reranked {done}/{len(sub_q)} queries ({time.perf_counter()-t0:.1f}s, chunk_dl_failed={len(failed)})", flush=True)

    torch.save({
        "probs": probs,
        "params": sum(p.numel() for p in reranker.parameters()),
    }, Path(out_dir) / f"s2_rank_{rank}.pt")
    shutil.rmtree(tmp_root, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--s1-part0", required=True)
    ap.add_argument("--s1-part1", required=True)
    ap.add_argument("--reranker-model", default="Alibaba-NLP/core-reranker-2b")
    ap.add_argument("--reranker-lora", required=True)
    ap.add_argument("--top-c", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--chunk-queries", type=int, default=200)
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
    print(f"Merged Stage 1: gallery={tuple(g_emb.shape)}, failed_g={len(failed_g)}, queries={tuple(q_emb.shape)}", flush=True)

    t0 = time.perf_counter()
    s1_preds, s1_scores = _compute_s1_top_k(queries, q_emb, g_ids, g_emb, failed_g, k=100, device="cuda:0")
    print(f"Computed Stage 1 Top-100 in {time.perf_counter()-t0:.1f}s", flush=True)

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if args.shard_idx == 0:
        torch.save({"preds": s1_preds, "scores": s1_scores, "failed_g": sorted(failed_g)}, out_file.parent / "pp_s1_top100_all.pt")
        write_submission_zip(s1_preds, queries, out_file.parent / "submission_s1_only.csv", out_file.parent / "submission_s1_only.zip")
        print("Saved pp_s1_top100_all.pt and submission_s1_only.zip", flush=True)

    # Free Stage 1 tensors before loading Stage 2
    del p0, p1, g_emb, q_emb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n = len(queries)
    s0 = (n * args.shard_idx) // args.num_shards
    s1 = (n * (args.shard_idx + 1)) // args.num_shards
    shard_queries = queries[s0:s1]
    print(f"Stage 2 Shard {args.shard_idx}/{args.num_shards}: queries[{s0}:{s1}]={len(shard_queries)}", flush=True)

    # Pre-download HF reranker in single process
    from transformers import AutoModelForImageTextToText, AutoProcessor
    AutoProcessor.from_pretrained(args.reranker_model, trust_remote_code=True)
    AutoModelForImageTextToText.from_pretrained(args.reranker_model, torch_dtype=torch.float16, trust_remote_code=True)

    rcfg = RerankerConfig(name=args.reranker_model, top_c=args.top_c, batch_size=args.batch_size, lora_path=args.reranker_lora)
    tmp_out = out_file.parent / f"_tmp_s2_{args.shard_idx}"
    tmp_out.mkdir(parents=True, exist_ok=True)
    num_gpus = max(1, torch.cuda.device_count())

    if num_gpus > 1:
        mp.spawn(
            _rerank_worker,
            args=(num_gpus, rcfg, shard_queries, s1_preds, url_map, args.chunk_queries, str(tmp_out)),
            nprocs=num_gpus, join=True,
        )
    else:
        _rerank_worker(0, 1, rcfg, shard_queries, s1_preds, url_map, args.chunk_queries, str(tmp_out))

    probs_map, s2_params = {}, 0
    for r in range(num_gpus):
        pl = torch.load(tmp_out / f"s2_rank_{r}.pt", map_location="cpu", weights_only=True)
        probs_map.update(pl["probs"])
        s2_params = pl["params"]
    assert len(probs_map) == len(shard_queries), f"Expected {len(shard_queries)}, got {len(probs_map)}"

    torch.save({
        "probs": probs_map,
        "s1_preds": {q.query_id: s1_preds[q.query_id] for q in shard_queries},
        "s1_scores": {q.query_id: s1_scores[q.query_id] for q in shard_queries},
        "stage2_params": s2_params,
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
    }, out_file)
    shutil.rmtree(tmp_out, ignore_errors=True)
    print(f"Saved {out_file} ({len(probs_map)} queries)", flush=True)


if __name__ == "__main__":
    main()

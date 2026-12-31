"""Stage 2 + 3: Rerank Stage 1 PinPoint candidates with Qwen3-VL-Reranker-2B (2xGPU) & Score Fusion."""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import torch

from ml.config import Qwen3ModelConfig, RerankerConfig
from ml.pipeline import fuse_and_rerank, save_pinpoint_json
from ml.reranker import load_stage2_reranker
from ml.retriever import Qwen3VLRetriever, VectorSearch
from training.benchmark_stage1_pinpoint import prepare_pinpoint_subset
from training.evaluate import evaluate_by_group, evaluate_predictions
from training.predict_cirr_public import _stage1_worker


def _rerank_worker(rank: int, world_size: int, rcfg: RerankerConfig, q_items: list,
                   gallery: dict, cand_map: dict, s1_scores_map: dict, out_dir: str):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    reranker = load_stage2_reranker(
        rcfg.name, device=device, system_prompt=rcfg.system_prompt, instruct=rcfg.instruct,
        reranker_lora=rcfg.lora_path, label_multi_images=rcfg.label_multi_images,
        prune_vocab=rcfg.prune_vocab,
    )
    sub_qs = q_items[rank::world_size]
    probs_map = {}
    for q in sub_qs:
        cand_c = rcfg.top_c_two_image if (rcfg.top_c_two_image and len(q.reference_ids) > 1) else rcfg.top_c
        cids = cand_map[q.query_id][:cand_c]
        ref_paths = [gallery[r] for r in q.reference_ids]
        cand_paths = [gallery[c] for c in cids]
        probs_map[q.query_id] = reranker.score_candidates(ref_paths, q.instruction, cand_paths, batch_size=rcfg.batch_size)
    peak = torch.cuda.max_memory_allocated(device)
    torch.save({"probs": probs_map, "peak_vram": peak, "params": sum(p.numel() for p in reranker.parameters())},
               Path(out_dir) / f"rerank_rank_{rank}.pt")


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Qwen3-VL-Reranker-2B on PinPoint")
    parser.add_argument("--parquet", default="pinpoint-dataset/pinpoint_licensed.parquet")
    parser.add_argument("--image-dir", default=str(Path(tempfile.gettempdir()) / "pinpoint_images"))
    parser.add_argument("--out-dir", default="checkpoints/stage2_rerank")
    parser.add_argument("--reranker-model", default=None, help="Override Stage 2 HF model (e.g. OpenGVLab/InternVL3-1B-hf)")
    parser.add_argument("--max-queries", type=int, default=200)
    parser.add_argument("--top-c", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lora-adapter", default=None)
    parser.add_argument("--reranker-lora", default=None)
    parser.add_argument("--prune-vocab", type=int, default=None, help="Prune Stage 2 BPE vocab to N tokens")
    parser.add_argument("--stage1-cache", default=None, help="Path to load/save Stage 1 candidates (.pt)")
    parser.add_argument("--stage1-only", action="store_true", help="Only build Stage 1 cache, Oracle Hit@K & breakdown")
    parser.add_argument("--two-image-only", action="store_true", help="Filter PinPoint to 2-image queries only")
    parser.add_argument("--label-two-images", action="store_true", help="Prepend <img1>: / <img2>: labels for 2-image queries")
    parser.add_argument("--top-c-two-image", type=int, default=None, help="Override top-c for 2-image queries")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--run-official-eval", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = prepare_pinpoint_subset(
        Path(args.parquet), Path(args.image_dir),
        max_queries=args.max_queries, seed=args.seed, two_image_only=args.two_image_only,
    )
    print(f"Prepared {len(data.queries)} queries, {len(data.gallery)} gallery images")

    # Stage 1 retrieval (load from cache if present, else encode on 1 or 2 GPUs)
    num_gpus = torch.cuda.device_count() if torch.device(args.device).type == "cuda" else 0
    cache_path = Path(args.stage1_cache) if args.stage1_cache else None
    if cache_path and cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        s1_preds, s1_scores, s1_params = cached["preds"], cached["scores"], cached["stage1_params"]
        print(f"Loaded Stage 1 cache from {cache_path} ({len(s1_preds)} queries)")
    else:
        qcfg = Qwen3ModelConfig()
        if num_gpus > 1:
            import torch.multiprocessing as mp
            gallery_items = sorted(data.gallery.items())
            mp.spawn(
                _stage1_worker,
                args=(num_gpus, qcfg, gallery_items, data.queries, data.gallery, 8, str(out_dir), args.lora_adapter, args.label_two_images),
                nprocs=num_gpus, join=True,
            )
            g_ids, g_embs, q_pairs = [], [], []
            for r in range(num_gpus):
                p = torch.load(out_dir / f"s1_rank_{r}.pt", map_location="cpu", weights_only=True)
                g_ids.extend(p["g_ids"])
                if len(p["g_emb"]):
                    g_embs.append(p["g_emb"])
                for idx, emb in zip(p["q_indices"], p["q_emb"]):
                    q_pairs.append((idx, emb))
            g_emb = torch.cat(g_embs, dim=0)
            q_pairs.sort(key=lambda x: x[0])
            q_emb = torch.stack([e for _, e in q_pairs], dim=0)
            s1_params = 2127532032
        else:
            s1 = Qwen3VLRetriever.from_pretrained(
                qcfg.name, device=args.device, embed_dim=qcfg.embed_dim,
                query_instruction=qcfg.query_instruction, gallery_instruction=qcfg.gallery_instruction,
                use_system_prompt=qcfg.use_system_prompt, add_generation_prompt=qcfg.add_generation_prompt,
                lora_adapter=args.lora_adapter, label_multi_images=args.label_two_images,
            )
            g_ids = sorted(data.gallery.keys())
            g_emb = s1.encode_gallery_paths([data.gallery[i] for i in g_ids], batch_size=8)
            q_emb = s1.encode_queries(data.queries, data.gallery, batch_size=8)
            s1_params = sum(p.numel() for p in s1.parameters())
            del s1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        search = VectorSearch(g_ids, g_emb.to(args.device))
        ranked_ids, ranked_scores = search.search(q_emb.to(args.device), k=50, exclude_ids=[set(q.reference_ids) for q in data.queries])
        s1_preds = {q.query_id: r for q, r in zip(data.queries, ranked_ids)}
        s1_scores = {q.query_id: s for q, s in zip(data.queries, ranked_scores)}
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"preds": s1_preds, "scores": s1_scores, "stage1_params": s1_params}, cache_path)
            print(f"Saved Stage 1 cache to {cache_path}")

    s1_breakdown = evaluate_by_group(s1_preds, data.queries, ks=(1, 5, 10, 20, 30, 50))
    print("Stage 1 Oracle Hit@K:", json.dumps(s1_breakdown["oracle_hit"], indent=2))
    save_pinpoint_json(out_dir / "stage1_only.json", s1_preds)
    if args.stage1_only:
        s1_summary = {
            "stage1_params": s1_params,
            "oracle_hit": s1_breakdown["oracle_hit"],
            "results": {"stage1_only": evaluate_predictions(s1_preds, data.queries, ks=(1, 5, 10, 20, 30, 50))},
            "breakdown": {"stage1_only": s1_breakdown},
        }
        (out_dir / "stage1_summary.json").write_text(json.dumps(s1_summary, indent=2), encoding="utf-8")
        print(json.dumps(s1_summary, indent=2))
        return

    rcfg = RerankerConfig(
        top_c=args.top_c, top_c_two_image=args.top_c_two_image,
        batch_size=args.batch_size, lora_path=args.reranker_lora,
        label_multi_images=args.label_two_images, prune_vocab=args.prune_vocab,
    )
    if args.reranker_model:
        rcfg.name = args.reranker_model
    t0 = time.perf_counter()
    probs_map = {}
    if num_gpus > 1:
        import torch.multiprocessing as mp
        mp.spawn(_rerank_worker, args=(num_gpus, rcfg, data.queries, data.gallery, s1_preds, s1_scores, str(out_dir)),
                 nprocs=num_gpus, join=True)
        for r in range(num_gpus):
            payload = torch.load(out_dir / f"rerank_rank_{r}.pt", map_location="cpu", weights_only=True)
            probs_map.update(payload["probs"])
        s2_params = payload["params"]
    else:
        reranker = load_stage2_reranker(
            rcfg.name, device=args.device, system_prompt=rcfg.system_prompt, instruct=rcfg.instruct,
            reranker_lora=rcfg.lora_path, label_multi_images=rcfg.label_multi_images,
            prune_vocab=rcfg.prune_vocab,
        )
        s2_params = sum(p.numel() for p in reranker.parameters())
        for q in data.queries:
            cand_c = rcfg.top_c_two_image if (rcfg.top_c_two_image and len(q.reference_ids) > 1) else rcfg.top_c
            cids = s1_preds[q.query_id][:cand_c]
            probs_map[q.query_id] = reranker.score_candidates([data.gallery[r] for r in q.reference_ids], q.instruction, [data.gallery[c] for c in cids], batch_size=rcfg.batch_size)
    rerank_secs = time.perf_counter() - t0
    torch.save(probs_map, out_dir / "stage2_probs.pt")

    summary = {"stage1_params": s1_params, "stage2_params": s2_params, "total_params": s1_params + s2_params,
               "rerank_seconds": rerank_secs, "seconds_per_query": rerank_secs / max(1, len(data.queries)),
               "oracle_hit": s1_breakdown["oracle_hit"], "results": {}, "breakdown": {"stage1_only": s1_breakdown}}
    summary["results"]["stage1_only"] = evaluate_predictions(s1_preds, data.queries, ks=(1, 5, 10, 20, 30, 50))

    for alpha in (0.0, 0.3, 0.5, 0.7):
        fused_preds = {}
        for q in data.queries:
            c_len = len(probs_map[q.query_id])
            cids = s1_preds[q.query_id][:c_len]
            tail = s1_preds[q.query_id][c_len:]
            fused_preds[q.query_id] = fuse_and_rerank(cids, s1_scores[q.query_id][:c_len], probs_map[q.query_id], alpha=alpha, tail_ids=tail)
        tag = f"alpha_{alpha:.1f}".replace(".", "_")
        p_json = out_dir / f"reranked_{tag}.json"
        save_pinpoint_json(p_json, fused_preds)
        summary["results"][tag] = evaluate_predictions(fused_preds, data.queries, ks=(1, 5, 10, 20, 30, 50))
        summary["breakdown"][tag] = evaluate_by_group(fused_preds, data.queries, ks=(1, 5, 10, 20, 30, 50))
        if args.run_official_eval:
            subprocess.run([sys.executable, "pinpoint-dataset/evaluate.py", "--results", str(p_json),
                            "--ground_truth", args.parquet, "--output", str(out_dir / f"{tag}_official.csv")], check=True)

    (out_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

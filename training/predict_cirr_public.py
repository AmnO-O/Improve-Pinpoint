"""Run Stage 1 (+ optional Stage 2/3 Reranker) on CIRR-Public and export submission.csv + submission.zip."""
import argparse
import csv
import json
from pathlib import Path
import time
import zipfile
import torch

from ml.config import Qwen3ModelConfig, RerankerConfig
from ml.pipeline import fuse_and_rerank, slerp_embeddings
from ml.reranker import load_stage2_reranker
from ml.retriever import Qwen3VLRetriever, VectorSearch
from training.datasets.cirr import load_cirr
from training.datasets.cirr_public import load_cirr_public
from training.evaluate import evaluate_predictions


def write_submission_zip(predictions: dict[str, list[str]], queries, csv_path: Path, zip_path: Path | None = None):
    """Write UTF-8 submission.csv (header: input_id,image_ids) and zip with submission.csv at root."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["input_id", "image_ids"])
        for q in queries:
            items = predictions.get(q.query_id, [])[:50]
            writer.writerow([q.query_id, json.dumps(items)])

    if zip_path is not None:
        zip_path = Path(zip_path)
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(csv_path, arcname="submission.csv")


def _stage1_worker(rank: int, world_size: int, qcfg: Qwen3ModelConfig, gallery_items: list,
                   queries: list, gallery_map: dict, batch_size: int, out_dir: str, lora_adapter: str | None,
                   label_multi_images: bool = False):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    retriever = Qwen3VLRetriever.from_pretrained(
        qcfg.name, device=device, embed_dim=qcfg.embed_dim,
        query_instruction=qcfg.query_instruction, gallery_instruction=qcfg.gallery_instruction,
        use_system_prompt=qcfg.use_system_prompt, add_generation_prompt=qcfg.add_generation_prompt,
        lora_adapter=lora_adapter, label_multi_images=label_multi_images,
    )
    sub_g = gallery_items[rank::world_size]
    g_ids = [k for k, _ in sub_g]
    g_emb = retriever.encode_gallery_paths([p for _, p in sub_g], batch_size=batch_size) if sub_g else torch.empty(0)
    sub_q = queries[rank::world_size]
    q_emb = retriever.encode_queries(sub_q, gallery_map, batch_size=batch_size) if sub_q else torch.empty(0)
    torch.save({
        "g_ids": g_ids,
        "g_emb": g_emb,
        "q_indices": list(range(rank, len(queries), world_size)),
        "q_emb": q_emb,
    }, Path(out_dir) / f"s1_rank_{rank}.pt")


def _rerank_worker(rank: int, world_size: int, rcfg: RerankerConfig, queries: list,
                   gallery: dict, cand_map: dict, out_dir: str):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    reranker = load_stage2_reranker(
        rcfg.name, device=device, system_prompt=rcfg.system_prompt, instruct=rcfg.instruct,
        reranker_lora=rcfg.lora_path, prune_vocab=rcfg.prune_vocab, max_pixels=rcfg.max_pixels,
    )
    logits = {}
    for q in queries[rank::world_size]:
        cids = cand_map[q.query_id][:rcfg.top_c]
        logits[q.query_id] = reranker.score_candidates(
            [gallery[r] for r in q.reference_ids], q.instruction,
            [gallery[c] for c in cids],
            batch_size=rcfg.batch_size,
            return_logits=True,
        )
    probs = {qid: torch.sigmoid(torch.tensor(ls, dtype=torch.float32)).tolist() for qid, ls in logits.items()}
    torch.save({"logits": logits, "probs": probs, "params": sum(p.numel() for p in reranker.parameters())}, Path(out_dir) / f"s2_rank_{rank}.pt")


def main():
    parser = argparse.ArgumentParser(description="CIRR-Public Inference & Submission Generator")
    parser.add_argument("--public-source", default=None, help="Path to public-inputs.zip, cirr-public-data.zip, or extracted dir")
    parser.add_argument("--image-root", default=None, help="Root folder containing dev/ images from CIRR")
    parser.add_argument("--cirr-val-root", default=None, help="Optional CIRR root (anhngzv/cirr-cir) to eval val split directly")
    parser.add_argument("--max-queries", type=int, default=0, help="Limit queries for fast CIRR eval (0 = all)")
    parser.add_argument("--stage1-cache", default=None, help="Optional Stage 1 predictions/scores cache (.pt)")
    parser.add_argument("--out-dir", default="checkpoints/cirr_public")
    parser.add_argument("--model-name", default=None, help="Optional Stage 1 HF model name (e.g. Alibaba-NLP/core-emb-2b)")
    parser.add_argument("--lora-adapter", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--reranker-model", default=None)
    parser.add_argument("--reranker-lora", default=None)
    parser.add_argument("--prune-vocab", type=int, default=0, help="Prune Stage 2 BPE vocab to N tokens (0 to disable; 25000 for <=4B)")
    parser.add_argument("--top-c", type=int, default=20)
    parser.add_argument("--rerank-batch-size", type=int, default=2)
    parser.add_argument("--max-pixels", type=int, default=448 * 448, help="Max pixels per image in Stage 2 reranker")
    parser.add_argument("--rerank-instruct", default=None, help="Optional custom <Instruct> string for Stage 2 reranker")
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--fusion-mode", choices=("temp_softmax", "z_logit"), default="temp_softmax")
    parser.add_argument("--t1", type=float, default=0.12)
    parser.add_argument("--t2", type=float, default=5.0)
    parser.add_argument("--slerp-alpha", type=float, default=None, help="Optional SLERP reference anchoring alpha (e.g. 0.90 for 0.7496 on CIRR)")
    parser.add_argument("--ref-weight", type=float, default=0.0, help="Optional reference-image cosine similarity weight in Stage 3 fusion (e.g. 0.20 for 0.7491 LB)")
    parser.add_argument("--fusion-weights", default=None, help="Optional 5 comma-separated weights: w_z1,w_z2,w_rrf_s1,w_raw_s1,w_raw_s2_logit")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.cirr_val_root:
        data = load_cirr(args.cirr_val_root, split="val")
        if args.max_queries > 0:
            data.queries = data.queries[:args.max_queries]
    else:
        assert args.public_source and args.image_root, "Provide --cirr-val-root or (--public-source and --image-root)"
        data = load_cirr_public(args.public_source, args.image_root, split="val")
        if args.max_queries > 0:
            data.queries = data.queries[:args.max_queries]
    print(f"Loaded CIRR: {len(data.queries)} queries, {len(data.gallery)} gallery images")

    qcfg = Qwen3ModelConfig(name=args.model_name) if args.model_name else Qwen3ModelConfig()
    num_gpus = torch.cuda.device_count() if torch.device(args.device).type == "cuda" else 0
    g_ids, g_emb = None, None
    cache_path = Path(args.stage1_cache) if args.stage1_cache else None
    if cache_path and cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        predictions, scores_map, s1_params = cached["preds"], cached["scores"], cached.get("stage1_params", 2127532032)
        g_ids, g_emb = cached.get("g_ids"), cached.get("g_emb")
        if args.slerp_alpha is not None and cached.get("slerp_alpha") != args.slerp_alpha:
            print(f"WARNING: --slerp-alpha={args.slerp_alpha} ignored because Stage 1 cache {cache_path} was precomputed with slerp_alpha={cached.get('slerp_alpha')}", flush=True)
        g_sample = next(iter(data.gallery))
        g_prefix = g_sample.rsplit(":", 1)[0] + ":" if ":" in g_sample else ""
        q_sample = data.queries[0].query_id
        q_prefix = q_sample.rsplit(":", 1)[0] + ":" if ":" in q_sample else ""
        if predictions and q_prefix and not next(iter(predictions)).startswith(q_prefix):
            predictions = {f"{q_prefix}{k}": [c if (not g_prefix or c.startswith(g_prefix)) else f"{g_prefix}{c}" for c in v] for k, v in predictions.items()}
            scores_map = {f"{q_prefix}{k}": v for k, v in scores_map.items()}
        assert all(q.query_id in predictions and len(predictions[q.query_id]) >= args.top_c for q in data.queries), "Stage 1 cache missing queries or candidates"
        missing_g = {c for q in data.queries for c in predictions[q.query_id][:args.top_c] if c not in data.gallery}
        assert not missing_g, f"Stage 1 cache has {len(missing_g)} candidate IDs not in gallery, e.g. {next(iter(missing_g))}"
        print(f"Loaded Stage 1 cache from {cache_path}")
    else:
        if num_gpus > 1:
            import torch.multiprocessing as mp
            gallery_items = sorted(data.gallery.items())
            mp.spawn(
                _stage1_worker,
                args=(num_gpus, qcfg, gallery_items, data.queries, data.gallery, args.batch_size, str(out_dir), args.lora_adapter),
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
                lora_adapter=args.lora_adapter,
            )
            g_ids = sorted(data.gallery.keys())
            g_emb = s1.encode_gallery_paths([data.gallery[i] for i in g_ids], batch_size=args.batch_size)
            q_emb = s1.encode_queries(data.queries, data.gallery, batch_size=args.batch_size)
            s1_params = sum(p.numel() for p in s1.parameters())
            del s1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if args.slerp_alpha is not None:
            g_id2idx = {gid: idx for idx, gid in enumerate(g_ids)}
            g_norm = g_emb.float()
            g_norm = g_norm / (g_norm.norm(dim=-1, keepdim=True) + 1e-6)
            q_anchored = []
            for qi, q in enumerate(data.queries):
                r_idxs = [g_id2idx[r] for r in q.reference_ids if r in g_id2idx]
                if r_idxs:
                    r_mean = g_norm[r_idxs].mean(dim=0, keepdim=True)
                    q_anchored.append(slerp_embeddings(r_mean, q_emb[qi:qi + 1], float(args.slerp_alpha)).squeeze(0))
                else:
                    q_anchored.append(q_emb[qi].float())
            q_emb = torch.stack(q_anchored, dim=0).to(dtype=g_emb.dtype)

        search = VectorSearch(g_ids, g_emb.to(args.device))
        ranked_ids, ranked_scores = search.search(
            q_emb.to(args.device), k=50, exclude_ids=[set(q.reference_ids) for q in data.queries]
        )
        predictions = {q.query_id: r for q, r in zip(data.queries, ranked_ids)}
        scores_map = {q.query_id: s for q, s in zip(data.queries, ranked_scores)}
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"preds": predictions, "scores": scores_map, "stage1_params": s1_params, "g_ids": g_ids, "g_emb": g_emb.cpu(), "slerp_alpha": args.slerp_alpha}, cache_path)

    s1_metrics = evaluate_predictions(predictions, data.queries, ks=(1, 5, 10, 25, 50)) if args.cirr_val_root else None
    s2_params, rerank_secs = 0, 0.0
    if args.rerank:
        prune_vocab = args.prune_vocab if args.prune_vocab and args.prune_vocab > 0 else None
        rcfg = RerankerConfig(
            top_c=args.top_c, batch_size=args.rerank_batch_size,
            fusion_alpha=args.alpha, lora_path=args.reranker_lora, prune_vocab=prune_vocab,
            max_pixels=args.max_pixels,
        )
        if args.rerank_instruct:
            rcfg.instruct = args.rerank_instruct
        if args.reranker_model:
            rcfg.name = args.reranker_model
        t0 = time.perf_counter()
        logits_map = {}
        if num_gpus > 1:
            import torch.multiprocessing as mp
            mp.spawn(_rerank_worker, args=(num_gpus, rcfg, data.queries, data.gallery, predictions, str(out_dir)),
                     nprocs=num_gpus, join=True)
            for r in range(num_gpus):
                pl = torch.load(out_dir / f"s2_rank_{r}.pt", map_location="cpu", weights_only=True)
                logits_map.update(pl["logits"])
                s2_params = pl["params"]
        else:
            reranker = load_stage2_reranker(rcfg.name, device=args.device, system_prompt=rcfg.system_prompt, instruct=rcfg.instruct, reranker_lora=rcfg.lora_path, prune_vocab=rcfg.prune_vocab, max_pixels=rcfg.max_pixels)
            s2_params = sum(p.numel() for p in reranker.parameters())
            for q in data.queries:
                cids = predictions[q.query_id][:rcfg.top_c]
                logits_map[q.query_id] = reranker.score_candidates(
                    [data.gallery[r] for r in q.reference_ids], q.instruction, [data.gallery[c] for c in cids],
                    batch_size=rcfg.batch_size, return_logits=True,
                )
        rerank_secs = time.perf_counter() - t0
        fusion_weights = [float(x) for x in args.fusion_weights.split(",")] if args.fusion_weights else None
        g_norm_cpu, g_id2idx = (None, {})
        if float(args.ref_weight) != 0.0 and g_emb is not None and g_ids is not None:
            g_id2idx = {gid: idx for idx, gid in enumerate(g_ids)}
            g_norm_cpu = g_emb.float()
            g_norm_cpu = g_norm_cpu / (g_norm_cpu.norm(dim=-1, keepdim=True) + 1e-6)
        fused = {}
        for q in data.queries:
            cids = predictions[q.query_id][:rcfg.top_c]
            ref_scores = None
            if g_norm_cpu is not None:
                r_idxs = [g_id2idx[r] for r in q.reference_ids if r in g_id2idx]
                if r_idxs:
                    r_mean = g_norm_cpu[r_idxs].mean(dim=0)
                    r_mean = r_mean / (r_mean.norm() + 1e-6)
                    ref_scores = [float(g_norm_cpu[g_id2idx[c]] @ r_mean) if c in g_id2idx else 0.0 for c in cids]
            fused[q.query_id] = fuse_and_rerank(
                cids,
                scores_map[q.query_id][:rcfg.top_c],
                logits_map[q.query_id],
                alpha=args.alpha,
                tail_ids=predictions[q.query_id][rcfg.top_c:],
                fusion_weights=fusion_weights,
                fusion_mode=args.fusion_mode,
                t1=args.t1,
                t2=args.t2,
                scores_are_logits=True,
                ref_scores=ref_scores,
                ref_weight=args.ref_weight,
            )
        predictions = fused

    if args.cirr_val_root:
        s2_metrics = evaluate_predictions(predictions, data.queries, ks=(1, 5, 10, 25, 50))
        summary = {
            "stage1_params": s1_params, "stage2_params": s2_params, "total_params": s1_params + s2_params,
            "rerank_seconds": rerank_secs, "seconds_per_query": rerank_secs / max(1, len(data.queries)),
            "stage1_only": s1_metrics, "reranked": s2_metrics,
        }
        (out_dir / "cirr_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))

    csv_path = out_dir / "submission.csv"
    zip_path = out_dir / "submission.zip"
    write_submission_zip(predictions, data.queries, csv_path, zip_path)
    print(f"Saved {csv_path} and {zip_path} ({len(data.queries)} rows)")


if __name__ == "__main__":
    main()

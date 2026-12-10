"""Score Stage-1 mined candidates with a large Teacher reranker (e.g. Qwen3-VL-Reranker-8B 4-bit) and save raw logits."""
import argparse
import json
from pathlib import Path
import time
import torch

from ml.reranker import DEFAULT_INSTRUCT, DEFAULT_SYSTEM_PROMPT, load_stage2_reranker
from training.datasets.cirr import load_cirr, split_cirr_train_dev
from training.evaluate import evaluate_predictions


def _teacher_worker(rank: int, world_size: int, args, queries: list, gallery: dict, mined_map: dict, out_dir: str):
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    reranker = load_stage2_reranker(
        args.teacher_model, device=device, system_prompt=DEFAULT_SYSTEM_PROMPT, instruct=DEFAULT_INSTRUCT,
        max_pixels=args.max_pixels, load_in_4bit=args.load_in_4bit,
    )
    logits_map, cands_map = {}, {}
    shard = queries[rank::world_size]
    for i, q in enumerate(shard, 1):
        cids = mined_map[q.query_id][:args.top_c]
        cands_map[q.query_id] = cids
        logits_map[q.query_id] = reranker.score_candidates(
            [gallery[r] for r in q.reference_ids],
            q.instruction,
            [gallery[c] for c in cids],
            batch_size=args.batch_size,
            return_logits=True,
        )
        if rank == 0 and (i % 50 == 0 or i == len(shard)):
            print(f"[rank 0] scored {i}/{len(shard)} queries", flush=True)
    torch.save({"logits": logits_map, "cands": cands_map}, Path(out_dir) / f"teacher_rank_{rank}.pt")


def main():
    parser = argparse.ArgumentParser(description="Score CIRR train/dev Top-C with Teacher reranker and save full soft logits")
    parser.add_argument("--cirr-root", required=True)
    parser.add_argument("--mined-cache", required=True)
    parser.add_argument("--out-dir", default="checkpoints/teacher8b")
    parser.add_argument("--teacher-model", default="Qwen/Qwen3-VL-Reranker-8B")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--train-queries", type=int, default=1000)
    parser.add_argument("--dev-size", type=int, default=500)
    parser.add_argument("--eval-queries", type=int, default=200)
    parser.add_argument("--top-c", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-pixels", type=int, default=448 * 448)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full_train = load_cirr(args.cirr_root, split="train")
    train_sub, dev_sub = split_cirr_train_dev(full_train, dev_size=args.dev_size, seed=args.seed)
    mined_map = torch.load(args.mined_cache, map_location="cpu", weights_only=True)

    train_qs = [q for q in train_sub.queries if q.query_id in mined_map][:args.train_queries]
    dev_qs = [q for q in dev_sub.queries if q.query_id in mined_map][:args.eval_queries]
    all_qs = train_qs + dev_qs
    print(f"Scoring {len(train_qs)} train + {len(dev_qs)} dev queries (top-{args.top_c}) with {args.teacher_model} (4bit={args.load_in_4bit})")

    t0 = time.perf_counter()
    num_gpus = torch.cuda.device_count()
    logits_map, cands_map = {}, {}
    if num_gpus > 1:
        from huggingface_hub import snapshot_download
        snapshot_download(args.teacher_model)
        import torch.multiprocessing as mp
        mp.spawn(_teacher_worker, args=(num_gpus, args, all_qs, full_train.gallery, mined_map, str(out_dir)), nprocs=num_gpus, join=True)
        for r in range(num_gpus):
            pl = torch.load(out_dir / f"teacher_rank_{r}.pt", map_location="cpu", weights_only=True)
            logits_map.update(pl["logits"])
            cands_map.update(pl["cands"])
    else:
        _teacher_worker(0, 1, args, all_qs, full_train.gallery, mined_map, str(out_dir))
        pl = torch.load(out_dir / "teacher_rank_0.pt", map_location="cpu", weights_only=True)
        logits_map, cands_map = pl["logits"], pl["cands"]

    elapsed = time.perf_counter() - t0
    out_pt = out_dir / "cirr_teacher8b_scores.pt"
    torch.save({
        "model": args.teacher_model,
        "load_in_4bit": args.load_in_4bit,
        "top_c": args.top_c,
        "logits": logits_map,
        "cands": cands_map,
    }, out_pt)

    dev_preds = {
        q.query_id: [cid for _, cid in sorted(zip(logits_map[q.query_id], cands_map[q.query_id]), key=lambda x: (-x[0], x[1]))]
        for q in dev_qs
    }
    dev_metrics = evaluate_predictions(dev_preds, dev_qs, ks=(1, 5, 10))
    summary = {
        "teacher_model": args.teacher_model,
        "load_in_4bit": args.load_in_4bit,
        "scored_queries": len(all_qs),
        "seconds": elapsed,
        "seconds_per_query": elapsed / max(1, len(all_qs)),
        "cirr_dev": dev_metrics,
    }
    (out_dir / "teacher_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

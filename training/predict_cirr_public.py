"""Run Stage 1 (+ optional Stage 2/3 Reranker) on CIRR-Public and export submission.csv + submission.zip."""
import argparse
import csv
import json
from pathlib import Path
import zipfile
import torch

from ml.config import Qwen3ModelConfig, RerankerConfig
from ml.pipeline import fuse_and_rerank
from ml.reranker import load_stage2_reranker
from ml.retriever import Qwen3VLRetriever, VectorSearch
from training.datasets.cirr_public import load_cirr_public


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
        reranker_lora=rcfg.lora_path,
    )
    probs = {}
    for q in queries[rank::world_size]:
        cids = cand_map[q.query_id][:rcfg.top_c]
        probs[q.query_id] = reranker.score_candidates(
            [gallery[r] for r in q.reference_ids], q.instruction, [gallery[c] for c in cids], batch_size=rcfg.batch_size
        )
    torch.save({"probs": probs}, Path(out_dir) / f"s2_rank_{rank}.pt")


def main():
    parser = argparse.ArgumentParser(description="CIRR-Public Inference & Submission Generator")
    parser.add_argument("--public-source", required=True, help="Path to public-inputs.zip, cirr-public-data.zip, or extracted dir")
    parser.add_argument("--image-root", required=True, help="Root folder containing dev/ images from CIRR")
    parser.add_argument("--out-dir", default="checkpoints/cirr_public")
    parser.add_argument("--lora-adapter", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--reranker-model", default=None)
    parser.add_argument("--reranker-lora", default=None)
    parser.add_argument("--top-c", type=int, default=20)
    parser.add_argument("--rerank-batch-size", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_cirr_public(args.public_source, args.image_root, split="val")
    print(f"Loaded CIRR-Public: {len(data.queries)} queries, {len(data.gallery)} gallery images")

    qcfg = Qwen3ModelConfig()
    num_gpus = torch.cuda.device_count() if torch.device(args.device).type == "cuda" else 0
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
        del s1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    search = VectorSearch(g_ids, g_emb.to(args.device))
    ranked_ids, ranked_scores = search.search(
        q_emb.to(args.device), k=50, exclude_ids=[set(q.reference_ids) for q in data.queries]
    )
    predictions = {q.query_id: r for q, r in zip(data.queries, ranked_ids)}
    scores_map = {q.query_id: s for q, s in zip(data.queries, ranked_scores)}

    if args.rerank:
        rcfg = RerankerConfig(
            top_c=args.top_c, batch_size=args.rerank_batch_size,
            fusion_alpha=args.alpha, lora_path=args.reranker_lora,
        )
        if args.reranker_model:
            rcfg.name = args.reranker_model
        probs_map = {}
        if num_gpus > 1:
            import torch.multiprocessing as mp
            mp.spawn(_rerank_worker, args=(num_gpus, rcfg, data.queries, data.gallery, predictions, str(out_dir)),
                     nprocs=num_gpus, join=True)
            for r in range(num_gpus):
                probs_map.update(torch.load(out_dir / f"s2_rank_{r}.pt", map_location="cpu", weights_only=True)["probs"])
        else:
            reranker = load_stage2_reranker(rcfg.name, device=args.device, system_prompt=rcfg.system_prompt, instruct=rcfg.instruct, reranker_lora=rcfg.lora_path)
            for q in data.queries:
                cids = predictions[q.query_id][:rcfg.top_c]
                probs_map[q.query_id] = reranker.score_candidates(
                    [data.gallery[r] for r in q.reference_ids], q.instruction, [data.gallery[c] for c in cids], batch_size=rcfg.batch_size
                )
        predictions = {
            q.query_id: fuse_and_rerank(
                predictions[q.query_id][:rcfg.top_c],
                scores_map[q.query_id][:rcfg.top_c],
                probs_map[q.query_id],
                alpha=args.alpha,
                tail_ids=predictions[q.query_id][rcfg.top_c:],
            )
            for q in data.queries
        }

    csv_path = out_dir / "submission.csv"
    zip_path = out_dir / "submission.zip"
    write_submission_zip(predictions, data.queries, csv_path, zip_path)
    print(f"Saved {csv_path} and {zip_path} ({len(data.queries)} rows)")


if __name__ == "__main__":
    main()

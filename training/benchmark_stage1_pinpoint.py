"""Phase 1: Head-to-head Stage 1 Zero-shot Benchmark on PinPoint (BGE-VL-large vs Qwen3-VL-Embedding-2B)."""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
import torch
from PIL import Image
from torch.nn import functional as F

from ml.config import ModelConfig
from ml.indexer import PoolerCache, build_pooler_cache, merge_pooler_shards
from ml.pipeline import retrieve_top_c, save_pinpoint_json
from ml.retriever import BGERetriever, VectorSearch
from training.datasets import Query, RetrievalData
from training.datasets.pinpoint import normalize_query_id
from training.evaluate import evaluate_predictions


def signature_to_url(signature: str) -> str:
    return f"https://i.pinimg.com/736x/{signature[:2]}/{signature[2:4]}/{signature[4:6]}/{signature}.jpg"


def _download_one(signature: str, image_dir: Path, timeout: float = 8.0):
    dest = image_dir / f"{signature}.jpg"
    if dest.is_file() and dest.stat().st_size > 0:
        return signature, dest
    url = signature_to_url(signature)
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if not data:
            return signature, None
        dest.write_bytes(data)
        with Image.open(dest) as img:
            img.verify()
        return signature, dest
    except Exception:
        if dest.exists():
            dest.unlink(missing_ok=True)
        return signature, None


def prepare_pinpoint_subset(
    parquet_path: Path,
    image_dir: Path,
    max_queries: int = 1000,
    workers: int = 16,
    seed: int = 42,
):
    """Stratified-sample up to max_queries PinPoint queries (seeded, reproducible) and download images."""
    image_dir.mkdir(parents=True, exist_ok=True)
    df_full = pd.read_parquet(parquet_path)
    if max_queries < len(df_full) and "query_category" in df_full.columns:
        sampled = []
        for _, grp in df_full.groupby("query_category", sort=True):
            n = max(1, round(len(grp) * max_queries / len(df_full)))
            sampled.append(grp.sample(n=min(len(grp), n), random_state=seed))
        df = pd.concat(sampled)
        if len(df) > max_queries:
            df = df.sample(n=max_queries, random_state=seed)
        df = df.sort_values("query_id")
    else:
        df = df_full.head(max_queries)
    rows = df.to_dict("records")

    needed_sigs = set()
    for row in rows:
        for col in ("query_image_signature", "query_image_signature2"):
            val = row.get(col)
            if val is not None and str(val) not in {"", "nan", "None"}:
                needed_sigs.add(str(val))
        for sig in row.get("positive_candidates", []):
            needed_sigs.add(str(sig))
        for sig in row.get("negative_candidates", []):
            needed_sigs.add(str(sig))

    gallery = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download_one, sig, image_dir) for sig in sorted(needed_sigs)]
        for fut in as_completed(futures):
            sig, path = fut.result()
            if path is not None:
                gallery[sig] = path

    queries = []
    for row in rows:
        refs = tuple(
            str(row[col])
            for col in ("query_image_signature", "query_image_signature2")
            if row.get(col) is not None and str(row[col]) not in {"", "nan", "None"}
        )
        if not refs or any(r not in gallery for r in refs):
            continue
        positives = tuple(str(x) for x in row.get("positive_candidates", []) if str(x) in gallery)
        if not positives:
            continue
        negatives = tuple(str(x) for x in row.get("negative_candidates", []) if str(x) in gallery)
        queries.append(
            Query(
                query_id=normalize_query_id(row["query_id"]),
                reference_ids=refs,
                instruction=str(row["instruction"]),
                positive_ids=positives,
                negative_ids=negatives,
                group=str(row.get("category", "default")),
            )
        )

    return RetrievalData(queries=queries, gallery=gallery, split="test", protocol="pinpoint_subset")


def last_token_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padded = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padded:
        return last_hidden_state[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    batch_idx = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
    return last_hidden_state[batch_idx, seq_lens]


class Qwen3VLEmbedder:
    """Zero-shot wrapper for Qwen/Qwen3-VL-Embedding-2B using transformers."""

    def __init__(self, model_name="Qwen/Qwen3-VL-Embedding-2B", device="cuda"):
        from transformers import AutoModel, AutoProcessor

        self.device = torch.device(device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
        self.model = AutoModel.from_pretrained(
            model_name, torch_dtype=dtype, trust_remote_code=True
        ).to(self.device)
        self.model.eval()

    @property
    def num_parameters(self):
        return sum(p.numel() for p in self.model.parameters())

    def _encode_messages(self, messages_list, pil_images_list):
        texts = [
            self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in messages_list
        ]
        flat_images = [img for imgs in pil_images_list for img in imgs]
        inputs = self.processor(
            text=texts,
            images=flat_images if flat_images else None,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs, return_dict=True)
            hidden = getattr(outputs, "last_hidden_state", None)
            if hidden is None:
                hidden = outputs.hidden_states[-1]
            emb = last_token_pool(hidden, inputs["attention_mask"])
            return F.normalize(emb.float(), dim=-1)

    def encode_gallery(self, gallery: dict[str, Path], batch_size: int = 8):
        ids = sorted(gallery.keys())
        chunks = []
        for start in range(0, len(ids), batch_size):
            batch_ids = ids[start:start + batch_size]
            msgs, imgs = [], []
            for gid in batch_ids:
                with Image.open(gallery[gid]) as im:
                    imgs.append([im.convert("RGB")])
                msgs.append([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Represent this image for retrieval."}]}])
            chunks.append(self._encode_messages(msgs, imgs).cpu())
        return ids, torch.cat(chunks, dim=0)

    def encode_queries(self, queries: list[Query], gallery: dict[str, Path], batch_size: int = 8):
        chunks = []
        for start in range(0, len(queries), batch_size):
            batch = queries[start:start + batch_size]
            msgs, imgs = [], []
            for q in batch:
                q_imgs = []
                content = []
                for ref_id in q.reference_ids:
                    with Image.open(gallery[ref_id]) as im:
                        q_imgs.append(im.convert("RGB"))
                    content.append({"type": "image"})
                content.append({"type": "text", "text": f"Find the target image matching this modification: {q.instruction}"})
                imgs.append(q_imgs)
                msgs.append([{"role": "user", "content": content}])
            chunks.append(self._encode_messages(msgs, imgs).cpu())
        return torch.cat(chunks, dim=0)


def _bge_worker(rank: int, world_size: int, model_name: str, revision: str, fusion: str,
                gallery_items: list, out_dir: str, batch_size: int):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    model = BGERetriever.from_pretrained(model_name, revision, device=device, fusion=fusion)
    sub_gallery = dict(gallery_items[rank::world_size])
    if sub_gallery:
        build_pooler_cache(model, sub_gallery, Path(out_dir) / f"bge_shard_{rank}", batch_size=batch_size, dtype="float16")


def eval_bge(data: RetrievalData, device: str, out_dir: Path, batch_size: int = 32):
    mcfg = ModelConfig()
    cache_dir = out_dir / "bge_pooler_cache"
    num_gpus = torch.cuda.device_count() if torch.device(device).type == "cuda" else 0

    t_enc0 = time.perf_counter()
    if num_gpus > 1:
        import torch.multiprocessing as mp
        gallery_items = sorted(data.gallery.items())
        mp.spawn(
            _bge_worker,
            args=(num_gpus, mcfg.name, mcfg.revision, mcfg.fusion, gallery_items, str(out_dir), batch_size),
            nprocs=num_gpus,
            join=True,
        )
        shard_dirs = [out_dir / f"bge_shard_{r}" for r in range(num_gpus) if (out_dir / f"bge_shard_{r}" / "pooler.pt").exists()]
        merge_pooler_shards(shard_dirs, cache_dir)
        model = BGERetriever.from_pretrained(mcfg.name, mcfg.revision, device=device, fusion=mcfg.fusion)
    else:
        model = BGERetriever.from_pretrained(mcfg.name, mcfg.revision, device=device, fusion=mcfg.fusion)
        if torch.device(device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        build_pooler_cache(model, data.gallery, cache_dir, batch_size=batch_size, dtype="float16")
    enc_secs = time.perf_counter() - t_enc0

    cache = PoolerCache(cache_dir)
    out = retrieve_top_c(model, data, cache, VectorSearch, k=50, batch_size=batch_size, mode="composed")
    pred_path = out_dir / "pp_bge_zs.json"
    save_pinpoint_json(pred_path, out["predictions"])
    metrics = evaluate_predictions(out["predictions"], data.queries, ks=(1, 5, 10, 25, 50))
    return {
        "model": f"{mcfg.name} ({max(1, num_gpus)}xGPU)" if num_gpus > 1 else mcfg.name,
        "parameters": sum(p.numel() for p in model.parameters()),
        "gallery_encode_seconds": enc_secs,
        "gallery_images_per_sec": len(data.gallery) / max(1e-6, enc_secs),
        "query_seconds_per_query": out["timing"]["mean_seconds_per_query"],
        "peak_vram_gb": max(out["timing"]["peak_vram_bytes"], torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else 0) / (1024 ** 3),
        "metrics": metrics,
        "predictions_path": str(pred_path),
    }


def _qwen3_worker(rank: int, world_size: int, model_name: str, gallery_items: list, queries: list,
                  gallery_map: dict, batch_size: int, out_dir: str):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    embedder = Qwen3VLEmbedder(model_name, device=device)

    sub_gallery = dict(gallery_items[rank::world_size])
    g_ids, g_emb = embedder.encode_gallery(sub_gallery, batch_size=batch_size) if sub_gallery else ([], torch.empty(0))

    sub_queries = queries[rank::world_size]
    q_emb = embedder.encode_queries(sub_queries, gallery_map, batch_size=batch_size) if sub_queries else torch.empty(0)
    peak = torch.cuda.max_memory_allocated(device)
    torch.save({
        "g_ids": g_ids,
        "g_emb": g_emb,
        "q_indices": list(range(rank, len(queries), world_size)),
        "q_emb": q_emb,
        "params": embedder.num_parameters,
        "peak_vram": peak,
    }, Path(out_dir) / f"qwen3_rank_{rank}.pt")


def eval_qwen3(data: RetrievalData, device: str, out_dir: Path, batch_size: int = 8):
    num_gpus = torch.cuda.device_count() if torch.device(device).type == "cuda" else 0
    if num_gpus > 1:
        import torch.multiprocessing as mp

        gallery_items = sorted(data.gallery.items())
        t0 = time.perf_counter()
        mp.spawn(
            _qwen3_worker,
            args=(num_gpus, "Qwen/Qwen3-VL-Embedding-2B", gallery_items, data.queries, data.gallery, batch_size, str(out_dir)),
            nprocs=num_gpus,
            join=True,
        )
        total_secs = time.perf_counter() - t0
        g_ids, g_embs, q_pairs = [], [], []
        num_params, peak_vram = 0, 0
        for rank in range(num_gpus):
            payload = torch.load(out_dir / f"qwen3_rank_{rank}.pt", map_location="cpu", weights_only=True)
            g_ids.extend(payload["g_ids"])
            if len(payload["g_emb"]):
                g_embs.append(payload["g_emb"])
            for idx, emb in zip(payload["q_indices"], payload["q_emb"]):
                q_pairs.append((idx, emb))
            num_params = payload["params"]
            peak_vram = max(peak_vram, payload["peak_vram"])
        gallery_emb = torch.cat(g_embs, dim=0)
        q_pairs.sort(key=lambda x: x[0])
        q_emb = torch.stack([e for _, e in q_pairs], dim=0).to(device)
        search = VectorSearch(g_ids, gallery_emb.to(device))
        exclude = [set(q.reference_ids) for q in data.queries]
        ranked_ids, _ = search.search(q_emb, k=50, exclude_ids=exclude)
        predictions = {q.query_id: r for q, r in zip(data.queries, ranked_ids)}
        pred_path = out_dir / "pp_qwen3_zs.json"
        save_pinpoint_json(pred_path, predictions)
        metrics = evaluate_predictions(predictions, data.queries, ks=(1, 5, 10, 25, 50))
        return {
            "model": f"Qwen/Qwen3-VL-Embedding-2B ({num_gpus}xGPU)",
            "parameters": num_params,
            "gallery_encode_seconds": total_secs,
            "gallery_images_per_sec": len(data.gallery) / max(1e-6, total_secs),
            "query_seconds_per_query": total_secs / max(1, len(data.queries)),
            "peak_vram_gb": peak_vram / (1024 ** 3),
            "metrics": metrics,
            "predictions_path": str(pred_path),
        }

    embedder = Qwen3VLEmbedder("Qwen/Qwen3-VL-Embedding-2B", device=device)
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_enc0 = time.perf_counter()
    ids, gallery_emb = embedder.encode_gallery(data.gallery, batch_size=batch_size)
    enc_secs = time.perf_counter() - t_enc0

    search = VectorSearch(ids, gallery_emb.to(device))
    t_q0 = time.perf_counter()
    q_emb = embedder.encode_queries(data.queries, data.gallery, batch_size=batch_size).to(device)
    exclude = [set(q.reference_ids) for q in data.queries]
    ranked_ids, _ = search.search(q_emb, k=50, exclude_ids=exclude)
    q_secs = (time.perf_counter() - t_q0) / max(1, len(data.queries))

    predictions = {q.query_id: r for q, r in zip(data.queries, ranked_ids)}
    pred_path = out_dir / "pp_qwen3_zs.json"
    save_pinpoint_json(pred_path, predictions)
    metrics = evaluate_predictions(predictions, data.queries, ks=(1, 5, 10, 25, 50))
    return {
        "model": "Qwen/Qwen3-VL-Embedding-2B",
        "parameters": embedder.num_parameters,
        "gallery_encode_seconds": enc_secs,
        "gallery_images_per_sec": len(data.gallery) / max(1e-6, enc_secs),
        "query_seconds_per_query": q_secs,
        "peak_vram_gb": (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if torch.device(device).type == "cuda" else 0.0,
        "metrics": metrics,
        "predictions_path": str(pred_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 1 PinPoint Stage 1 Zero-shot Benchmark")
    parser.add_argument("--parquet", default="pinpoint-dataset/pinpoint_licensed.parquet")
    parser.add_argument("--image-dir", default="data/pinpoint_images")
    parser.add_argument("--out-dir", default="checkpoints/phase1_benchmark")
    parser.add_argument("--max-queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--run-official-eval", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = prepare_pinpoint_subset(Path(args.parquet), Path(args.image_dir), max_queries=args.max_queries, seed=args.seed)
    (out_dir / "selected_query_ids.json").write_text(
        json.dumps([q.query_id for q in data.queries], indent=2), encoding="utf-8"
    )
    print(f"Prepared PinPoint subset: {len(data.queries)} valid queries, {len(data.gallery)} gallery images")

    reports = [eval_bge(data, args.device, out_dir)]
    if not args.skip_qwen:
        reports.append(eval_qwen3(data, args.device, out_dir))

    summary_path = out_dir / "phase1_summary.json"
    summary_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2))

    if args.run_official_eval:
        for rep in reports:
            stem = Path(rep["predictions_path"]).stem
            csv_out = out_dir / f"{stem}_official.csv"
            subprocess.run(
                [
                    sys.executable,
                    "pinpoint-dataset/evaluate.py",
                    "--results", rep["predictions_path"],
                    "--ground_truth", args.parquet,
                    "--output", str(csv_out),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()

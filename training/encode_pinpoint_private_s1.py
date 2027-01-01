"""Stream-download and encode PinPoint private gallery/queries with 2-GPU Qwen3VLRetriever."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request

import pandas as pd
from PIL import Image
import torch
import torch.multiprocessing as mp

from ml.config import Qwen3ModelConfig
from ml.retriever import Qwen3VLRetriever
from training.datasets import Query


def _download_one(args):
    img_id, url, out_path = args
    if out_path.is_file() and out_path.stat().st_size > 0:
        try:
            with Image.open(out_path) as im:
                im.verify()
            return img_id, True
        except Exception:
            out_path.unlink(missing_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw = resp.read()
            with Image.open(io.BytesIO(raw)) as im:
                im.convert("RGB").save(out_path, format="JPEG", quality=90)
            return img_id, True
        except Exception:
            time.sleep(0.2)
    out_path.unlink(missing_ok=True)
    return img_id, False


def download_batch(items: list[tuple[str, str]], cache_dir: Path, workers: int = 32):
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(img_id, url, cache_dir / f"{img_id.rsplit(':', 1)[-1]}.jpg") for img_id, url in items]
    failed = set()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for img_id, ok in ex.map(_download_one, jobs):
            if not ok:
                failed.add(img_id)
    return {img_id: p for img_id, _, p in jobs}, failed


def _worker(rank: int, world_size: int, model_name: str, lora_adapter: str | None,
            gallery_items: list[tuple[str, str]], queries: list[Query], ref_url_map: dict[str, str],
            batch_size: int, chunk_size: int, out_dir: str, encode_queries_flag: bool):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    qcfg = Qwen3ModelConfig(name=model_name)
    retriever = Qwen3VLRetriever.from_pretrained(
        qcfg.name, device=device, embed_dim=qcfg.embed_dim,
        query_instruction=qcfg.query_instruction, gallery_instruction=qcfg.gallery_instruction,
        use_system_prompt=qcfg.use_system_prompt, add_generation_prompt=qcfg.add_generation_prompt,
        lora_adapter=lora_adapter, label_multi_images=True,
    )

    out_p = Path(out_dir)
    tmp_root = Path(tempfile.gettempdir()) / f"pp_s1_rank_{rank}"
    tmp_root.mkdir(parents=True, exist_ok=True)

    q_indices, q_emb = [], torch.empty(0, dtype=torch.float16)
    if encode_queries_flag:
        sub_q = queries[rank::world_size]
        needed_refs = sorted({r for q in sub_q for r in q.reference_ids})
        ref_dir = tmp_root / "refs"
        ref_paths, ref_failed = download_batch([(r, ref_url_map[r]) for r in needed_refs], ref_dir)
        print(f"[rank {rank}] Downloaded {len(needed_refs)} refs (failed={len(ref_failed)}), encoding {len(sub_q)} queries...", flush=True)
        t0 = time.perf_counter()
        clean_q = [
            Query(
                query_id=q.query_id,
                reference_ids=tuple(r for r in q.reference_ids if r not in ref_failed and ref_paths[r].is_file()),
                instruction=q.instruction,
            )
            for q in sub_q
        ]
        q_emb = retriever.encode_queries(clean_q, ref_paths, batch_size=batch_size).to(torch.float16)
        q_indices = list(range(rank, len(queries), world_size))
        print(f"[rank {rank}] Encoded {len(sub_q)} queries in {time.perf_counter()-t0:.1f}s", flush=True)
        shutil.rmtree(ref_dir, ignore_errors=True)

    sub_g = gallery_items[rank::world_size]
    g_ids, g_chunks, failed_g = [], [], []
    t0 = time.perf_counter()
    for start in range(0, len(sub_g), chunk_size):
        chunk = sub_g[start:start + chunk_size]
        cdir = tmp_root / f"chunk_{start}"
        path_map, failed = download_batch(chunk, cdir)
        failed_g.extend(sorted(failed))
        c_ids = [img_id for img_id, _ in chunk]
        ok_pos = [idx for idx, img_id in enumerate(c_ids) if img_id not in failed and path_map[img_id].is_file()]
        c_emb = torch.zeros((len(c_ids), qcfg.embed_dim), dtype=torch.float16)
        if ok_pos:
            ok_emb = retriever.encode_gallery_paths(
                [path_map[c_ids[idx]] for idx in ok_pos], batch_size=batch_size
            ).to(torch.float16)
            c_emb[ok_pos] = ok_emb
        g_ids.extend(c_ids)
        g_chunks.append(c_emb)
        shutil.rmtree(cdir, ignore_errors=True)
        done = min(start + chunk_size, len(sub_g))
        print(f"[rank {rank}] Gallery {done}/{len(sub_g)} ({time.perf_counter()-t0:.1f}s, failed={len(failed_g)})", flush=True)

    g_emb = torch.cat(g_chunks, dim=0) if g_chunks else torch.empty(0, dtype=torch.float16)
    torch.save({
        "g_ids": g_ids, "g_emb": g_emb, "failed_g": failed_g,
        "q_indices": q_indices, "q_emb": q_emb,
    }, out_p / f"rank_{rank}.pt")
    shutil.rmtree(tmp_root, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model-name", default="Qwen/Qwen3-VL-Embedding-2B")
    ap.add_argument("--lora-adapter", default=None)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--encode-queries", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--chunk-size", type=int, default=2000)
    ap.add_argument("--out-file", required=True)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    q_df = pd.read_csv(data_dir / "queries.csv")
    i_df = pd.read_csv(data_dir / "images.csv")

    all_gallery = [(str(r["image_id"]), str(r["location"])) for r in i_df.to_dict("records")]
    ref_url_map = dict(all_gallery)

    n = len(all_gallery)
    s0 = (n * args.shard_idx) // args.num_shards
    s1 = (n * (args.shard_idx + 1)) // args.num_shards
    shard_gallery = all_gallery[s0:s1]

    queries = []
    for r in q_df.to_dict("records"):
        refs = [str(r["reference_image_id"])]
        r2 = r.get("reference_image_id_2")
        if r2 is not None and str(r2) not in {"", "nan", "None"}:
            refs.append(str(r2))
        queries.append(Query(query_id=str(r["input_id"]), reference_ids=tuple(refs), instruction=str(r["instruction"])))

    print(f"Shard {args.shard_idx}/{args.num_shards}: gallery[{s0}:{s1}]={len(shard_gallery)}, queries={len(queries) if args.encode_queries else 0}", flush=True)

    # Pre-download HF model in single process to avoid multi-GPU sigstore/HF race
    from transformers import AutoModel, AutoProcessor
    AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    AutoModel.from_pretrained(args.model_name, trust_remote_code=True)

    out_file = Path(args.out_file)
    tmp_out = out_file.parent / f"_tmp_shard_{args.shard_idx}"
    tmp_out.mkdir(parents=True, exist_ok=True)
    num_gpus = max(1, torch.cuda.device_count())

    if num_gpus > 1:
        mp.spawn(
            _worker,
            args=(num_gpus, args.model_name, args.lora_adapter, shard_gallery, queries, ref_url_map,
                  args.batch_size, args.chunk_size, str(tmp_out), args.encode_queries),
            nprocs=num_gpus, join=True,
        )
    else:
        _worker(0, 1, args.model_name, args.lora_adapter, shard_gallery, queries, ref_url_map,
                args.batch_size, args.chunk_size, str(tmp_out), args.encode_queries)

    g_ids, g_embs, failed_g, q_pairs = [], [], [], []
    for r in range(num_gpus):
        pl = torch.load(tmp_out / f"rank_{r}.pt", map_location="cpu", weights_only=True)
        g_ids.extend(pl["g_ids"])
        if len(pl["g_emb"]):
            g_embs.append(pl["g_emb"])
        failed_g.extend(pl["failed_g"])
        for idx, emb in zip(pl["q_indices"], pl["q_emb"]):
            q_pairs.append((idx, emb))

    g_emb = torch.cat(g_embs, dim=0) if g_embs else torch.empty(0, dtype=torch.float16)
    out = {"g_ids": g_ids, "g_emb": g_emb, "failed_g": failed_g, "shard_idx": args.shard_idx, "num_shards": args.num_shards}
    if args.encode_queries:
        q_pairs.sort(key=lambda x: x[0])
        out["q_ids"] = [q.query_id for q in queries]
        out["q_emb"] = torch.stack([e for _, e in q_pairs], dim=0)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_file)
    shutil.rmtree(tmp_out, ignore_errors=True)
    print(f"Saved {out_file}: g_emb={tuple(g_emb.shape)}, failed_g={len(failed_g)}, q_emb={tuple(out['q_emb'].shape) if 'q_emb' in out else None}", flush=True)


if __name__ == "__main__":
    main()

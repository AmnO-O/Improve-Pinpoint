"""Encode PinPoint Private multi-prompt queries (p1_edit + p3_concise) and Dual-Negation phrases.

Produces `pp_qwen3_multiprompt_q.pt` used by `training/rerank_pinpoint_private_s2.py --mp-cache`
to reproduce Codabench submission #1199155 (0.2470, 3.537B <= 4.0B, 100% CIRCO-validated).
"""
import argparse
from pathlib import Path
import re
import shutil
import time

import pandas as pd
import torch
import torch.multiprocessing as mp

from ml.config import Qwen3ModelConfig
from ml.retriever import Qwen3VLRetriever
from training.datasets import Query
from training.encode_pinpoint_private_s1 import download_batch

CIRCO_PROMPTS = [
    ("p1_edit", "Retrieve the image that modifies the reference image as follows: "),
    ("p3_concise", "Target image with this edit: "),
]

NEG_PAT = re.compile(
    r"\b(?:without|no|not|instead of|rather than|remove|removing|minus)\s+([^,.;!?]+)",
    re.IGNORECASE,
)


def extract_neg_phrase(text: str) -> str:
    """Extract negated attribute clauses for Dual-Negation subtraction."""
    matches = NEG_PAT.findall(text)
    if not matches:
        return ""
    return ", ".join(x.strip() for x in matches if x.strip())


def _worker(rank: int, world_size: int, model_name: str, lora_dir: str | None,
            queries: list[Query], url_map: dict[str, str], tmp_dir: str, batch_size: int):
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
    qcfg = Qwen3ModelConfig(name=model_name)
    ret = Qwen3VLRetriever.from_pretrained(
        model_name,
        device=device,
        embed_dim=qcfg.embed_dim,
        query_instruction=qcfg.query_instruction,
        gallery_instruction=qcfg.gallery_instruction,
        use_system_prompt=False,
        add_generation_prompt=False,
        lora_adapter=lora_dir,
        label_multi_images=True,
    )

    q_idx = list(range(rank, len(queries), world_size))
    sub_q = [queries[i] for i in q_idx]
    needed_refs = sorted({r for q in sub_q for r in q.reference_ids})
    ref_dir = Path(tmp_dir) / f"refs_r{rank}"
    ref_paths, ref_failed = download_batch([(r, url_map[r]) for r in needed_refs], ref_dir, workers=32)

    clean_q = [
        Query(
            query_id=q.query_id,
            reference_ids=tuple(r for r in q.reference_ids if r not in ref_failed and ref_paths[r].is_file()),
            instruction=q.instruction,
        )
        for q in sub_q
    ]

    q_embs = {}
    for pname, ptext in CIRCO_PROMPTS:
        ret.query_instruction = ptext
        ret.use_system_prompt = False
        q_embs[pname] = ret.encode_queries(clean_q, ref_paths, batch_size=batch_size).to(torch.float16)

    neg_indices, neg_phrases, neg_queries = [], [], []
    for qi in q_idx:
        np_txt = extract_neg_phrase(queries[qi].instruction)
        if np_txt:
            neg_indices.append(qi)
            neg_phrases.append(np_txt)
            neg_queries.append(Query(query_id=queries[qi].query_id, reference_ids=(), instruction=np_txt))

    neg_emb = torch.empty((0, qcfg.embed_dim), dtype=torch.float16)
    if neg_queries:
        ret.query_instruction = "Represent this visual concept for image retrieval: "
        ret.use_system_prompt = False
        neg_emb = ret.encode_queries(neg_queries, ref_paths, batch_size=batch_size * 2, mode="text").to(torch.float16)

    torch.save({
        "q_idx": q_idx,
        "q_embs": q_embs,
        "neg_idx": neg_indices,
        "neg_phrases": neg_phrases,
        "neg_emb": neg_emb,
        "ref_failed": sorted(ref_failed),
    }, Path(tmp_dir) / f"mp_r{rank}.pt")
    shutil.rmtree(ref_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Encode CIRCO-validated multi-prompt & Dual-Negation queries for PinPoint")
    ap.add_argument("--data-dir", required=True, help="Directory containing queries.csv and images.csv")
    ap.add_argument("--model", "--model-name", dest="model", default="Qwen/Qwen3-VL-Embedding-2B")
    ap.add_argument("--lora-adapter", default=None, help="Path to CIRR-trained Stage 1 LoRA adapter directory")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out-file", required=True, help="Output .pt cache path (e.g. pp_qwen3_multiprompt_q.pt)")
    args = ap.parse_args()

    t0 = time.perf_counter()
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

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_file.parent / "_tmp_mp_parts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ngpu = max(1, torch.cuda.device_count())

    if ngpu > 1:
        mp.spawn(
            _worker,
            args=(ngpu, args.model, args.lora_adapter, queries, url_map, str(tmp_dir), args.batch_size),
            nprocs=ngpu,
            join=True,
        )
    else:
        _worker(0, 1, args.model, args.lora_adapter, queries, url_map, str(tmp_dir), args.batch_size)

    q_pairs = {p[0]: [] for p in CIRCO_PROMPTS}
    neg_map, neg_phrases, all_failed = {}, {}, set()
    for r in range(ngpu):
        part = torch.load(tmp_dir / f"mp_r{r}.pt", map_location="cpu", weights_only=False)
        all_failed.update(part["ref_failed"])
        for pname in q_pairs:
            for qi, emb in zip(part["q_idx"], part["q_embs"][pname]):
                q_pairs[pname].append((qi, emb))
        for qi, txt, emb in zip(part["neg_idx"], part["neg_phrases"], part["neg_emb"]):
            neg_map[qi] = emb
            neg_phrases[qi] = txt

    q_out = {}
    for pname, pairs in q_pairs.items():
        pairs.sort(key=lambda x: x[0])
        assert len(pairs) == len(queries), f"Mismatch {pname}: {len(pairs)} vs {len(queries)}"
        q_out[pname] = torch.stack([e for _, e in pairs], dim=0)

    torch.save({
        "q_ids": [q.query_id for q in queries],
        "q_p1": q_out["p1_edit"],
        "q_p3": q_out["p3_concise"],
        "neg_map": neg_map,
        "neg_phrases": neg_phrases,
        "ref_failed": sorted(all_failed),
        "prompts": CIRCO_PROMPTS,
    }, out_file)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Saved {out_file} ({len(queries)} queries, {len(neg_map)} negations) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

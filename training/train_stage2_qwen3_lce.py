"""Stage 2 PEFT LoRA LCE + GradCache trainer for Qwen3-VL-Reranker-2B with Stage-1-mined hard negatives."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import os
import random
from pathlib import Path
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_

from ml.config import Qwen3ModelConfig, RerankerConfig
from ml.reranker import DEFAULT_INSTRUCT, DEFAULT_SYSTEM_PROMPT, Qwen3VLReranker
from ml.retriever import Qwen3VLRetriever, VectorSearch
from training.datasets.cirr import load_cirr, split_cirr_train_dev
from training.evaluate import evaluate_predictions
from training.predict_cirr_public import _stage1_worker
from training.train_stage1 import make_warmup_cosine_scheduler, seed_everything
from training.train_stage2_lighton import apply_causal_lora


OFFICIAL_QWEN3_LORA_TARGETS = ["q_proj", "v_proj", "k_proj", "up_proj", "down_proj", "gate_proj"]


def lce_loss(scores: torch.Tensor) -> torch.Tensor:
    """Localized Contrastive Estimation (softmax over [pos, neg_1, ..., neg_n]) in fp32."""
    if scores.ndim == 1:
        scores = scores.unsqueeze(0)
    return -F.log_softmax(scores.float(), dim=-1)[:, 0].mean()


def pointwise_bce_loss(scores: torch.Tensor) -> torch.Tensor:
    """Balanced Pointwise Binary Cross-Entropy on [pos, neg_1, ..., neg_n] yes-no logits in fp32."""
    if scores.ndim == 1:
        scores = scores.unsqueeze(0)
    targets = torch.zeros_like(scores, dtype=torch.float32)
    targets[:, 0] = 1.0
    pos_weight = torch.tensor(max(1.0, float(scores.shape[-1] - 1)), device=scores.device, dtype=torch.float32)
    return F.binary_cross_entropy_with_logits(scores.float(), targets, pos_weight=pos_weight)


def distill_loss(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    temp: float = 2.0,
    mse_weight: float = 0.1,
) -> torch.Tensor:
    """KL listwise soft-distribution distillation + centered MarginMSE in fp32."""
    s = student_scores.float().view(1, -1)
    t = teacher_scores.float().view(1, -1)
    kl = F.kl_div(F.log_softmax(s / temp, dim=-1), F.softmax(t / temp, dim=-1), reduction="batchmean") * (temp * temp)
    mse = F.mse_loss(s - s.mean(), t - t.mean())
    return kl + mse_weight * mse


def rerank_combo_loss(
    s: torch.Tensor,
    s0: torch.Tensor,
    pos_weight: float = 3.0,
    tau: float = 2.0,
    delta: float = 1.0,
    lam_kl: float = 0.5,
    lam_pair: float = 0.5,
) -> torch.Tensor:
    """Three-term loss: weighted BCE + gated KL anchor to base s0 (only when s0 top-1 is pos) + top-2 hard-neg hinge."""
    s = s.float().view(-1)
    s0 = s0.float().view(-1).to(s.device)
    y = torch.zeros_like(s)
    y[0] = 1.0
    w = torch.ones_like(s)
    w[0] = pos_weight
    l_bce = (F.binary_cross_entropy_with_logits(s, y, reduction="none") * w).sum() / w.sum()
    base_ok = (s0.argmax() == 0).float()
    l_kl = base_ok * (tau ** 2) * F.kl_div(
        F.log_softmax(s / tau, dim=-1), F.softmax(s0 / tau, dim=-1), reduction="sum"
    )
    negs = s[1:]
    hard = negs.topk(min(2, negs.numel())).values.mean()
    l_pair = F.relu(delta - (s[0] - hard))
    return l_bce + lam_kl * l_kl + lam_pair * l_pair


def sample_clean_cirr_group(
    query,
    mined_cands: list[str],
    all_gallery_ids: list[str],
    num_negatives: int = 5,
    rng=None,
    skip_top_k: int = 10,
):
    """Build [pos, up to 3 CIRR img_set negatives, reference_image, 1 Stage-1 hard[skip_top_k:] or random]."""
    rng = rng or random
    pos_id = query.positive_ids[0]
    ref_ids = [r for r in query.reference_ids if r != pos_id]
    ref_set = set(ref_ids)

    subset_negs = [c for c in query.subset_ids if c != pos_id and c not in ref_set]
    rng.shuffle(subset_negs)
    negs = subset_negs[:min(3, num_negatives)]
    if ref_ids and len(negs) < num_negatives:
        negs.append(ref_ids[0])

    mined_negs = [c for c in mined_cands[skip_top_k:] if c != pos_id and c not in ref_set and c not in negs]
    rng.shuffle(mined_negs)
    for c in mined_negs:
        if len(negs) >= num_negatives:
            break
        negs.append(c)

    if len(negs) < num_negatives:
        avail = [c for c in all_gallery_ids if c != pos_id and c not in ref_set and c not in negs]
        need = min(num_negatives - len(negs), len(avail))
        if need > 0:
            negs.extend(rng.sample(avail, need))
    return [pos_id] + negs[:num_negatives]


def sample_lce_group(
    query,
    mined_cands: list[str],
    all_gallery_ids: list[str],
    num_negatives: int = 7,
    rng=None,
    skip_top_k: int = 0,
    num_random: int = 0,
):
    """Build [pos, neg_1, ..., neg_n] mixing Stage-1 top-C hard negatives, CIRR subset_ids, and random gallery IDs."""
    rng = rng or random
    pos_id = query.positive_ids[0]
    ref_set = set(query.reference_ids)

    mined_negs = [c for c in mined_cands[skip_top_k:] if c != pos_id and c not in ref_set]
    subset_negs = [c for c in query.subset_ids if c != pos_id and c not in ref_set and c not in mined_negs]
    rng.shuffle(mined_negs)
    rng.shuffle(subset_negs)

    hard_cap = max(0, num_negatives - num_random) if num_random > 0 else max(1, num_negatives - 1)
    subset_cap = hard_cap if num_random > 0 else num_negatives
    negs = mined_negs[:hard_cap]
    for c in subset_negs:
        if len(negs) >= subset_cap:
            break
        negs.append(c)
    avail = [c for c in all_gallery_ids if c != pos_id and c not in ref_set and c not in negs]
    need = min(num_negatives - len(negs), len(avail))
    if need > 0:
        negs.extend(rng.sample(avail, need))
    return [pos_id] + negs[:num_negatives]


def grad_cache_lce_step(
    score_chunk_fn,
    cand_items: list,
    micro_batch: int = 2,
    grad_scale: float = 1.0,
    no_sync_ctx_fn=None,
    loss_type: str = "lce",
    teacher_scores: torch.Tensor | None = None,
    distill_temp: float = 2.0,
    distill_mse_weight: float = 0.1,
    grad_scaler=None,
    base_scores: torch.Tensor | None = None,
) -> float:
    """Two-pass GradCache for LCE, Pointwise BCE, Combo, or Teacher Distillation at micro_batch VRAM."""
    chunks = [cand_items[i:i + micro_batch] for i in range(0, len(cand_items), micro_batch)]
    rng_states = []
    with torch.no_grad():
        s_chunks = []
        for chunk in chunks:
            cpu_st = torch.get_rng_state()
            cuda_st = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
            rng_states.append((cpu_st, cuda_st))
            s_chunks.append(score_chunk_fn(chunk).detach().float())
    s_all = torch.cat(s_chunks, dim=0).requires_grad_(True)
    if teacher_scores is not None:
        loss = distill_loss(s_all, teacher_scores.to(s_all.device), temp=distill_temp, mse_weight=distill_mse_weight)
    elif loss_type == "combo":
        assert base_scores is not None, "base_scores (s0) required for loss_type='combo'"
        loss = rerank_combo_loss(s_all, base_scores)
    else:
        loss = pointwise_bce_loss(s_all) if loss_type == "pointwise_bce" else lce_loss(s_all)
    if not torch.isfinite(loss):
        return float("nan")
    loss.backward()
    s_grads = s_all.grad.detach() * grad_scale
    if grad_scaler is not None:
        s_grads = grad_scaler.scale(s_grads)

    offset = 0
    for idx, chunk in enumerate(chunks):
        cpu_st, cuda_st = rng_states[idx]
        ctx = no_sync_ctx_fn(idx == len(chunks) - 1) if no_sync_ctx_fn else nullcontext()
        devs = [torch.cuda.current_device()] if cuda_st is not None else []
        with ctx, torch.random.fork_rng(devices=devs):
            torch.set_rng_state(cpu_st)
            if cuda_st is not None:
                torch.cuda.set_rng_state(cuda_st)
            s_mb = score_chunk_fn(chunk).float()
            s_mb.backward(s_grads[offset:offset + len(s_mb)])
        offset += len(chunk)
    return float(loss.detach())


def _score_pair_chunk(model, processor, yes_id: int, no_id: int, prompt_text: str, ref_imgs: list, cand_paths: list, device):
    texts = [prompt_text] * len(cand_paths)
    flat_images = []
    for cand_path in cand_paths:
        flat_images.extend(ref_imgs)
        with Image.open(cand_path) as im:
            flat_images.append(im.convert("RGB"))
    raw = processor(text=texts, images=flat_images, padding=True, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in raw.items()}
    try:
        out = model(**inputs, logits_to_keep=1, return_dict=True)
    except TypeError:
        out = model(**inputs, return_dict=True)
    last_logits = out.logits[:, -1, :].float()
    return last_logits[:, yes_id] - last_logits[:, no_id]


def mine_stage1_candidates(queries: list, gallery: dict, lora_adapter: str | None, top_c: int, device: str, tmp_dir: Path | None = None) -> dict[str, list[str]]:
    """Run Stage 1 Qwen3-VL-Embedding-2B (using all GPUs via mp.spawn) to mine Top-C hard negatives."""
    qcfg = Qwen3ModelConfig()
    num_gpus = torch.cuda.device_count() if torch.device(device).type == "cuda" else 0
    if num_gpus > 1:
        import torch.multiprocessing as mp
        work_dir = tmp_dir or Path("checkpoints/qwen3_lce")
        work_dir.mkdir(parents=True, exist_ok=True)
        gallery_items = sorted(gallery.items())
        mp.spawn(
            _stage1_worker,
            args=(num_gpus, qcfg, gallery_items, queries, gallery, 16, str(work_dir), lora_adapter),
            nprocs=num_gpus, join=True,
        )
        g_ids, g_embs, q_pairs = [], [], []
        for r in range(num_gpus):
            p = torch.load(work_dir / f"s1_rank_{r}.pt", map_location="cpu", weights_only=True)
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
            qcfg.name, device=device, embed_dim=qcfg.embed_dim,
            query_instruction=qcfg.query_instruction, gallery_instruction=qcfg.gallery_instruction,
            use_system_prompt=qcfg.use_system_prompt, add_generation_prompt=qcfg.add_generation_prompt,
            lora_adapter=lora_adapter,
        )
        g_ids = sorted(gallery.keys())
        g_emb = s1.encode_gallery_paths([gallery[i] for i in g_ids], batch_size=16)
        q_emb = s1.encode_queries(queries, gallery, batch_size=16)
        del s1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    search = VectorSearch(g_ids, g_emb.to(device))
    ranked_ids, _ = search.search(q_emb.to(device), k=top_c, exclude_ids=[set(q.reference_ids) for q in queries])
    return {q.query_id: r for q, r in zip(queries, ranked_ids)}


@torch.inference_mode()
def evaluate_cirr_dev(model, processor, yes_id: int, no_id: int, dev_queries: list, gallery: dict, mined_map: dict, top_c: int = 20, batch_size: int = 2):
    """Evaluate pointwise reranker on CIRR-dev queries (strictly disjoint from CIRR val & PinPoint)."""
    model.eval()
    reranker = Qwen3VLReranker(model, processor, yes_id, no_id)
    preds = {}
    for q in dev_queries:
        cids = mined_map[q.query_id][:top_c]
        probs = reranker.score_candidates(
            [gallery[r] for r in q.reference_ids], q.instruction, [gallery[c] for c in cids], batch_size=batch_size
        )
        preds[q.query_id] = [cid for _, cid in sorted(zip(probs, cids), key=lambda x: (-x[0], x[1]))]
    model.train()
    return evaluate_predictions(preds, dev_queries, ks=(1, 5, 10))


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-VL-Reranker-2B with LCE + GradCache on CIRR")
    parser.add_argument("--cirr-root", required=True)
    parser.add_argument("--stage1-lora", default=None)
    parser.add_argument("--mined-cache", default="checkpoints/qwen3_lce/cirr_stage1_mined.pt")
    parser.add_argument("--model-name", default=RerankerConfig().name)
    parser.add_argument("--out-dir", default="checkpoints/qwen3_lce")
    parser.add_argument("--dev-size", type=int, default=500)
    parser.add_argument("--mine-max-queries", type=int, default=4000, help="Max CIRR train queries to mine (0 = all)")
    parser.add_argument("--top-c", type=int, default=20)
    parser.add_argument("--num-negatives", type=int, default=7)
    parser.add_argument("--num-random", type=int, default=0, help="Reserve N negatives as random gallery samples")
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=None, help="Defaults to 2*lora_r unless specified (official: 32)")
    parser.add_argument("--official-targets", action="store_true", help="Use official Qwen3-VL-Reranker LoRA targets without o_proj")
    parser.add_argument("--loss-type", choices=["lce", "pointwise_bce", "combo"], default="lce")
    parser.add_argument("--clean-cirr-group", action="store_true", help="Sample [pos, 3 img_set, ref_img, 1 hard/random] across all CIRR train queries")
    parser.add_argument("--skip-top-k", type=int, default=0, help="Skip top-k Stage-1 candidates when mining negatives to avoid CIRR false negatives")
    parser.add_argument("--teacher-scores", default=None, help="Optional cirr_teacher8b_scores.pt for soft KL+MarginMSE distillation")
    parser.add_argument("--distill-top-k", type=int, default=8, help="Max candidates per query during distillation (0 = all)")
    parser.add_argument("--distill-temp", type=float, default=2.0)
    parser.add_argument("--distill-mse-weight", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=0, help="Optional checkpoint interval (steps) independent of eval")
    parser.add_argument("--resume-from", default=None, help="Optional adapter dir with training_state.pt to resume training")
    parser.add_argument("--balance-classes", action="store_true", help="Balance training queries across intent/class buckets (negation, color/attr, count/spatial, swap/style, other)")
    parser.add_argument("--eval-queries", type=int, default=200)
    parser.add_argument("--max-pixels", type=int, default=448 * 448)
    parser.add_argument("--mine-only", action="store_true", help="Only mine Stage 1 hard negatives using all GPUs and exit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device)

    seed_everything(args.seed + rank)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    full_train = load_cirr(args.cirr_root, split="train")
    train_sub, dev_sub = split_cirr_train_dev(full_train, dev_size=args.dev_size, seed=args.seed)
    train_queries = train_sub.queries[:args.mine_max_queries] if args.mine_max_queries > 0 else train_sub.queries
    dev_queries = dev_sub.queries[:args.eval_queries]
    all_gallery_ids = sorted(full_train.gallery.keys())

    # Mine or load Stage 1 Top-C hard negatives on rank 0, then broadcast via file.
    mined_path = Path(args.mined_cache)
    if rank == 0 and not mined_path.is_file():
        print(f"Mining Stage 1 Top-{args.top_c} hard negatives for {len(train_queries)} train + {len(dev_queries)} dev queries...")
        mined_map = mine_stage1_candidates(train_queries + dev_queries, full_train.gallery, args.stage1_lora, args.top_c, str(device), tmp_dir=out_dir)
        mined_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(mined_map, mined_path)
        print(f"Saved mined hard negatives to {mined_path}")
    if args.mine_only:
        return
    if world_size > 1:
        dist.barrier()
    mined_map = torch.load(mined_path, map_location="cpu", weights_only=True)
    teacher_logits, teacher_cands = None, None
    if args.teacher_scores:
        t_payload = torch.load(args.teacher_scores, map_location="cpu", weights_only=True)
        teacher_logits, teacher_cands = t_payload["logits"], t_payload["cands"]
        train_queries = [q for q in train_queries if q.query_id in teacher_logits]
        if not train_queries:
            raise ValueError(f"No overlapping train queries found in {args.teacher_scores}")
        if rank == 0:
            print(f"Distillation enabled from {args.teacher_scores}: {len(train_queries)} train queries")

    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    try:
        processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True, max_pixels=args.max_pixels)
    except TypeError:
        processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.padding_side = "left"
    yes_id = tokenizer.encode("yes", add_special_tokens=False)[-1]
    no_id = tokenizer.encode("no", add_special_tokens=False)[-1]

    if world_size > 1 and rank != 0:
        dist.barrier()
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, torch_dtype=dtype, trust_remote_code=True
    ).to(device)
    if world_size > 1 and rank == 0:
        dist.barrier()
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else args.lora_r * 2
    targets = OFFICIAL_QWEN3_LORA_TARGETS if args.official_targets else None
    if args.resume_from:
        from peft import PeftModel
        raw_model = PeftModel.from_pretrained(base_model, args.resume_from, is_trainable=True)
    else:
        raw_model = apply_causal_lora(base_model, r=args.lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, target_modules=targets)
    raw_model.train()
    model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else raw_model

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = make_warmup_cosine_scheduler(optimizer, args.steps, warmup_ratio=0.10)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    start_step = 0
    if args.resume_from:
        st_path = Path(args.resume_from) / "training_state.pt"
        if st_path.is_file():
            st = torch.load(st_path, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            scaler.load_state_dict(st["scaler"])
            start_step = int(st.get("step", 0))
            if rank == 0:
                print(f"Resumed optimizer/scheduler/scaler from {st_path} at step={start_step}")

    prompt_helper = Qwen3VLReranker(raw_model, processor, yes_id, no_id, DEFAULT_SYSTEM_PROMPT, DEFAULT_INSTRUCT)
    zs_metrics, best_hit1, history = {}, 0.0, []
    if rank == 0 and args.eval_every <= args.steps:
        zs_metrics = evaluate_cirr_dev(raw_model, processor, yes_id, no_id, dev_queries, full_train.gallery, mined_map, top_c=args.top_c)
        best_hit1 = zs_metrics["Hit@1"]
        history.append({"step": 0, **zs_metrics})
        print(f"[step=0] CIRR-dev Hit@1={best_hit1:.4f} mAP@10={zs_metrics['mAP@10']:.4f} (world_size={world_size})")
        raw_model.save_pretrained(out_dir / "best_adapter")
        processor.save_pretrained(out_dir / "best_adapter")
    if world_size > 1:
        dist.barrier()

    query_buckets = None
    if args.balance_classes:
        import re
        bucket_pats = [
            ("negation", re.compile(r"\b(without|no|not|instead|remove|removed|removing|missing|less|fewer|don't|doesn't|neither|none|except)\b", re.I)),
            ("count_spatial", re.compile(r"\b(one|two|three|four|five|more|fewer|pair|group|only|left|right|background|foreground|front|behind|next to|center)\b", re.I)),
            ("color_attr", re.compile(r"\b(red|blue|green|black|white|pink|yellow|purple|brown|gray|orange|gold|silver|dark|light|bright|striped|floral|wooden|metal)\b", re.I)),
            ("swap_style", re.compile(r"\b(change|replace|swap|different|similar|same|style|wearing|holding|standing|sitting|looking)\b", re.I)),
        ]
        buckets = {name: [] for name, _ in bucket_pats}
        buckets["other"] = []
        for q_item in train_queries:
            matched = False
            for bname, pat in bucket_pats:
                if pat.search(q_item.instruction):
                    buckets[bname].append(q_item)
                    matched = True
                    break
            if not matched:
                buckets["other"].append(q_item)
        query_buckets = [v for v in buckets.values() if v]
        if rank == 0:
            print("Balanced query buckets:", {k: len(v) for k, v in buckets.items()})

    rng = random.Random(args.seed + rank)
    local_accum = max(1, args.grad_accum // world_size)
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    for step in range(start_step + 1, args.steps + 1):
        step_loss = 0.0
        for accum_idx in range(local_accum):
            q = rng.choice(rng.choice(query_buckets)) if query_buckets else rng.choice(train_queries)
            if teacher_logits is not None:
                cand_ids = teacher_cands[q.query_id]
                raw_t = teacher_logits[q.query_id]
                if not cand_ids or len(cand_ids) != len(raw_t):
                    raise ValueError(f"Invalid teacher scores for query {q.query_id}: {len(cand_ids)} cands vs {len(raw_t)} scores")
                if args.distill_top_k > 0 and len(cand_ids) > args.distill_top_k:
                    order = sorted(range(len(raw_t)), key=lambda i: -raw_t[i])[:args.distill_top_k]
                    cand_ids = [cand_ids[i] for i in order]
                    raw_t = [raw_t[i] for i in order]
                t_scores = torch.tensor(raw_t, dtype=torch.float32)
            elif args.clean_cirr_group:
                cand_ids = sample_clean_cirr_group(
                    q, mined_map.get(q.query_id, []), all_gallery_ids,
                    num_negatives=args.num_negatives, rng=rng, skip_top_k=args.skip_top_k,
                )
                t_scores = None
            else:
                cand_ids = sample_lce_group(
                    q, mined_map[q.query_id], all_gallery_ids,
                    num_negatives=args.num_negatives, rng=rng, skip_top_k=args.skip_top_k,
                    num_random=args.num_random,
                )
                t_scores = None
            ref_imgs = []
            for r in q.reference_ids:
                with Image.open(full_train.gallery[r]) as im:
                    ref_imgs.append(im.convert("RGB"))
            conv = prompt_helper.build_pair_conversation(q.instruction, len(ref_imgs))
            prompt_text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            cand_paths = [full_train.gallery[c] for c in cand_ids]

            s0_scores = None
            if args.loss_type == "combo":
                with torch.no_grad(), raw_model.disable_adapter():
                    s0_chunks = [
                        _score_pair_chunk(raw_model, processor, yes_id, no_id, prompt_text, ref_imgs, cand_paths[i:i + args.micro_batch], device).detach().float()
                        for i in range(0, len(cand_paths), args.micro_batch)
                    ]
                s0_scores = torch.cat(s0_chunks, dim=0)

            is_last_accum = accum_idx == local_accum - 1
            sync_fn = (lambda is_last_chunk: nullcontext() if (world_size == 1 or (is_last_accum and is_last_chunk)) else model.no_sync())
            loss_val = grad_cache_lce_step(
                lambda chunk: _score_pair_chunk(model, processor, yes_id, no_id, prompt_text, ref_imgs, chunk, device),
                cand_paths,
                micro_batch=args.micro_batch,
                grad_scale=1.0 / local_accum,
                no_sync_ctx_fn=sync_fn,
                loss_type=args.loss_type,
                teacher_scores=t_scores,
                distill_temp=args.distill_temp,
                distill_mse_weight=args.distill_mse_weight,
                grad_scaler=scaler,
                base_scores=s0_scores,
            )
            step_loss += loss_val / local_accum

        scaler.unscale_(optimizer)
        clip_grad_norm_(trainable, 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        running_loss += step_loss

        if rank == 0 and step % 10 == 0:
            print(f"step={step}/{args.steps} {args.loss_type}_loss={running_loss / 10:.4f} lr={scheduler.get_last_lr()[0]:.2e}")
            running_loss = 0.0

        if args.save_every > 0 and step % args.save_every == 0:
            if rank == 0:
                ckpt_dir = out_dir / f"step_{step}_adapter"
                raw_model.save_pretrained(ckpt_dir)
                processor.save_pretrained(ckpt_dir)
                torch.save({"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()}, ckpt_dir / "training_state.pt")
            if world_size > 1:
                dist.barrier()

        if args.eval_every <= args.steps and (step % args.eval_every == 0 or step == args.steps):
            if rank == 0:
                metrics = evaluate_cirr_dev(raw_model, processor, yes_id, no_id, dev_queries, full_train.gallery, mined_map, top_c=args.top_c)
                history.append({"step": step, **metrics})
                print(f"[eval step={step}] CIRR-dev Hit@1={metrics['Hit@1']:.4f} mAP@10={metrics['mAP@10']:.4f} (best={best_hit1:.4f})")
                if metrics["Hit@1"] >= best_hit1:
                    best_hit1 = metrics["Hit@1"]
                    raw_model.save_pretrained(out_dir / "best_adapter")
                    processor.save_pretrained(out_dir / "best_adapter")
            if world_size > 1:
                dist.barrier()

    if rank == 0:
        last_dir = out_dir / "last_adapter"
        raw_model.save_pretrained(last_dir)
        processor.save_pretrained(last_dir)
        torch.save({"step": args.steps, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()}, last_dir / "training_state.pt")
        (out_dir / "train_summary.json").write_text(
            json.dumps({"zero_shot_dev": zs_metrics, "best_dev_hit1": best_hit1, "history": history}, indent=2),
            encoding="utf-8",
        )
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

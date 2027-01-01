"""Stage 1 PEFT LoRA trainer for Qwen3-VL-Embedding-2B on CIRR with fp32 InfoNCE & PinPoint dev checkpointing."""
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

from ml.config import Qwen3ModelConfig
from ml.retriever import VectorSearch, last_token_pool
from training.datasets.cirr import load_cirr, split_cirr_train_dev
from training.evaluate import evaluate_predictions
from training.train_stage1 import (
    contrastive_loss,
    make_warmup_cosine_scheduler,
    sample_batch_targets,
    seed_everything,
)


LLM_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
OFFICIAL_QWEN3_LORA_TARGETS = ["q_proj", "v_proj", "k_proj", "up_proj", "down_proj", "gate_proj"]


def apply_qwen3_lora(model, r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05, target_modules=None):
    """Freeze vision tower and attach PEFT LoRA adapters only to LLM projection/MLP layers."""
    from ml.pipeline import guard_peft_torchao
    from peft import LoraConfig, TaskType, get_peft_model

    guard_peft_torchao()
    for name, param in model.named_parameters():
        param.requires_grad_(False)

    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(target_modules) if target_modules is not None else LLM_LORA_TARGETS,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_cfg)
    # Double-check vision tower stays completely frozen even if module names overlap.
    for name, param in peft_model.named_parameters():
        if any(tok in name.lower() for tok in ("visual", "vision_tower", "vision_model", "patch_embed")):
            param.requires_grad_(False)

    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    if hasattr(peft_model, "gradient_checkpointing_enable"):
        peft_model.gradient_checkpointing_enable()
    return peft_model


def fp32_infonce_loss(query_emb: torch.Tensor, target_emb: torch.Tensor, positive_mask: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Cast embeddings to fp32 before L2 norm and InfoNCE to prevent fp16 exp() NaN overflow on T4."""
    q32 = F.normalize(query_emb.float(), dim=-1)
    t32 = F.normalize(target_emb.float(), dim=-1)
    return contrastive_loss(q32, t32, positive_mask, temperature=temperature)


def all_gather_with_grad(tensor: torch.Tensor) -> torch.Tensor:
    """Gather embeddings across DDP ranks (supporting variable dim-0 lengths) while preserving local gradient."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return tensor
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    local_n = torch.tensor([tensor.shape[0]], device=tensor.device, dtype=torch.long)
    all_n = [torch.zeros_like(local_n) for _ in range(world_size)]
    dist.all_gather(all_n, local_n)
    sizes = [int(x.item()) for x in all_n]
    max_n = max(sizes)
    if tensor.shape[0] < max_n:
        pad = torch.zeros((max_n - tensor.shape[0],) + tensor.shape[1:], dtype=tensor.dtype, device=tensor.device)
        padded = torch.cat([tensor, pad], dim=0)
    else:
        padded = tensor
    gathered = [torch.zeros_like(padded) for _ in range(world_size)]
    dist.all_gather(gathered, padded.contiguous())
    chunks = [g[:sz] for g, sz in zip(gathered, sizes)]
    chunks[rank] = tensor
    return torch.cat(chunks, dim=0)


def _prepare_qwen3_inputs(processor, conversations, pil_images, device, add_generation_prompt=False):
    texts = [processor.apply_chat_template(c, tokenize=False, add_generation_prompt=add_generation_prompt) for c in conversations]
    flat_images = [img for imgs in pil_images for img in imgs]
    raw = processor(text=texts, images=flat_images if flat_images else None, padding=True, return_tensors="pt")
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in raw.items()}


def _forward_qwen3_emb(model, inputs, embed_dim: int = 2048):
    out = model(**inputs, return_dict=True)
    hidden = getattr(out, "last_hidden_state", None)
    if hidden is None:
        hidden = out.hidden_states[-1]
    emb = last_token_pool(hidden, inputs["attention_mask"]).float()
    if embed_dim and embed_dim < emb.shape[-1]:
        emb = emb[:, :embed_dim]
    return F.normalize(emb, dim=-1)


def grad_cache_step(
    encode_q_fn,
    encode_t_fn,
    query_items,
    target_items,
    positive_mask: torch.Tensor,
    temperature: float = 0.07,
    micro_batch: int = 2,
    grad_scaler=None,
    no_sync_ctx_fn=None,
    query_pos_ids: list[set[str]] | None = None,
    target_ids_list: list[str] | None = None,
) -> float:
    """Two-pass GradCache contrastive step with RNG replay, GradScaler, and DDP global negatives."""
    q_slices = [query_items[i:i + micro_batch] for i in range(0, len(query_items), micro_batch)]
    t_slices = [target_items[i:i + micro_batch] for i in range(0, len(target_items), micro_batch)]

    has_cuda = torch.cuda.is_available()
    q_rng_states, t_rng_states = [], []
    q_chunks, t_chunks = [], []
    with torch.no_grad():
        for chunk in q_slices:
            cpu_st = torch.get_rng_state()
            cuda_st = torch.cuda.get_rng_state() if has_cuda else None
            q_rng_states.append((cpu_st, cuda_st))
            q_chunks.append(encode_q_fn(chunk).detach())
        for chunk in t_slices:
            cpu_st = torch.get_rng_state()
            cuda_st = torch.cuda.get_rng_state() if has_cuda else None
            t_rng_states.append((cpu_st, cuda_st))
            t_chunks.append(encode_t_fn(chunk).detach())

    q_all = torch.cat(q_chunks, dim=0).float().requires_grad_(True)
    t_all = torch.cat(t_chunks, dim=0).float().requires_grad_(True)

    is_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if is_ddp:
        world_size = dist.get_world_size()
        q_global = all_gather_with_grad(q_all)
        t_global = all_gather_with_grad(t_all)
        if query_pos_ids is not None and target_ids_list is not None:
            gathered_qpos = [None] * world_size
            gathered_tids = [None] * world_size
            dist.all_gather_object(gathered_qpos, [list(p) for p in query_pos_ids])
            dist.all_gather_object(gathered_tids, list(target_ids_list))
            all_qpos = [set(p) for sub in gathered_qpos for p in sub]
            all_tids = [tid for sub in gathered_tids for tid in sub]
            global_pos_mask = torch.tensor(
                [[tid in pos_set for tid in all_tids] for pos_set in all_qpos],
                dtype=torch.bool,
                device=q_global.device,
            )
        else:
            gathered_masks = [None] * world_size
            dist.all_gather_object(gathered_masks, positive_mask.cpu().tolist())
            total_q = sum(len(m) for m in gathered_masks)
            total_t = sum(len(m[0]) if m else 0 for m in gathered_masks)
            global_pos_mask = torch.zeros((total_q, total_t), dtype=torch.bool, device=q_global.device)
            r_off, c_off = 0, 0
            for m in gathered_masks:
                nr = len(m)
                nc = len(m[0]) if nr else 0
                if nr and nc:
                    global_pos_mask[r_off:r_off + nr, c_off:c_off + nc] = torch.tensor(m, dtype=torch.bool, device=q_global.device)
                r_off += nr
                c_off += nc
        loss = fp32_infonce_loss(q_global, t_global, global_pos_mask, temperature=temperature)
        if not torch.isfinite(loss):
            return float("nan")
        # Multiply by world_size so DDP gradient averaging recovers exact full-batch gradient.
        (loss * world_size).backward()
    else:
        loss = fp32_infonce_loss(q_all, t_all, positive_mask.to(q_all.device), temperature=temperature)
        if not torch.isfinite(loss):
            return float("nan")
        loss.backward()

    q_grads = q_all.grad.detach()
    t_grads = t_all.grad.detach()
    if grad_scaler is not None:
        q_grads = grad_scaler.scale(q_grads)
        t_grads = grad_scaler.scale(t_grads)

    devs = [q_all.device.index if q_all.device.index is not None else torch.cuda.current_device()] if q_all.device.type == "cuda" else []
    total_chunks = len(q_slices) + len(t_slices)
    chunk_idx = 0

    offset = 0
    for chunk, (cpu_st, cuda_st) in zip(q_slices, q_rng_states):
        is_last = (chunk_idx == total_chunks - 1)
        ctx = no_sync_ctx_fn(is_last) if no_sync_ctx_fn else nullcontext()
        with ctx, torch.random.fork_rng(devices=devs):
            torch.set_rng_state(cpu_st)
            if devs and cuda_st is not None:
                torch.cuda.set_rng_state(cuda_st, q_all.device)
            q_mb = encode_q_fn(chunk).float()
            q_mb.backward(q_grads[offset:offset + len(q_mb)])
        offset += len(chunk)
        chunk_idx += 1

    offset = 0
    for chunk, (cpu_st, cuda_st) in zip(t_slices, t_rng_states):
        is_last = (chunk_idx == total_chunks - 1)
        ctx = no_sync_ctx_fn(is_last) if no_sync_ctx_fn else nullcontext()
        with ctx, torch.random.fork_rng(devices=devs):
            torch.set_rng_state(cpu_st)
            if devs and cuda_st is not None:
                torch.cuda.set_rng_state(cuda_st, t_all.device)
            t_mb = encode_t_fn(chunk).float()
            t_mb.backward(t_grads[offset:offset + len(t_mb)])
        offset += len(chunk)
        chunk_idx += 1

    return float(loss.detach())


@torch.inference_mode()
def evaluate_pinpoint_dev(model, processor, dev_data, device, embed_dim=2048, batch_size=8, qcfg=None):
    """Evaluate current LoRA adapter on PinPoint dev subset (never used for training)."""
    qcfg = qcfg or Qwen3ModelConfig()
    model.eval()
    g_ids = sorted(dev_data.gallery.keys())

    def _enc_imgs(paths):
        convs, imgs = [], []
        for p in paths:
            with Image.open(p) as im:
                imgs.append([im.convert("RGB")])
            convs.append([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": qcfg.gallery_instruction}]}])
        return _forward_qwen3_emb(model, _prepare_qwen3_inputs(processor, convs, imgs, device, qcfg.add_generation_prompt), embed_dim).cpu()

    g_emb = torch.cat([_enc_imgs([dev_data.gallery[i] for i in g_ids[s:s + batch_size]]) for s in range(0, len(g_ids), batch_size)], dim=0)
    q_embs = []
    for s in range(0, len(dev_data.queries), batch_size):
        convs, imgs = [], []
        for q in dev_data.queries[s:s + batch_size]:
            q_imgs, content = [], []
            for ref in q.reference_ids:
                with Image.open(dev_data.gallery[ref]) as im:
                    q_imgs.append(im.convert("RGB"))
                content.append({"type": "image"})
            content.append({"type": "text", "text": f"{qcfg.query_instruction}{q.instruction}"})
            imgs.append(q_imgs)
            convs.append([{"role": "user", "content": content}])
        q_embs.append(_forward_qwen3_emb(model, _prepare_qwen3_inputs(processor, convs, imgs, device, qcfg.add_generation_prompt), embed_dim).cpu())
    q_emb = torch.cat(q_embs, dim=0)

    search = VectorSearch(g_ids, g_emb.to(device))
    ranked, _ = search.search(q_emb.to(device), k=50, exclude_ids=[set(q.reference_ids) for q in dev_data.queries])
    preds = {q.query_id: r for q, r in zip(dev_data.queries, ranked)}
    return evaluate_predictions(preds, dev_data.queries, ks=(1, 5, 10, 25, 50))


def sample_mined_batch_targets(batch, hard_negatives: int, rng, mined_map=None, skip_top_k: int = 3):
    """Sample positive targets plus Stage-1-mined hard negatives (falling back to CIRR subset_ids)."""
    if not mined_map:
        return sample_batch_targets(batch, hard_negatives, rng)
    target_ids, seen = [], set()
    for q in batch:
        for pid in q.positive_ids:
            if pid not in seen:
                seen.add(pid)
                target_ids.append(pid)
        cands = [c for c in mined_map.get(q.query_id, [])[skip_top_k:] if c not in q.positive_ids and c not in q.reference_ids]
        sub_negs = [c for c in getattr(q, "subset_ids", ()) if c not in q.positive_ids and c not in q.reference_ids and c not in cands]
        rng.shuffle(cands)
        pool = cands + sub_negs
        for neg in pool[:hard_negatives]:
            if neg not in seen:
                seen.add(neg)
                target_ids.append(neg)
    return target_ids


def main():
    parser = argparse.ArgumentParser(description="Train Qwen3-VL-Embedding-2B with PEFT LoRA on CIRR")
    parser.add_argument("--cirr-root", required=True)
    parser.add_argument("--model-name", default=None, help="Optional HF model name override (e.g. Alibaba-NLP/core-emb-2b)")
    parser.add_argument("--mined-cache", default=None, help="Optional cirr_stage1_mined.pt for hard negatives")
    parser.add_argument("--skip-top-k", type=int, default=3, help="Skip top-k mined candidates to reduce CIRR false negatives")
    parser.add_argument("--dev-size", type=int, default=500, help="CIRR-dev split size for checkpointing when PinPoint dev is omitted")
    parser.add_argument("--pinpoint-dev-parquet", default=None)
    parser.add_argument("--pinpoint-dev-images", default="data/pinpoint_images")
    parser.add_argument("--pinpoint-dev-max-queries", type=int, default=200)
    parser.add_argument("--output-dir", default="checkpoints/qwen3_lora")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--hard-negatives", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--official-targets", action="store_true", help="Use official 6 targets without o_proj")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--max-pixels", type=int, default=448 * 448, help="Max image pixels for vision processor to prevent OOM")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModel, AutoProcessor

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    seed_everything(args.seed + rank)
    qcfg = Qwen3ModelConfig(name=args.model_name) if args.model_name else Qwen3ModelConfig()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    try:
        processor = AutoProcessor.from_pretrained(qcfg.name, trust_remote_code=True, max_pixels=args.max_pixels)
    except TypeError:
        processor = AutoProcessor.from_pretrained(qcfg.name, trust_remote_code=True)
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None and args.max_pixels > 0:
        if hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = args.max_pixels
        if isinstance(getattr(img_proc, "size", None), dict) and "longest_edge" in img_proc.size:
            img_proc.size["longest_edge"] = args.max_pixels
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"

    if world_size > 1 and rank != 0:
        dist.barrier()
    base_model = AutoModel.from_pretrained(qcfg.name, torch_dtype=dtype, trust_remote_code=True).to(device)
    if world_size > 1 and rank == 0:
        dist.barrier()

    targets = OFFICIAL_QWEN3_LORA_TARGETS if args.official_targets else None
    raw_model = apply_qwen3_lora(base_model, r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, target_modules=targets)
    raw_model.train()
    model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else raw_model

    full_train = load_cirr(args.cirr_root, split="train")
    train_data, cirr_dev = split_cirr_train_dev(full_train, dev_size=args.dev_size, seed=args.seed) if args.dev_size > 0 else (full_train, None)
    mined_map = torch.load(args.mined_cache, map_location="cpu", weights_only=True) if args.mined_cache else None
    dev_data = None
    if rank == 0 and args.pinpoint_dev_parquet:
        from training.benchmark_stage1_pinpoint import prepare_pinpoint_subset
        dev_data = prepare_pinpoint_subset(Path(args.pinpoint_dev_parquet), Path(args.pinpoint_dev_images), max_queries=args.pinpoint_dev_max_queries, seed=args.seed)
    elif rank == 0 and cirr_dev is not None:
        dev_data = cirr_dev

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    scheduler = make_warmup_cosine_scheduler(optimizer, args.steps, warmup_ratio=args.warmup_ratio)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))

    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()
    best_map10 = -1.0
    history = []

    def _enc_queries(batch_qs):
        convs, imgs = [], []
        for q in batch_qs:
            q_imgs, content = [], []
            for ref in q.reference_ids:
                with Image.open(train_data.gallery[ref]) as im:
                    q_imgs.append(im.convert("RGB"))
                content.append({"type": "image"})
            content.append({"type": "text", "text": f"{qcfg.query_instruction}{q.instruction}"})
            imgs.append(q_imgs)
            convs.append([{"role": "user", "content": content}])
        return _forward_qwen3_emb(model, _prepare_qwen3_inputs(processor, convs, imgs, device, qcfg.add_generation_prompt), qcfg.embed_dim)

    def _enc_targets(t_ids):
        convs, imgs = [], []
        for tid in t_ids:
            with Image.open(train_data.gallery[tid]) as im:
                imgs.append([im.convert("RGB")])
            convs.append([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": qcfg.gallery_instruction}]}])
        return _forward_qwen3_emb(model, _prepare_qwen3_inputs(processor, convs, imgs, device, qcfg.add_generation_prompt), qcfg.embed_dim)

    for step in range(args.steps):
        model.train()
        rng = random.Random(args.seed + step * 100 + rank)
        batch = rng.sample(train_data.queries, min(args.batch_size, len(train_data.queries)))
        target_ids = sample_mined_batch_targets(batch, args.hard_negatives, rng, mined_map=mined_map, skip_top_k=args.skip_top_k)
        pos_mask = torch.tensor([[i in q.positive_ids for i in target_ids] for q in batch], dtype=torch.bool)

        optimizer.zero_grad(set_to_none=True)
        sync_fn = (lambda is_last_chunk: nullcontext() if (world_size == 1 or is_last_chunk) else model.no_sync())
        loss_val = grad_cache_step(
            _enc_queries,
            _enc_targets,
            batch,
            target_ids,
            pos_mask,
            args.temperature,
            args.micro_batch,
            grad_scaler=scaler,
            no_sync_ctx_fn=sync_fn,
            query_pos_ids=[set(q.positive_ids) for q in batch],
            target_ids_list=target_ids,
        )
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if rank == 0:
            rec = {"step": step + 1, "loss": loss_val, "lr": float(scheduler.get_last_lr()[0])}
            if (step + 1) % 25 == 0:
                print(f"step={step + 1}/{args.steps} loss={loss_val:.4f} lr={rec['lr']:.2e}", flush=True)
            if dev_data is not None and (step + 1) % args.eval_every == 0:
                m = evaluate_pinpoint_dev(raw_model, processor, dev_data, device, qcfg.embed_dim, qcfg=qcfg)
                rec["dev_mAP@10"] = m["mAP@10"]
                rec["dev_R@1"] = m["Recall@1"]
                print(f"[eval step={step + 1}] dev R@1={m['Recall@1']:.4f} mAP@10={m['mAP@10']:.4f}", flush=True)
                if m["mAP@10"] > best_map10:
                    best_map10 = m["mAP@10"]
                    raw_model.save_pretrained(out_dir / "best_adapter")
            history.append(rec)
        if world_size > 1 and (args.pinpoint_dev_parquet or cirr_dev is not None) and (step + 1) % args.eval_every == 0:
            dist.barrier()

    if rank == 0:
        raw_model.save_pretrained(out_dir / "last_adapter")
        (out_dir / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

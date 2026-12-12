"""Stage 1 PEFT LoRA trainer for Qwen3-VL-Embedding-2B on CIRR with fp32 InfoNCE & PinPoint dev checkpointing."""
import argparse
import json
import math
import os
import random
from pathlib import Path
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn import functional as F

from ml.config import Qwen3ModelConfig
from ml.retriever import VectorSearch, last_token_pool
from training.datasets.cirr import load_cirr, split_cirr_train_dev
from training.datasets.pinpoint import load_pinpoint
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
    from peft import LoraConfig, TaskType, get_peft_model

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
    """Gather embeddings across DDP ranks while preserving local rank gradient."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return tensor
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor.contiguous())
    gathered[rank] = tensor
    return torch.cat(gathered, dim=0)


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
) -> float:
    """Two-pass GradCache contrastive step: large effective negative pool at micro-batch VRAM."""
    with torch.no_grad():
        q_chunks = [encode_q_fn(query_items[i:i + micro_batch]).detach() for i in range(0, len(query_items), micro_batch)]
        t_chunks = [encode_t_fn(target_items[i:i + micro_batch]).detach() for i in range(0, len(target_items), micro_batch)]
    q_all = torch.cat(q_chunks, dim=0).float().requires_grad_(True)
    t_all = torch.cat(t_chunks, dim=0).float().requires_grad_(True)

    loss = fp32_infonce_loss(q_all, t_all, positive_mask.to(q_all.device), temperature=temperature)
    loss.backward()
    q_grads = q_all.grad.detach()
    t_grads = t_all.grad.detach()

    for i in range(0, len(query_items), micro_batch):
        q_mb = encode_q_fn(query_items[i:i + micro_batch]).float()
        q_mb.backward(q_grads[i:i + len(q_mb)])

    for i in range(0, len(target_items), micro_batch):
        t_mb = encode_t_fn(target_items[i:i + micro_batch]).float()
        t_mb.backward(t_grads[i:i + len(t_mb)])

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
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModel, AutoProcessor

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    seed_everything(args.seed + rank)
    qcfg = Qwen3ModelConfig(name=args.model_name) if args.model_name else Qwen3ModelConfig()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(qcfg.name, trust_remote_code=True)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    base_model = AutoModel.from_pretrained(qcfg.name, torch_dtype=dtype, trust_remote_code=True).to(device)
    targets = OFFICIAL_QWEN3_LORA_TARGETS if args.official_targets else None
    model = apply_qwen3_lora(base_model, r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, target_modules=targets)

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

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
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
        loss_val = grad_cache_step(_enc_queries, _enc_targets, batch, target_ids, pos_mask, args.temperature, args.micro_batch)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()

        if rank == 0:
            rec = {"step": step + 1, "loss": loss_val, "lr": float(scheduler.get_last_lr()[0])}
            if (step + 1) % 25 == 0:
                print(f"step={step + 1}/{args.steps} loss={loss_val:.4f} lr={rec['lr']:.2e}", flush=True)
            if dev_data is not None and (step + 1) % args.eval_every == 0:
                m = evaluate_pinpoint_dev(model, processor, dev_data, device, qcfg.embed_dim, qcfg=qcfg)
                rec["dev_mAP@10"] = m["mAP@10"]
                rec["dev_R@1"] = m["Recall@1"]
                print(f"[eval step={step + 1}] dev R@1={m['Recall@1']:.4f} mAP@10={m['mAP@10']:.4f}", flush=True)
                if m["mAP@10"] > best_map10:
                    best_map10 = m["mAP@10"]
                    model.save_pretrained(out_dir / "best_adapter")
            history.append(rec)

    if rank == 0:
        model.save_pretrained(out_dir / "last_adapter")
        (out_dir / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Stage 2 PEFT LoRA listwise SFT trainer for lightonai/LightOn-rerank-LW-0.8B on CIRR."""
import argparse
from contextlib import nullcontext
import json
import os
import random
from pathlib import Path
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_

from ml.reranker import LightOnListwiseReranker
from training.datasets.cirr import load_cirr
from training.train_stage1 import make_warmup_cosine_scheduler, seed_everything
from training.train_stage1_qwen3 import LLM_LORA_TARGETS


def apply_causal_lora(model, r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05, target_modules=None):
    """Freeze vision tower and attach PEFT LoRA adapters to LLM projection/MLP layers."""
    from ml.pipeline import guard_peft_torchao
    from peft import LoraConfig, TaskType, get_peft_model

    guard_peft_torchao()
    for _, param in model.named_parameters():
        param.requires_grad_(False)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(target_modules) if target_modules is not None else LLM_LORA_TARGETS,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_cfg)
    for name, param in peft_model.named_parameters():
        if any(tok in name.lower() for tok in ("visual", "vision_tower", "vision_model", "patch_embed")):
            param.requires_grad_(False)

    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    if hasattr(peft_model, "gradient_checkpointing_enable"):
        peft_model.gradient_checkpointing_enable()
    return peft_model


def build_cirr_listwise_sample(query, all_gallery_ids: list[str], window_size: int = 4, rng=None):
    """Build a shuffled 4-candidate CIRR window (1 positive + hard subset negatives) and ranking string."""
    rng = rng or random
    pos_id = query.positive_ids[0]
    ref_set = set(query.reference_ids)
    hard_negs = [cid for cid in query.subset_ids if cid != pos_id and cid not in ref_set]
    rng.shuffle(hard_negs)
    negs = hard_negs[:window_size - 1]
    while len(negs) < window_size - 1:
        cand = rng.choice(all_gallery_ids)
        if cand != pos_id and cand not in ref_set and cand not in negs:
            negs.append(cand)

    cands = [pos_id] + negs
    rng.shuffle(cands)
    pos_slot = cands.index(pos_id) + 1
    neg_slots = [i + 1 for i, cid in enumerate(cands) if cid != pos_id]
    target_text = " > ".join(f"[{s}]" for s in [pos_slot] + neg_slots)
    return list(query.reference_ids), query.instruction, cands, cands.index(pos_id), target_text


def build_listwise_sft_example(processor, ref_imgs: list, instruction_text: str, cand_imgs: list, target_text: str):
    """Tokenize multimodal listwise prompt + target ranking with prompt tokens masked to -100."""
    conv = LightOnListwiseReranker.build_window_conversation(None, instruction_text, len(ref_imgs), len(cand_imgs))
    prompt_text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt_text], images=ref_imgs + cand_imgs, padding=True, return_tensors="pt")

    tokenizer = getattr(processor, "tokenizer", processor)
    eos = getattr(tokenizer, "eos_token", "") or ""
    target_ids = tokenizer(target_text + eos, add_special_tokens=False, return_tensors="pt")["input_ids"]

    prompt_ids = inputs["input_ids"]
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in inputs and isinstance(inputs[key], torch.Tensor) and inputs[key].shape == prompt_ids.shape:
            inputs[key] = torch.cat([inputs[key], torch.zeros_like(target_ids)], dim=1)
    inputs["input_ids"] = torch.cat([prompt_ids, target_ids], dim=1)
    inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(target_ids)], dim=1)
    inputs["labels"] = torch.cat([torch.full_like(prompt_ids, -100), target_ids], dim=1)
    return inputs


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


@torch.inference_mode()
def evaluate_cirr_listwise_top1(model, processor, val_data, max_queries: int = 100, seed: int = 42) -> float:
    """Measure Top-1 accuracy on shuffled 4-candidate CIRR validation windows."""
    model.eval()
    rng = random.Random(seed)
    gallery_ids = sorted(val_data.gallery.keys())
    subset = val_data.queries[:max_queries]
    reranker = LightOnListwiseReranker(model, processor, window_size=4, stride=2)
    hits = 0
    for q in subset:
        ref_ids, instr, cand_ids, pos_idx, _ = build_cirr_listwise_sample(q, gallery_ids, window_size=4, rng=rng)
        ref_imgs = [_load_rgb(val_data.gallery[r]) for r in ref_ids]
        cand_imgs = [_load_rgb(val_data.gallery[c]) for c in cand_ids]
        perm = reranker._rank_window(ref_imgs, instr, cand_imgs)
        if perm and perm[0] == pos_idx:
            hits += 1
    model.train()
    return hits / max(1, len(subset))


def main():
    parser = argparse.ArgumentParser(description="Fine-tune LightOn-rerank-LW-0.8B with LoRA on CIRR")
    parser.add_argument("--cirr-root", required=True)
    parser.add_argument("--model-name", default="lightonai/LightOn-rerank-LW-0.8B")
    parser.add_argument("--out-dir", default="checkpoints/lighton_lora")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-queries", type=int, default=100)
    parser.add_argument("--max-pixels", type=int, default=448 * 448)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device)

    seed_everything(args.seed + rank)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    train_data = load_cirr(args.cirr_root, split="train")
    val_data = load_cirr(args.cirr_root, split="val") if rank == 0 else None
    train_gallery_ids = sorted(train_data.gallery.keys())

    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    try:
        processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True, max_pixels=args.max_pixels)
    except TypeError:
        processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)

    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, torch_dtype=dtype, trust_remote_code=True
    ).to(device)
    raw_model = apply_causal_lora(base_model)
    raw_model.train()
    model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else raw_model

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = make_warmup_cosine_scheduler(optimizer, args.steps, warmup_ratio=0.05)

    zs_top1 = 0.0
    best_top1 = 0.0
    history = []
    if rank == 0:
        zs_top1 = evaluate_cirr_listwise_top1(raw_model, processor, val_data, max_queries=args.eval_queries, seed=args.seed)
        print(f"Zero-shot CIRR val Top-1 (4-way): {zs_top1:.4f} (world_size={world_size})")
        best_top1 = zs_top1
        history.append({"step": 0, "val_top1": zs_top1})
        raw_model.save_pretrained(out_dir / "best_adapter")
        processor.save_pretrained(out_dir / "best_adapter")
    if world_size > 1:
        dist.barrier()

    rng = random.Random(args.seed + rank)
    local_accum = max(1, args.grad_accum // world_size)
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    for step in range(1, args.steps + 1):
        step_loss = 0.0
        for accum_idx in range(local_accum):
            q = rng.choice(train_data.queries)
            ref_ids, instr, cand_ids, _, target_text = build_cirr_listwise_sample(
                q, train_gallery_ids, window_size=4, rng=rng
            )
            ref_imgs = [_load_rgb(train_data.gallery[r]) for r in ref_ids]
            cand_imgs = [_load_rgb(train_data.gallery[c]) for c in cand_ids]
            batch = build_listwise_sft_example(processor, ref_imgs, instr, cand_imgs, target_text)
            batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
            sync_ctx = model.no_sync() if (world_size > 1 and accum_idx < local_accum - 1) else nullcontext()
            with sync_ctx:
                out = model(**batch, return_dict=True)
                loss = out.loss.float() / local_accum
                loss.backward()
            step_loss += float(loss.detach())

        clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        running_loss += step_loss

        if rank == 0 and step % 25 == 0:
            print(f"step={step}/{args.steps} loss={running_loss / 25:.4f} lr={scheduler.get_last_lr()[0]:.2e}")
            running_loss = 0.0

        if step % args.eval_every == 0 or step == args.steps:
            if rank == 0:
                val_top1 = evaluate_cirr_listwise_top1(raw_model, processor, val_data, max_queries=args.eval_queries, seed=args.seed)
                print(f"[eval step={step}] CIRR val Top-1 (4-way): {val_top1:.4f} (best={best_top1:.4f})")
                history.append({"step": step, "val_top1": val_top1})
                if val_top1 >= best_top1:
                    best_top1 = val_top1
                    raw_model.save_pretrained(out_dir / "best_adapter")
                    processor.save_pretrained(out_dir / "best_adapter")
            if world_size > 1:
                dist.barrier()

    if rank == 0:
        raw_model.save_pretrained(out_dir / "last_adapter")
        (out_dir / "train_summary.json").write_text(
            json.dumps({"zero_shot_val_top1": zs_top1, "best_val_top1": best_top1, "history": history}, indent=2),
            encoding="utf-8",
        )
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

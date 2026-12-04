"""Stage 1 Trainer: InfoNCE + Hard Negatives, Warmup + Cosine LR, AMP fp16."""
import argparse
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from ml.config import ModelConfig, TrainStage1Config
from ml.retriever import BGERetriever
from training.datasets.cirr import load_cirr


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def contrastive_loss(queries, targets, positive_mask, temperature=0.07):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scores = F.normalize(queries, dim=-1) @ F.normalize(targets, dim=-1).T / temperature
    if not positive_mask.any(1).all():
        raise ValueError("Each query row must have at least one positive")
    return (
        torch.logsumexp(scores, dim=1)
        - torch.logsumexp(scores.masked_fill(~positive_mask, -torch.inf), dim=1)
    ).mean()


def make_warmup_cosine_scheduler(optimizer, total_steps, warmup_ratio=0.05):
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if total_steps > 1 and warmup_ratio > 0 else 0

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(path, model, optimizer, scheduler, step, config_dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "config": config_dict,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore_checkpoint(path, model, optimizer=None, scheduler=None):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])
    return state


def sample_batch_targets(batch, hard_negatives, rng):
    """Collect unique positives + subset hard negatives for InfoNCE."""
    ids = list(dict.fromkeys(i for q in batch for i in q.positive_ids))
    for q in batch:
        negatives = [i for i in q.subset_ids if i not in q.positive_ids and i not in q.reference_ids]
        rng.shuffle(negatives)
        ids.extend(negatives[:hard_negatives])
    return list(dict.fromkeys(ids))


def train_stage1(model, data, cfg: TrainStage1Config, resume=None):
    if data.protocol.startswith("pinpoint"):
        raise ValueError("PinPoint is reserved strictly for evaluation")
    if data.split != "train":
        raise ValueError("Stage 1 training requires train split")

    seed_everything(cfg.seed)
    model.configure_training(cfg.policy)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = make_warmup_cosine_scheduler(optimizer, cfg.steps, cfg.warmup_ratio)

    use_amp = cfg.amp and torch.device(model.device).type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_step = 0
    if resume:
        state = restore_checkpoint(resume, model, optimizer, scheduler)
        start_step = int(state["step"])

    config_dict = vars(cfg)
    model.train()
    history = []

    for step in range(start_step, cfg.steps):
        rng = random.Random(cfg.seed + step)
        batch = rng.sample(data.queries, min(cfg.batch_size, len(data.queries)))
        target_ids = sample_batch_targets(batch, cfg.hard_negatives, rng)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            query_emb = model.query_from_records(batch, data.gallery, mode="composed")
            target_emb = model.encode_gallery(model.pixels([data.gallery[i] for i in target_ids]))
            pos_mask = torch.tensor(
                [[i in q.positive_ids for i in target_ids] for q in batch],
                device=model.device,
                dtype=torch.bool,
            )
            loss = contrastive_loss(query_emb, target_emb, pos_mask, temperature=cfg.temperature)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        history.append({
            "step": step + 1,
            "loss": float(loss.detach()),
            "lr": float(scheduler.get_last_lr()[0]),
        })
        if cfg.save_every > 0 and (step + 1) % cfg.save_every == 0:
            save_checkpoint(cfg.output, model, optimizer, scheduler, step + 1, config_dict)

    save_checkpoint(cfg.output, model, optimizer, scheduler, max(start_step, cfg.steps), config_dict)
    log_path = Path(cfg.output).with_suffix(".log.json")
    log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


def main():
    parser = argparse.ArgumentParser(description="Train Stage 1 BGE-VL Retriever on CIRR")
    parser.add_argument("--cirr-root", required=True)
    parser.add_argument("--output", default="checkpoints/retriever_stage1.pt")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    mcfg = ModelConfig()
    tcfg = TrainStage1Config(
        device=args.device,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        output=args.output,
    )
    data = load_cirr(args.cirr_root, split="train")
    model = BGERetriever.from_pretrained(mcfg.name, mcfg.revision, device=tcfg.device, fusion=mcfg.fusion)
    history = train_stage1(model, data, tcfg, resume=args.resume)
    print(f"Finished {len(history)} steps; final loss={history[-1]['loss']:.4f}")


if __name__ == "__main__":
    main()

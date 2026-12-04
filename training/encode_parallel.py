"""Multi-GPU Stage 0 PoolerCache encoder via torch.distributed.run (--nproc_per_node=2)."""
import argparse
import os
from pathlib import Path
import torch
import torch.distributed as dist

from ml.config import ModelConfig
from ml.indexer import build_pooler_cache, merge_pooler_shards
from ml.retriever import BGERetriever
from training.datasets.cirr import load_cirr
from training.datasets.pinpoint import load_pinpoint


def shard_dict(mapping: dict, rank: int, world_size: int) -> dict:
    keys = sorted(mapping.keys())[rank::world_size]
    return {k: mapping[k] for k in keys}


def main():
    parser = argparse.ArgumentParser(description="2-GPU parallel Stage 0 PoolerCache encoder")
    parser.add_argument("--dataset", choices=("cirr", "pinpoint"), required=True)
    parser.add_argument("--root", required=True, help="CIRR root or PinPoint annotations path")
    parser.add_argument("--split", default="val", help="CIRR split")
    parser.add_argument("--image-root", default="data/pinpoint_images", help="PinPoint image root")
    parser.add_argument("--gallery-manifest", default=None, help="PinPoint gallery manifest JSON")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dtype", default="float16", choices=("float16", "float32"))
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))

    if world_size > 1:
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if args.dataset == "cirr":
        data = load_cirr(args.root, split=args.split)
    else:
        data = load_pinpoint(args.root, args.image_root, args.gallery_manifest)

    mcfg = ModelConfig()
    model = BGERetriever.from_pretrained(mcfg.name, mcfg.revision, device=device, fusion=mcfg.fusion)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])

    out_dir = Path(args.cache_dir)
    if world_size == 1:
        meta = build_pooler_cache(model, data.gallery, out_dir, batch_size=args.batch_size, dtype=args.dtype)
        print("Built single-GPU pooler cache:", meta)
        return

    shard_dir = out_dir / f"shard_rank_{rank}"
    shard_gallery = shard_dict(data.gallery, rank, world_size)
    if shard_gallery:
        build_pooler_cache(model, shard_gallery, shard_dir, batch_size=args.batch_size, dtype=args.dtype)

    dist.barrier()
    if rank == 0:
        shard_dirs = [out_dir / f"shard_rank_{r}" for r in range(world_size) if (out_dir / f"shard_rank_{r}" / "pooler.pt").exists()]
        meta = merge_pooler_shards(shard_dirs, out_dir)
        print(f"Merged {world_size}-GPU pooler cache:", meta)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

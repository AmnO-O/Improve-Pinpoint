"""Stage 0: Offline pooler_output [N, 1024] cache & on-the-fly projection index."""
import json
from pathlib import Path
import torch
from torch.nn import functional as F


def _batches(items, batch_size):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    for offset in range(0, len(items), batch_size):
        yield items[offset:offset + batch_size]


def build_pooler_cache(model, gallery, cache_dir, metadata=None, batch_size=32, dtype="float16"):
    """Encode gallery images once into pre-projection pooler_output [N, 1024].

    Fine-tuning Stage 1 (policy='projection') only updates visual_projection, so
    caching pooler_output avoids re-running ViT-L/14 over 100k+ images.
    """
    if dtype not in {"float16", "float32"}:
        raise ValueError("dtype must be float16 or float32")
    if not gallery:
        raise ValueError("Gallery must be nonempty")

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    torch_dtype = torch.float16 if dtype == "float16" else torch.float32

    ordered_ids = sorted(gallery.keys())
    chunks = []
    model.eval()
    with torch.inference_mode():
        for ids in _batches(ordered_ids, batch_size):
            pixels = model.pixels([gallery[i] for i in ids])
            pooler = model.encode_pooler(pixels).detach().cpu().to(torch_dtype)
            chunks.append(pooler)

    pooler_tensor = torch.cat(chunks, dim=0)
    torch.save({"ids": ordered_ids, "pooler": pooler_tensor}, cache_path / "pooler.pt")

    meta = dict(metadata or {})
    meta.update({
        "version": 1,
        "feature_layer": "vision.pooler_output",
        "dtype": dtype,
        "count": len(ordered_ids),
        "dim": int(pooler_tensor.shape[1]),
    })
    tmp = cache_path / "manifest.tmp"
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp.replace(cache_path / "manifest.json")
    return meta


def merge_pooler_shards(shard_dirs, out_dir, metadata=None):
    """Merge per-rank pooler shards into a single canonical PoolerCache."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    all_ids, all_pooler = [], []
    for sdir in shard_dirs:
        payload = torch.load(Path(sdir) / "pooler.pt", map_location="cpu", weights_only=True)
        all_ids.extend(payload["ids"])
        all_pooler.append(payload["pooler"])

    if len(all_ids) != len(set(all_ids)) or not all_ids:
        raise ValueError("Merged pooler shards contain duplicate or empty IDs")

    pooler_cat = torch.cat(all_pooler, dim=0)
    order = sorted(range(len(all_ids)), key=lambda i: all_ids[i])
    ordered_ids = [all_ids[i] for i in order]
    ordered_pooler = pooler_cat[order]
    torch.save({"ids": ordered_ids, "pooler": ordered_pooler}, out_path / "pooler.pt")

    dtype = "float16" if ordered_pooler.dtype == torch.float16 else "float32"
    meta = dict(metadata or {})
    meta.update({
        "version": 1,
        "feature_layer": "vision.pooler_output",
        "dtype": dtype,
        "count": len(ordered_ids),
        "dim": int(ordered_pooler.shape[1]),
    })
    tmp = out_path / "manifest.tmp"
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp.replace(out_path / "manifest.json")
    return meta


def save_embedding_cache(ids, embeddings, cache_dir, metadata=None, dtype="float16"):
    """Save pre-computed gallery embeddings [N, D] (e.g. Qwen3-VL-Embedding-2B)."""
    if dtype not in {"float16", "float32"}:
        raise ValueError("dtype must be float16 or float32")
    if len(ids) != len(embeddings) or len(ids) != len(set(ids)) or not ids:
        raise ValueError("IDs must be nonempty, unique, and match embeddings")
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    torch_dtype = torch.float16 if dtype == "float16" else torch.float32
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    ordered_ids = [ids[i] for i in order]
    ordered_emb = embeddings[order].detach().cpu().to(torch_dtype)
    torch.save({"ids": ordered_ids, "embeddings": ordered_emb}, cache_path / "embeddings.pt")
    meta = dict(metadata or {})
    meta.update({"version": 1, "dtype": dtype, "count": len(ordered_ids), "dim": int(ordered_emb.shape[1])})
    tmp = cache_path / "manifest.tmp"
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp.replace(cache_path / "manifest.json")
    return meta


def merge_embedding_shards(shard_dirs, out_dir, metadata=None):
    """Merge per-rank embedding shards into a single canonical embedding cache."""
    all_ids, all_embs = [], []
    for sdir in shard_dirs:
        payload = torch.load(Path(sdir) / "embeddings.pt", map_location="cpu", weights_only=True)
        all_ids.extend(payload["ids"])
        all_embs.append(payload["embeddings"])
    merged_emb = torch.cat(all_embs, dim=0)
    dtype = "float16" if merged_emb.dtype == torch.float16 else "float32"
    return save_embedding_cache(all_ids, merged_emb, out_dir, metadata=metadata, dtype=dtype)


class EmbeddingCache:
    """Loads pre-computed normalized gallery embeddings [N, D]."""

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.manifest = json.loads((self.cache_dir / "manifest.json").read_text(encoding="utf-8"))
        payload = torch.load(self.cache_dir / "embeddings.pt", map_location="cpu", weights_only=True)
        self.ids = list(payload["ids"])
        self.embeddings = payload["embeddings"]


class PoolerCache:
    """Loads pre-projection pooler_output [N, D_v] and projects on-the-fly."""

    def __init__(self, cache_dir, expected=None):
        self.cache_dir = Path(cache_dir)
        self.manifest = json.loads((self.cache_dir / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("version") != 1:
            raise ValueError("Unsupported pooler cache version")
        for key, value in (expected or {}).items():
            if self.manifest.get(key) != json.loads(json.dumps(value)):
                raise ValueError(f"Pooler cache mismatch: {key}")
        payload = torch.load(self.cache_dir / "pooler.pt", map_location="cpu", weights_only=True)
        self.ids = list(payload["ids"])
        self.pooler = payload["pooler"]  # [N, D_v]
        self.id_to_idx = {image_id: idx for idx, image_id in enumerate(self.ids)}

    @torch.inference_mode()
    def project_gallery(self, visual_projection, device="cpu", batch_size=2048, out_dtype=torch.float32):
        """Apply visual_projection [1024 -> 768] + L2 normalize to build G [N, 768]."""
        target_device = torch.device(device)
        proj_dtype = next(visual_projection.parameters()).dtype
        projected = []
        for start in range(0, len(self.ids), batch_size):
            batch = self.pooler[start:start + batch_size].to(device=target_device, dtype=proj_dtype)
            emb = F.normalize(visual_projection(batch), dim=-1)
            projected.append(emb.to(dtype=out_dtype))
        return torch.cat(projected, dim=0)

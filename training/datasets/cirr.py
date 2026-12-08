"""CIRR dataset loader (official cap.rc2.* / split.rc2.* layout)."""
import json
import random
from pathlib import Path
from . import Query, RetrievalData


def split_cirr_train_dev(data: RetrievalData, dev_size: int = 1000, seed: int = 42):
    """Deterministically split CIRR train into (train_sub, dev_sub) so CIRR val/PinPoint stay untouched."""
    if dev_size <= 0 or dev_size >= len(data.queries):
        raise ValueError(f"dev_size must be in 1..{len(data.queries) - 1}, got {dev_size}")
    indices = list(range(len(data.queries)))
    random.Random(seed).shuffle(indices)
    dev_idx = set(indices[:dev_size])
    train_qs = [q for i, q in enumerate(data.queries) if i not in dev_idx]
    dev_qs = [q for i, q in enumerate(data.queries) if i in dev_idx]
    return (
        RetrievalData(train_qs, data.gallery, f"{data.split}_sub", data.protocol),
        RetrievalData(dev_qs, data.gallery, f"{data.split}_dev", data.protocol),
    )


def load_cirr(root, split="val"):
    if split not in {"train", "val", "test1"}:
        raise ValueError("CIRR split must be 'train', 'val', or 'test1'")
    root = Path(root)
    captions = json.loads((root / "cirr" / "captions" / f"cap.rc2.{split}.json").read_text(encoding="utf-8"))
    mapping = json.loads((root / "cirr" / "image_splits" / f"split.rc2.{split}.json").read_text(encoding="utf-8"))
    gallery = {str(k): (root / v).resolve() for k, v in mapping.items()}
    queries = [
        Query(
            query_id=str(row["pairid"]),
            reference_ids=(row["reference"],),
            instruction=row["caption"],
            positive_ids=(row["target_hard"],) if "target_hard" in row else (),
            subset_ids=tuple(row.get("img_set", {}).get("members", [])),
            group="one_image",
        )
        for row in captions
    ]
    return RetrievalData(queries, gallery, split, "cirr")

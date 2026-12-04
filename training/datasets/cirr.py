"""CIRR dataset loader (official cap.rc2.* / split.rc2.* layout)."""
import json
from pathlib import Path
from . import Query, RetrievalData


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

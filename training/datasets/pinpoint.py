"""PinPoint dataset loader (reserved strictly for evaluation, never training)."""
import json
from pathlib import Path
from . import Query, RetrievalData


def normalize_query_id(value):
    return str(value).removeprefix("query_").zfill(5)


def load_pinpoint(annotations, image_root, gallery_manifest=None):
    annotations, image_root = Path(annotations), Path(image_root)
    if annotations.suffix == ".parquet":
        import pandas as pd
        rows = pd.read_parquet(annotations).to_dict("records")
    else:
        rows = json.loads(annotations.read_text(encoding="utf-8"))

    gallery = {}
    if gallery_manifest:
        mapping = json.loads(Path(gallery_manifest).read_text(encoding="utf-8"))
        gallery.update({str(k): image_root / v for k, v in mapping.items()})

    queries = []
    for row in rows:
        if "query_images" in row:
            refs = tuple(x["signature"] for x in row["query_images"])
            pos_items = row.get("positive_images_sample", [])
            neg_items = row.get("negative_images_sample", [])
            for x in row["query_images"] + pos_items + neg_items:
                gallery.setdefault(x["signature"], image_root / x["local_file"])
            positives = tuple(x["signature"] for x in pos_items)
            negatives = tuple(x["signature"] for x in neg_items)
        else:
            refs = tuple(
                str(row[k])
                for k in ("query_image_signature", "query_image_signature2")
                if row.get(k) is not None and str(row[k]) not in {"", "nan", "None"}
            )
            positives = tuple(str(x) for x in row.get("positive_candidates", []))
            negatives = tuple(str(x) for x in row.get("negative_candidates", []))

        queries.append(
            Query(
                query_id=normalize_query_id(row["query_id"]),
                reference_ids=refs,
                instruction=row["instruction"],
                positive_ids=positives,
                negative_ids=negatives,
                group=str(row.get("query_category") or row.get("category") or "default"),
            )
        )

    protocol = "pinpoint" if gallery_manifest else "pinpoint_sample"
    return RetrievalData(queries, gallery, "test", protocol)

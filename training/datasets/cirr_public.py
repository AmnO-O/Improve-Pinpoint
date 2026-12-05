"""Loader for professor's CIRR-Public CSV/ZIP format (queries.csv, images.csv, optional gt.csv)."""
import io
from pathlib import Path
import zipfile
import pandas as pd

from training.datasets import Query, RetrievalData


def _read_csv_from_source(source: Path, filename: str):
    if source.is_dir():
        target = source / filename
        if not target.is_file():
            return None
        return pd.read_csv(target)

    if source.is_file() and source.suffix == ".zip":
        with zipfile.ZipFile(source) as zf:
            names = set(zf.namelist())
            if filename in names:
                return pd.read_csv(io.BytesIO(zf.read(filename)))
            # Support outer cirr-public-data.zip containing public-inputs.zip
            for inner in ("public-inputs.zip", "train-data.zip"):
                if inner in names:
                    with zipfile.ZipFile(io.BytesIO(zf.read(inner))) as izf:
                        if filename in izf.namelist():
                            return pd.read_csv(io.BytesIO(izf.read(filename)))
    return None


def load_cirr_public(source_path, image_root, split="val"):
    """Load queries.csv + images.csv (+ optional gt.csv) from dir or zip."""
    source = Path(source_path)
    img_root = Path(image_root)

    q_df = _read_csv_from_source(source, "queries.csv")
    i_df = _read_csv_from_source(source, "images.csv")
    if q_df is None or i_df is None:
        raise FileNotFoundError(f"Could not find queries.csv and images.csv in {source}")

    gt_df = _read_csv_from_source(source, "gt.csv")
    gt_map = {}
    if gt_df is not None:
        for row in gt_df.to_dict("records"):
            gt_map.setdefault(str(row["query_index"]), []).append(str(row["retrieved_image_id"]))

    gallery = {
        str(row["image_id"]): (img_root / str(row["location"])).resolve()
        for row in i_df.to_dict("records")
    }

    queries = []
    for row in q_df.to_dict("records"):
        qid = str(row["input_id"])
        refs = [str(row["reference_image_id"])]
        ref2 = row.get("reference_image_id_2")
        if ref2 is not None and str(ref2) not in {"", "nan", "None"}:
            refs.append(str(ref2))
        queries.append(
            Query(
                query_id=qid,
                reference_ids=tuple(refs),
                instruction=str(row["instruction"]),
                positive_ids=tuple(gt_map.get(qid, ())),
                group="cirr_public",
            )
        )

    return RetrievalData(queries=queries, gallery=gallery, split=split, protocol="cirr_public")

"""Dataset schema and loaders for CIRR (train/val) and PinPoint (eval-only)."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Query:
    query_id: str
    reference_ids: tuple[str, ...]
    instruction: str
    positive_ids: tuple[str, ...] = ()
    subset_ids: tuple[str, ...] = ()
    negative_ids: tuple[str, ...] = ()
    group: str = "default"


@dataclass
class RetrievalData:
    queries: list[Query]
    gallery: dict[str, Path]
    split: str
    protocol: str = "custom"

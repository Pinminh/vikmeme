"""ViHarMe loading, label maps, and the grouping of rare harm types."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

LABELS = ("harmless", "harmful")

# 11 annotated types (plus the typo 'religous-offense' and the out-of-taxonomy 'others' that
# appear in the data) are merged into 5 groups. Most raw types have only 1-5 examples.
TYPE_GROUP_OF = {
    "general-offense": "general-offense",
    "others": "general-offense",
    "sexual": "sexual",
    "violence": "violence-selfharm",
    "self-harm": "violence-selfharm",
    "propaganda": "propaganda",
    "racism": "discrimination",
    "sexist": "discrimination",
    "ableism": "discrimination",
    "regionalism": "discrimination",
    "body-shaming": "discrimination",
    "religous-offense": "discrimination",
    "religious-offense": "discrimination",
}
TYPE_GROUPS = ("general-offense", "sexual", "violence-selfharm", "propaganda", "discrimination")
TARGETS = ("individual", "organization", "community", "local", "society")

IGNORE = -100  # label index for "no type/target" (harmless memes); ignored by the loss


def load_split(data_dir: str | Path, split: str) -> list[dict]:
    path = Path(data_dir) / f"{split}.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ocr_text(sample: dict) -> str:
    """OCR lines joined with newlines. An empty OCR result becomes an empty string."""
    text = sample.get("text") or []
    if isinstance(text, str):
        return text
    return "\n".join(t for t in text if t)


def binary_label(sample: dict) -> int:
    return LABELS.index(sample["label"])


def type_label(sample: dict) -> int:
    if sample["label"] != "harmful" or not sample.get("type"):
        return IGNORE
    raw = sample["type"]
    group = TYPE_GROUP_OF.get(raw)
    if group is None:
        warnings.warn(f"Unknown harm type '{raw}' for {sample['image']}; mapped to general-offense")
        group = "general-offense"
    return TYPE_GROUPS.index(group)


def target_label(sample: dict) -> int:
    if sample["label"] != "harmful" or not sample.get("target"):
        return IGNORE
    raw = sample["target"]
    if raw not in TARGETS:
        warnings.warn(f"Unknown target '{raw}' for {sample['image']}; ignored")
        return IGNORE
    return TARGETS.index(raw)


def subsample(samples: list[dict], n: int | None) -> list[dict]:
    """Deterministic, class-balanced subset for smoke tests (first n/2 of each class)."""
    if n is None or n >= len(samples):
        return samples
    harmful = [s for s in samples if s["label"] == "harmful"][: n // 2]
    harmless = [s for s in samples if s["label"] != "harmful"][: n - len(harmful)]
    keep = {s["image"] for s in harmful + harmless}
    return [s for s in samples if s["image"] in keep]  # keep original order


def load_all(data_dir: str | Path, max_per_split: int | None = None) -> dict[str, list[dict]]:
    return {split: subsample(load_split(data_dir, split), max_per_split) for split in ("train", "dev", "test")}

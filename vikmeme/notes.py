"""Post-processing of VLM outputs: robust JSON parsing and a verdict filter for notes."""
from __future__ import annotations

import json
import re

# Sentences that judge the meme itself are removed, to avoid leaking a label-like signal.
# Descriptive knowledge ("this word is a slur for ...") is kept on purpose: that is knowledge.
VERDICT_PATTERNS = [
    r"độc hại", r"vô hại", r"gây hại", r"\bharmful\b", r"\bharmless\b",
    r"không phù hợp", r"vi phạm (tiêu chuẩn|chuẩn mực)", r"nên (bị )?(gỡ|xoá|xóa|kiểm duyệt)",
]
_VERDICT_RE = re.compile("|".join(VERDICT_PATTERNS), flags=re.IGNORECASE)
_SENT_SPLIT = re.compile(r"(?<=[.!?\n])\s+")
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def sanitize_note(text: str) -> tuple[str, int]:
    """Return (clean_note, number_of_removed_sentences)."""
    text = _THINK_RE.sub("", text or "").strip()
    sents = [s for s in _SENT_SPLIT.split(text) if s.strip()]
    kept = [s for s in sents if not _VERDICT_RE.search(s)]
    clean = " ".join(s.strip() for s in kept).strip()
    return (clean or "Không có bối cảnh đặc biệt."), len(sents) - len(kept)


def parse_entities(text: str) -> dict:
    """Parse the entity-extraction JSON. Tolerates code fences and surrounding chatter."""
    text = _THINK_RE.sub("", text or "")
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    obj = {}
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = {}
    ents = obj.get("entities") if isinstance(obj, dict) else None
    qs = obj.get("search_queries") if isinstance(obj, dict) else None
    ents = [e for e in (ents or []) if isinstance(e, dict) and isinstance(e.get("name"), str)]
    qs = [q for q in (qs or []) if isinstance(q, str) and q.strip()]
    return {"entities": ents, "search_queries": qs, "parse_ok": bool(m) and bool(obj)}

"""Automatic Vietnamese social-media lexicons (no manual curation).

* Slang map:     mined from ViLexNorm (informal comment -> normalized comment) by token alignment.
                 e.g. "ko" -> "không", "dc" -> "được", "bả" -> "bà ấy".
* Toxic lexicon: toxic spans annotated in ViHOS, plus uni/bi-grams that are strongly
                 over-represented in HATE/OFFENSIVE comments of ViHSD (smoothed log-odds).

Every function here is pure Python, so it can be unit-tested offline.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher

_EDGE_PUNCT = re.compile(r"^[\W_]+|[\W_]+$", flags=re.UNICODE)


def normalize(text: str) -> str:
    """Use NFC because Vietnamese diacritics can be composed or decomposed. Also lowercase."""
    return unicodedata.normalize("NFC", text).lower()


def tokenize(text: str) -> list[str]:
    """Split on whitespace and strip punctuation from token edges. Keep inner punctuation."""
    toks = []
    for raw in normalize(text).split():
        tok = _EDGE_PUNCT.sub("", raw)
        if tok:
            toks.append(tok)
    return toks


# ----------------------------------------------------------------------------- slang
def build_slang_map(
    pairs: list[tuple[str, str]],
    min_count: int = 2,
    max_src_len: int = 3,
    min_share: float = 0.5,
    min_precision: float = 0.5,
) -> dict[str, dict]:
    """Align (informal, normalized) token sequences and keep frequent replacements.

    `min_precision` keeps only tokens that are normalised at least that often relative to how often
    they are left unchanged. This drops diacritic restorations of real words: "nay" is usually the
    word "nay" and only sometimes a typo for "này".

    Returns {slang: {"standard": str, "count": int, "precision": float}}.
    """
    counts: dict[str, Counter] = defaultdict(Counter)
    kept_unchanged: Counter = Counter()
    for orig, norm in pairs:
        a, b = tokenize(orig), tokenize(norm)
        if not a or not b:
            continue
        sm = SequenceMatcher(a=a, b=b, autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal":
                kept_unchanged.update(a[i1:i2])
                continue
            if op != "replace":
                continue
            src, dst = a[i1:i2], b[j1:j2]
            # Adjacent replacements are merged into one opcode ("t ko bik" -> "tôi không biết").
            # When the lengths match, split them into 1:1 token pairs.
            if len(src) == len(dst):
                candidates = [([x], [y]) for x, y in zip(src, dst)]
            else:
                candidates = [(src, dst)]
            for s_toks, d_toks in candidates:
                if not (1 <= len(s_toks) <= max_src_len and 1 <= len(d_toks) <= 2 * max_src_len):
                    continue
                src_s, dst_s = " ".join(s_toks), " ".join(d_toks)
                if src_s.isdigit():          # "2" -> "hai" is not slang knowledge
                    continue
                counts[src_s][dst_s] += 1

    out = {}
    for src, c in counts.items():
        total = sum(c.values())
        dst, n = c.most_common(1)[0]
        precision = total / (total + kept_unchanged.get(src, 0))   # multi-token keys: never "kept"
        if n >= min_count and n / total >= min_share and precision >= min_precision:
            out[src] = {"standard": dst, "count": n, "precision": round(precision, 3)}
    return out


# ----------------------------------------------------------------------------- toxic
def spans_from_indices(text: str, indices: list[int]) -> list[str]:
    """ViHOS stores toxic spans as a flat list of character indices. Group consecutive runs."""
    if not indices:
        return []
    idx = sorted(set(i for i in indices if 0 <= i < len(text)))
    spans, start, prev = [], None, None
    for i in idx:
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            spans.append(text[start : prev + 1])
            start = prev = i
    if start is not None:
        spans.append(text[start : prev + 1])
    return spans


def build_toxic_lexicon(
    vihos_rows: list[tuple[str, list[int]]],
    vihsd_rows: list[tuple[str, int]],
    vihos_min_count: int = 3,
    vihos_min_precision: float = 0.5,
    crosscheck_min_count: int = 20,
    crosscheck_min_toxic_share: float = 0.35,
    vihsd_min_toxic_count: int = 8,
    vihsd_min_toxic_share: float = 0.6,
    min_chars: int = 2,
    max_span_tokens: int = 4,
    max_terms: int = 3000,
) -> dict[str, dict]:
    """Return {term: {"sources": [...], "vihos_count", "vihos_precision", "vihsd_toxic_share"}}.

    A ViHOS span term is kept only if all of the following hold:
      * it is annotated as toxic at least `vihos_min_count` times;
      * it is *mostly* used inside toxic spans (`vihos_min_precision`), which drops common words that
        happen to fall inside spans ("cho", "lại", "con");
      * it passes a ViHSD cross-check: when ViHSD has at least `crosscheck_min_count` comments with the
        term, at least `crosscheck_min_toxic_share` of them must be HATE/OFFENSIVE (about 2x ViHSD's base
        rate of ~17%). This drops informal pronouns ("mày", "tao", "nó") that are ubiquitous in memes.
    ViHSD alone adds uni/bi-grams that are strongly over-represented in toxic comments.
    vihsd_rows labels follow ViHSD: 0 = CLEAN, 1 = OFFENSIVE, 2 = HATE.
    """
    # ViHSD document frequencies (uni/bi-grams) in toxic vs clean comments.
    tox, clean = Counter(), Counter()
    for text, label in vihsd_rows:
        toks = tokenize(text)
        grams = set(toks) | {" ".join(toks[i : i + 2]) for i in range(len(toks) - 1)}
        (tox if label in (1, 2) else clean).update(grams)

    def vihsd_share(term):
        t, c = tox.get(term, 0), clean.get(term, 0)
        return (t / (t + c) if t + c else None), t + c

    def plausible(term):
        return len(term.replace(" ", "")) >= min_chars and not term.isdigit()

    lex: dict[str, dict] = {}

    # ViHOS: human-annotated toxic spans.
    span_counts: Counter = Counter()
    for text, indices in vihos_rows:
        for span in spans_from_indices(text, indices):
            toks = tokenize(span)
            if 1 <= len(toks) <= max_span_tokens:
                span_counts[" ".join(toks)] += 1
    # How often each candidate term occurs anywhere in ViHOS (inside a toxic span or not).
    max_n = max((len(t.split()) for t in span_counts), default=1)
    occ: Counter = Counter()
    for text, _ in vihos_rows:
        toks = tokenize(text)
        for n in range(1, max_n + 1):
            for i in range(len(toks) - n + 1):
                g = " ".join(toks[i : i + n])
                if g in span_counts:
                    occ[g] += 1
    for term, n in span_counts.items():
        precision = n / max(occ.get(term, 0), n)
        if n < vihos_min_count or precision < vihos_min_precision or not plausible(term):
            continue
        share, support = vihsd_share(term)
        if support >= crosscheck_min_count and share < crosscheck_min_toxic_share:
            continue
        lex[term] = {"sources": ["ViHOS"], "vihos_count": n, "vihos_precision": round(precision, 3),
                     "vihsd_toxic_share": round(share, 3) if share is not None else None}

    # ViHSD: n-grams over-represented in toxic comments (smoothed log-odds vs clean).
    n_tox, n_clean = max(sum(tox.values()), 1), max(sum(clean.values()), 1)
    scored = []
    for term, t in tox.items():
        c = clean.get(term, 0)
        share = t / (t + c)
        if t < vihsd_min_toxic_count or share < vihsd_min_toxic_share or not plausible(term):
            continue
        log_odds = math.log((t + 0.5) / n_tox) - math.log((c + 0.5) / n_clean)
        scored.append((log_odds, term, share))
    scored.sort(reverse=True)
    for log_odds, term, share in scored[:max_terms]:
        if term in lex:
            lex[term]["sources"].append("ViHSD")
            lex[term]["vihsd_toxic_share"] = round(share, 3)
        else:
            lex[term] = {"sources": ["ViHSD"], "vihos_count": 0, "vihos_precision": None,
                         "vihsd_toxic_share": round(share, 3)}
    return lex


# ----------------------------------------------------------------------------- matching
def match_terms(text: str, lexicon: dict, max_n: int = 4) -> list[str]:
    """Return the lexicon entries that occur in `text` as whole token n-grams.

    Longer matches come first, and duplicates are dropped.
    """
    toks = tokenize(text)
    found, seen = [], set()
    for n in range(min(max_n, len(toks)), 0, -1):
        for i in range(len(toks) - n + 1):
            gram = " ".join(toks[i : i + n])
            if gram in lexicon and gram not in seen:
                seen.add(gram)
                found.append(gram)
    return found

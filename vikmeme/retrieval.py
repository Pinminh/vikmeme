"""External knowledge retrieval: Vietnamese Wikipedia and Serper (Google) web search.

Every response is cached on disk, keyed by the query, so re-running a stage never pays twice.
Delete the cache folder to force fresh results.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .lexicon import match_terms


def user_agent() -> str:
    """Wikimedia asks bots to include contact info. Set VIKMEME_CONTACT in .env (URL or e-mail)."""
    contact = os.environ.get("VIKMEME_CONTACT", "").strip()
    return "vikmeme-research/0.1 (academic research on harmful meme detection" + (f"; {contact})" if contact else ")")


class _Cached:
    def __init__(self, cache_dir: str | Path, namespace: str):
        self.dir = Path(cache_dir) / namespace
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / (hashlib.sha1(key.encode("utf-8")).hexdigest() + ".json")

    def get(self, key: str):
        p = self._path(key)
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def put(self, key: str, value) -> None:
        # Atomic write (temp file + rename): safe when several threads fetch the same key.
        p = self._path(key)
        tmp = p.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)


class _Throttle:
    """At most one request per `interval` seconds per client, shared safely across threads."""

    def __init__(self, interval: float):
        self.interval, self.next_slot = interval, 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.interval
        if slot > now:
            time.sleep(slot - now)


RETRIES = {"n": 0}            # rate-limit/server-error retries so far (printed in progress lines)
_RETRY_LOCK = threading.Lock()


def _request_with_retry(fn, retries: int = 5, backoff: float = 2.0, throttle: _Throttle | None = None):
    """Retry on 429/5xx and network errors with exponential backoff, honouring Retry-After."""
    for attempt in range(retries):
        if throttle is not None:
            throttle.wait()
        try:
            r = fn()
            if r.status_code == 429 or r.status_code >= 500:
                retry_after = r.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else backoff * 2 ** attempt
                if attempt == retries - 1:
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                with _RETRY_LOCK:
                    RETRIES["n"] += 1
                time.sleep(min(delay, 30))
                continue
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(backoff * 2 ** attempt)


def wiki_names(entities: dict, max_wiki: int) -> list[str]:
    """The entity names worth a Wikipedia lookup: named people, places, organisations and events."""
    names = [e["name"].strip() for e in entities.get("entities", [])
             if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"].strip()
             and e.get("kind") in ("person", "place", "organization", "event")]
    return names[:max_wiki]


def _title_variants(name: str) -> list[str]:
    """The name as given, plus a Title-Cased variant (the VLM sometimes writes names in lower case)."""
    titled = " ".join(w[:1].upper() + w[1:] for w in name.split())
    return [name] if titled == name else [name, titled]


class WikiClient:
    """Vietnamese Wikipedia: the lead section of the page whose TITLE matches an entity name.

    Lookups are by exact title, following Wikipedia's own redirects (so aliases such as
    "Sơn Tùng" reach "Sơn Tùng M-TP"). Disambiguation pages are skipped. `prefetch` sends 20 names
    per request, so a whole run needs only a few dozen requests. Full-text search is NOT used:
    Wikimedia rate-limits it heavily (HTTP 429), which made retrieval take a very long time.
    """

    API = "https://vi.wikipedia.org/w/api.php"
    BATCH = 20  # the API returns at most 20 intro extracts per request

    def __init__(self, cache_dir: str | Path, max_chars: int = 400, min_interval: float = 0.2):
        self.cache = _Cached(cache_dir, "wiki3")
        self.max_chars = max_chars
        self.throttle = _Throttle(min_interval)
        self.s = requests.Session()
        self.s.headers["User-Agent"] = user_agent()
        self.n_failed = 0
        self.n_requests = 0
        self._lock = threading.Lock()

    def _fetch(self, titles: list[str]) -> dict[str, dict | None]:
        """Requested title -> page (None if missing). Raises on network failure."""
        res = _request_with_retry(lambda: self.s.get(self.API, params={
            "action": "query", "titles": "|".join(titles), "prop": "extracts|pageprops",
            "ppprop": "disambiguation", "exintro": 1, "explaintext": 1, "exlimit": self.BATCH,
            "redirects": 1, "format": "json", "formatversion": 2}, timeout=30), throttle=self.throttle)
        with self._lock:
            self.n_requests += 1
        q = res.get("query", {})
        alias = {m["from"]: m["to"] for m in q.get("normalized", []) + q.get("redirects", [])}
        pages = {p.get("title"): p for p in q.get("pages", [])}
        out = {}
        for t in titles:
            cur = t
            for _ in range(4):  # normalisation, then up to a few redirect hops
                cur = alias.get(cur, cur)
            p = pages.get(cur)
            ok = (p is not None and not p.get("missing") and not p.get("invalid")
                  and "disambiguation" not in (p.get("pageprops") or {}) and (p.get("extract") or "").strip())
            out[t] = p if ok else None
        return out

    def prefetch(self, names) -> None:
        """Look up every not-yet-cached name, in batches. Failed batches are not cached (retried next run)."""
        todo = []
        seen = set()
        for n in names:
            key = n.strip().lower()
            if key and key not in seen and self.cache.get(key) is None:
                seen.add(key)
                todo.append(n.strip())
        variants = {n: _title_variants(n) for n in todo}
        titles = sorted({t for v in variants.values() for t in v})
        found: dict[str, dict | None] = {}
        for i in range(0, len(titles), self.BATCH):
            chunk = titles[i:i + self.BATCH]
            try:
                found.update(self._fetch(chunk))
            except Exception as e:  # network trouble must not kill the whole stage
                with self._lock:
                    self.n_failed += len(chunk)
                print(f"[wiki] batch of {len(chunk)} titles failed: {type(e).__name__}")
        for n, vs in variants.items():
            if any(t not in found for t in vs):
                continue  # a batch failed: leave uncached
            page = next((found[t] for t in vs if found[t] is not None), None)
            out = {} if page is None else {"title": page["title"],
                                           "extract": page["extract"].strip()[: self.max_chars]}
            self.cache.put(n.lower(), out)

    def lookup(self, name: str) -> dict | None:
        key = name.strip().lower()
        cached = self.cache.get(key)
        if cached is None:
            self.prefetch([name])
            cached = self.cache.get(key)
        return cached or None  # {} = cached miss; None = lookup failed


class SerperClient:
    """Google results through serper.dev, localised to Vietnam (gl=vn, hl=vi)."""

    URL = "https://google.serper.dev/search"

    def __init__(self, api_key: str, cache_dir: str | Path, num: int = 3, max_chars: int = 300):
        if not api_key:
            raise ValueError("SERPER_API_KEY is empty. Put it in your .env file (see README).")
        self.cache = _Cached(cache_dir, "serper")
        self.num, self.max_chars = num, max_chars
        self.s = requests.Session()
        self.s.headers.update({"X-API-KEY": api_key, "Content-Type": "application/json"})
        self.throttle = _Throttle(0.1)
        self.n_calls = 0
        self.n_failed = 0
        self._lock = threading.Lock()

    def search(self, query: str) -> list[dict]:
        key = f"{query.strip().lower()}|{self.num}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        try:
            res = _request_with_retry(lambda: self.s.post(self.URL, json={
                "q": query, "gl": "vn", "hl": "vi", "num": self.num}, timeout=20), throttle=self.throttle)
            with self._lock:
                self.n_calls += 1
        except Exception as e:  # the message never contains the API key (it is only in a header)
            with self._lock:
                self.n_failed += 1
            print(f"[serper] search failed for {query!r}: {type(e).__name__}")
            return []
        out = []
        kg = res.get("knowledgeGraph") or {}
        if kg.get("description"):
            out.append({"title": kg.get("title", ""), "snippet": kg["description"][: self.max_chars]})
        for item in (res.get("organic") or [])[: self.num]:
            out.append({"title": item.get("title", ""), "snippet": (item.get("snippet") or "")[: self.max_chars]})
        self.cache.put(key, out)
        return out


# ----------------------------------------------------------------------------- evidence
def gather_evidence(
    ocr: str,
    entities: dict,
    slang_map: dict,
    toxic_lex: dict,
    wiki: WikiClient | None,
    serper: SerperClient | None,
    max_wiki: int,
    max_queries: int,
) -> dict:
    """Collect every evidence source for one meme. `entities` is the VLM's extraction output."""
    slang = [{"term": t, "standard": slang_map[t]["standard"]} for t in match_terms(ocr, slang_map)][:10]
    toxic = match_terms(ocr, toxic_lex)[:10]

    wiki_hits = []
    if wiki is not None:
        for name in wiki_names(entities, max_wiki):
            hit = wiki.lookup(name)
            if hit and hit["extract"]:
                wiki_hits.append({"entity": name, **hit})

    web_hits = []
    if serper is not None:
        for q in entities.get("search_queries", [])[:max_queries]:
            if isinstance(q, str) and q.strip():
                web_hits.append({"query": q, "results": serper.search(q)})

    return {"slang": slang, "toxic": toxic, "wiki": wiki_hits, "web": web_hits}


def format_evidence(ev: dict, sources: tuple[str, ...]) -> str:
    """Render evidence as a compact Vietnamese text block. Disabled sources are left out."""
    parts = []
    if "slang" in sources and ev.get("slang"):
        parts.append("Tiếng lóng/teencode (từ điển ViLexNorm): " +
                     "; ".join(f"\"{s['term']}\" = \"{s['standard']}\"" for s in ev["slang"]))
    if "toxic" in sources and ev.get("toxic"):
        parts.append("Từ ngữ thường xuất hiện trong bình luận tiêu cực (ViHOS/ViHSD): " +
                     ", ".join(f"\"{t}\"" for t in ev["toxic"]))
    if "wiki" in sources and ev.get("wiki"):
        for w in ev["wiki"]:
            parts.append(f"Wikipedia - {w['title']}: {w['extract']}")
    if "web" in sources and ev.get("web"):
        for q in ev["web"]:
            snippets = " | ".join(f"{r['title']}: {r['snippet']}" for r in q["results"][:3])
            if snippets:
                parts.append(f"Tìm kiếm \"{q['query']}\": {snippets}")
    return "\n".join(parts)


def gather_evidence_parallel(items, slang_map, toxic_lex, wiki, serper, max_wiki, max_queries,
                             workers: int = 8, progress_every: int = 50, on_progress=None) -> list[dict]:
    """Run `gather_evidence` for many memes concurrently. `items` is a list of (ocr, entities).

    The output order equals the input order. The per-client throttles keep the overall request
    rate polite.
    """
    results: list = [None] * len(items)
    done = 0

    def work(k):
        ocr, ents = items[k]
        return k, gather_evidence(ocr, ents, slang_map, toxic_lex, wiki, serper, max_wiki, max_queries)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, ev in ex.map(work, range(len(items))):
            results[k] = ev
            done += 1
            if on_progress and done % progress_every == 0:
                on_progress(done)
    return results

"""External knowledge retrieval: Vietnamese Wikipedia and Serper (Google) web search.

Every response is cached on disk, keyed by the query, so re-running a stage never pays twice.
Delete the cache folder to force fresh results.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from urllib.parse import quote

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
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def put(self, key: str, value) -> None:
        self._path(key).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class _Throttle:
    """At most one request per `interval` seconds (per client)."""

    def __init__(self, interval: float):
        self.interval, self.last = interval, 0.0

    def wait(self) -> None:
        dt = time.monotonic() - self.last
        if dt < self.interval:
            time.sleep(self.interval - dt)
        self.last = time.monotonic()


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
                time.sleep(min(delay, 60))
                continue
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(backoff * 2 ** attempt)


class WikiClient:
    """Vietnamese Wikipedia: takes the best search hit for a name and returns its lead summary."""

    API = "https://vi.wikipedia.org/w/api.php"
    SUMMARY = "https://vi.wikipedia.org/api/rest_v1/page/summary/{}"

    def __init__(self, cache_dir: str | Path, max_chars: int = 400, min_interval: float = 1.0):
        self.cache = _Cached(cache_dir, "wiki")
        self.max_chars = max_chars
        self.throttle = _Throttle(min_interval)
        self.s = requests.Session()
        self.s.headers["User-Agent"] = user_agent()
        self.n_failed = 0

    def lookup(self, name: str) -> dict | None:
        key = name.strip().lower()
        cached = self.cache.get(key)
        if cached is not None:
            return cached or None  # {} = cached miss
        try:
            res = _request_with_retry(lambda: self.s.get(self.API, params={
                "action": "query", "list": "search", "srsearch": name, "srlimit": 1,
                "format": "json", "utf8": 1}, timeout=15), throttle=self.throttle)
            hits = res.get("query", {}).get("search", [])
            if not hits:
                self.cache.put(key, {})
                return None
            title = hits[0]["title"]
            summ = _request_with_retry(lambda: self.s.get(
                self.SUMMARY.format(quote(title.replace(" ", "_"), safe="")), timeout=15),
                throttle=self.throttle)
            out = {"title": title, "extract": (summ.get("extract") or "")[: self.max_chars]}
        except Exception as e:  # network trouble must not kill the whole stage (failures are not cached)
            self.n_failed += 1
            print(f"[wiki] lookup failed for {name!r}: {e}")
            return None
        self.cache.put(key, out)
        return out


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
        self.throttle = _Throttle(0.2)
        self.n_calls = 0
        self.n_failed = 0

    def search(self, query: str) -> list[dict]:
        key = f"{query.strip().lower()}|{self.num}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        try:
            res = _request_with_retry(lambda: self.s.post(self.URL, json={
                "q": query, "gl": "vn", "hl": "vi", "num": self.num}, timeout=20), throttle=self.throttle)
            self.n_calls += 1
        except Exception as e:  # the message never contains the API key (it is only in a header)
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
        names = [e["name"] for e in entities.get("entities", [])
                 if e.get("name") and e.get("kind") in ("person", "place", "organization", "event")]
        for name in names[:max_wiki]:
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

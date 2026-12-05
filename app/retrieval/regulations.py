"""State-regulation lookup: local regulation corpus first; if the state has no
local regulation text, a controlled Tavily search restricted to allowlisted
official domains. Web results are never authoritative on their own: they carry
full provenance (URL, domain, retrieval time, jurisdiction, excerpt) and are
marked as web evidence so the validator and the adjuster can see it."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from app.schemas.state import RetrievedChunk

logger = logging.getLogger(__name__)

ALLOWLIST: dict[str, tuple[str, ...]] = {
    "TX": ("tdi.texas.gov", "statutes.capitol.texas.gov", "tcss.legis.texas.gov", "capitol.texas.gov",
           "texreg.sos.state.tx.us", "sos.state.tx.us"),
    "CA": ("insurance.ca.gov", "govt.westlaw.com", "leginfo.legislature.ca.gov", "oal.ca.gov"),
    "FL": ("flsenate.gov", "leg.state.fl.us", "floir.com", "myfloridacfo.com", "flrules.org"),
}

REGULATION_QUERY = {
    "TX": "Texas Insurance Code 542 prompt payment of claims acknowledge accept reject deadlines",
    "CA": "California 10 CCR 2695.7 standards prompt fair equitable settlements accept or deny claim 40 days",
    "FL": "Florida statute 626.9541 626.9743 motor vehicle claim settlement practices",
}


def domain_allowed(url: str, state: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWLIST.get(state, ()))


class TavilyRegulationSearch:
    def __init__(self, api_key: str, cache_path: Path):
        self.api_key = api_key
        self.cache_path = cache_path

    def _cache(self) -> dict:
        if self.cache_path.exists():
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        return {}

    def __call__(self, state: str, query: str, max_results: int = 3) -> tuple[list[RetrievedChunk], bool]:
        """Return (chunks, made_network_call)."""
        key = f"{state}|{query}"
        cache = self._cache()
        if key in cache:
            return [RetrievedChunk(**c) for c in cache[key]], False
        from tavily import TavilyClient

        response = TavilyClient(api_key=self.api_key).search(
            query=query,
            include_domains=list(ALLOWLIST.get(state, ())),
            max_results=max_results,
            search_depth="advanced",
        )
        retrieved_at = datetime.now(timezone.utc).isoformat()
        chunks: list[RetrievedChunk] = []
        for result in response.get("results", []):
            url = result.get("url", "")
            if not domain_allowed(url, state):  # defence in depth: never trust the filter alone
                continue
            content = " ".join(str(result.get("content", "")).split()[:220])
            if not content:
                continue
            domain = urlparse(url).hostname or ""
            digest = hashlib.sha256(f"{url}|{content}".encode()).hexdigest()[:16]
            chunks.append(RetrievedChunk(
                chunk_id=f"web_{state.lower()}:{digest}",
                source_id=f"web_{domain.replace('.', '_')}",
                document=str(result.get("title") or domain)[:200],
                section="Web excerpt (Tavily, allowlisted official domain)",
                text=f"Document: {result.get('title') or domain} | Source: {domain} | Jurisdiction: {state}\n{content}",
                score=float(result.get("score") or 0.0),
                url=url,
                metadata={
                    "doc_type": "web_regulation",
                    "state": state,
                    "domain": domain,
                    "retrieved_at": retrieved_at,
                    "provenance": "tavily",
                    "verification": "allowlisted_domain_not_locally_verified",
                },
            ))
        cache[key] = [c.model_dump() for c in chunks]
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        return chunks, True


def make_regulation_search():
    from app.config import get_settings

    settings = get_settings()
    if not settings.tavily_api_key:
        return None
    return TavilyRegulationSearch(settings.tavily_api_key,
                                  settings.data_dir / "processed" / "web_regulation_cache.json")

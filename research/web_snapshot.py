"""
research/web_snapshot.py
Fast web-grounded market snapshots with source links.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Any
import requests
from loguru import logger


@dataclass
class SourceItem:
    title: str
    snippet: str
    url: str


@dataclass
class ResearchSnapshot:
    query: str
    generated_at: str
    market_quotes: List[Dict[str, Any]]
    highlights: List[SourceItem]

    def to_markdown(self) -> str:
        lines = [
            f"# Research Snapshot: {self.query}",
            "",
            f"Generated: {self.generated_at}",
            "",
        ]

        if self.market_quotes:
            lines.extend([
                "## Market Snapshot",
                "",
                "| Symbol | Price | Change % | Volume | Market Cap |",
                "|---|---:|---:|---:|---:|",
            ])
            for q in self.market_quotes:
                lines.append(
                    f"| {q.get('symbol','?')} | {q.get('price','n/a')} | {q.get('change_pct','n/a')} | "
                    f"{q.get('volume','n/a')} | {q.get('market_cap','n/a')} |"
                )
            lines.append("")

        lines.extend(["## Web-grounded Highlights", ""])
        if not self.highlights:
            lines.append("No web highlights were found for this query.")
        else:
            for idx, item in enumerate(self.highlights, start=1):
                lines.append(f"{idx}. **{item.title}**")
                lines.append(f"   - {item.snippet}")
                lines.append(f"   - Source: {item.url}")
        lines.append("")
        return "\n".join(lines)


class WebResearcher:
    """Collect quick market context + citation-heavy web references."""

    def __init__(self, timeout: int = 10):
        self.timeout = timeout

    def _search_duckduckgo(self, query: str, max_items: int = 5) -> List[SourceItem]:
        url = "https://api.duckduckgo.com/"
        params = {
            "q": query,
            "format": "json",
            "no_redirect": 1,
            "no_html": 1,
            "skip_disambig": 1,
        }
        items: List[SourceItem] = []
        try:
            res = requests.get(url, params=params, timeout=self.timeout)
            res.raise_for_status()
            payload = res.json()

            abstract = payload.get("AbstractText")
            abstract_url = payload.get("AbstractURL")
            heading = payload.get("Heading") or query
            if abstract and abstract_url:
                items.append(SourceItem(title=heading, snippet=abstract, url=abstract_url))

            for topic in payload.get("RelatedTopics", []):
                if "Topics" in topic:
                    for nested in topic.get("Topics", []):
                        text = nested.get("Text")
                        first_url = nested.get("FirstURL")
                        if text and first_url:
                            items.append(SourceItem(title=text.split(" - ")[0], snippet=text, url=first_url))
                else:
                    text = topic.get("Text")
                    first_url = topic.get("FirstURL")
                    if text and first_url:
                        items.append(SourceItem(title=text.split(" - ")[0], snippet=text, url=first_url))

            return items[:max_items]
        except Exception as exc:
            logger.warning(f"DuckDuckGo lookup failed for '{query}': {exc}")
            return []

    def _fetch_yahoo_quotes(self, symbols: List[str]) -> List[Dict[str, Any]]:
        if not symbols:
            return []
        url = "https://query1.finance.yahoo.com/v7/finance/quote"
        params = {"symbols": ",".join(symbols)}

        try:
            res = requests.get(url, params=params, timeout=self.timeout)
            res.raise_for_status()
            results = res.json().get("quoteResponse", {}).get("result", [])
        except Exception as exc:
            logger.warning(f"Yahoo quote fetch failed: {exc}")
            return []

        rows = []
        for r in results:
            rows.append({
                "symbol": r.get("symbol"),
                "price": round(float(r.get("regularMarketPrice", 0.0)), 2),
                "change_pct": round(float(r.get("regularMarketChangePercent", 0.0)), 2),
                "volume": int(r.get("regularMarketVolume", 0) or 0),
                "market_cap": int(r.get("marketCap", 0) or 0),
            })
        return rows

    def build_snapshot(self, query: str, symbols: List[str]) -> ResearchSnapshot:
        highlights = self._search_duckduckgo(query=query, max_items=7)
        quotes = self._fetch_yahoo_quotes(symbols)
        return ResearchSnapshot(
            query=query,
            generated_at=datetime.utcnow().isoformat() + "Z",
            market_quotes=quotes,
            highlights=highlights,
        )

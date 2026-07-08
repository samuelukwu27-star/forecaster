"""Shared AskNews and Tavily research helpers used by forecasting bots."""

from __future__ import annotations

import logging
import os
import textwrap
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

try:
    from tavily import TavilyClient

    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False

try:
    from asknews_sdk import AskNewsSDK

    ASKNEWS_SDK_AVAILABLE = True
except ImportError:
    ASKNEWS_SDK_AVAILABLE = False
    import requests  # type: ignore


def resolve_asknews_client_secret() -> Optional[str]:
    """Accept both ASKNEWS_CLIENT_SECRET and ASKNEWS_SECRET secret names."""
    return os.getenv("ASKNEWS_CLIENT_SECRET") or os.getenv("ASKNEWS_SECRET")


def asknews_enabled() -> bool:
    client_id = os.getenv("ASKNEWS_CLIENT_ID")
    client_secret = resolve_asknews_client_secret()
    api_key = os.getenv("ASKNEWS_API_KEY")
    return bool((client_id and client_secret) or api_key)


def asknews_auth_mode() -> str:
    client_id = os.getenv("ASKNEWS_CLIENT_ID")
    client_secret = resolve_asknews_client_secret()
    api_key = os.getenv("ASKNEWS_API_KEY")
    if client_id and client_secret and api_key:
        return "oauth"
    if client_id and client_secret:
        return "oauth"
    if api_key:
        return "api_key"
    return "disabled"


_asknews_client: Any = None


def _get_asknews_client() -> Any:
    global _asknews_client
    if _asknews_client is not None:
        return _asknews_client
    if not asknews_enabled():
        return None

    client_id = os.getenv("ASKNEWS_CLIENT_ID")
    client_secret = resolve_asknews_client_secret()
    api_key = os.getenv("ASKNEWS_API_KEY")

    if client_id and client_secret and api_key:
        logger.info("AskNews: OAuth and API key both set; using OAuth credentials.")

    if ASKNEWS_SDK_AVAILABLE:
        if client_id and client_secret:
            _asknews_client = AskNewsSDK(
                client_id=client_id,
                client_secret=client_secret,
                scopes=["news"],
            )
        else:
            _asknews_client = AskNewsSDK(api_key=api_key, scopes=["news"])
        logger.info(f"AskNews SDK client ready (auth={asknews_auth_mode()})")
        return _asknews_client

    if client_id and client_secret:
        auth_url = "https://api.asknews.app/v1/oauth/token"
        data = {
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
            "scope": "news",
        }
        try:
            resp = requests.post(auth_url, data=data, timeout=10)
            resp.raise_for_status()
            _asknews_client = {"token": resp.json()["access_token"], "auth": "oauth"}
            logger.info("AskNews HTTP client ready (auth=oauth)")
            return _asknews_client
        except Exception as exc:
            logger.error(f"AskNews OAuth error: {exc}")
            return None

    if api_key:
        _asknews_client = {"token": api_key, "auth": "api_key"}
        logger.info("AskNews HTTP client ready (auth=api_key)")
        return _asknews_client

    return None


def sync_asknews_search(query: str, max_articles: int = 5) -> List[Any]:
    client = _get_asknews_client()
    if client is None:
        return []

    if ASKNEWS_SDK_AVAILABLE:
        try:
            response = client.news.search_news(
                query=query,
                n_articles=max_articles,
                return_type="both",
                method="kw",
                strategy="latest news",
            )
            if hasattr(response, "as_dicts") and response.as_dicts:
                return list(response.as_dicts)
            if hasattr(response, "news"):
                return response.news
            data = getattr(response, "data", response if isinstance(response, dict) else {})
            return data.get("news", []) if isinstance(data, dict) else []
        except TypeError:
            # Older asknews-sdk signatures may not accept strategy=...
            try:
                response = client.news.search_news(
                    query=query,
                    n_articles=max_articles,
                    return_type="both",
                    method="kw",
                )
                if hasattr(response, "as_dicts") and response.as_dicts:
                    return list(response.as_dicts)
            except Exception as exc:
                logger.error(f"AskNews SDK search error: {exc}")
                return []
        except Exception as exc:
            logger.error(f"AskNews SDK search error: {exc}")
            return []

    headers = {"Authorization": f"Bearer {client['token']}"}
    params = {
        "query": query,
        "n_articles": max_articles,
        "return_type": "both",
        "method": "kw",
    }
    try:
        resp = requests.get(
            "https://api.asknews.app/v1/news/search",
            headers=headers,
            params=params,
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data", payload)
        if isinstance(data, dict):
            return data.get("as_dicts") or data.get("news") or []
        return []
    except Exception as exc:
        logger.error(f"AskNews HTTP search error: {exc}")
        return []


def format_asknews_stories(stories: List[Any], max_stories: int = 5) -> str:
    if not stories:
        return "[AskNews: No recent stories found]"
    snippets: List[str] = []
    for i, story in enumerate(stories[:max_stories]):
        if isinstance(story, dict):
            title = story.get("eng_title") or story.get("title", "Untitled")
            text = (story.get("summary") or story.get("text") or "")[:700]
        else:
            title = getattr(story, "eng_title", None) or getattr(story, "title", "Untitled")
            text = (getattr(story, "summary", None) or getattr(story, "text", "") or "")[:700]
        snippets.append(f"[A{i + 1}] {title}: {textwrap.shorten(text, width=260, placeholder='…')}")
    return "\n".join(snippets)


def tavily_configured() -> bool:
    return TAVILY_AVAILABLE and bool(os.getenv("TAVILY_API_KEY"))


def _get_tavily_client() -> "TavilyClient":
    if not TAVILY_AVAILABLE:
        raise RuntimeError("Tavily is not installed. pip install tavily-python")
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is required.")
    return TavilyClient(api_key=api_key)


def sync_tavily_search(query: str, max_results: int = 5) -> List[str]:
    client = _get_tavily_client()
    try:
        response = client.search(
            query=query,
            search_depth="advanced",
            include_answer=False,
            max_results=max_results,
            include_raw_content=False,
        )
        results = response.get("results", [])
        snippets: List[str] = []
        for i, res in enumerate(results[:max_results]):
            title = res.get("title", "Untitled")
            content = (res.get("content", "") or "")[:600]
            url = res.get("url", "")
            snippet = (
                f"[T{i + 1}] {title}: {textwrap.shorten(content, width=260, placeholder='…')}"
                + (f" ({url})" if url else "")
            )
            snippets.append(snippet)
        return snippets
    except Exception as exc:
        logger.error(f"Tavily search error: {exc}")
        return []


def build_plain_research_query(question: str, background: str = "", max_chars: int = 397) -> str:
    """Trim and combine question text + background for search APIs."""
    q = (question or "").strip()
    bg = (background or "").strip()
    if len(q) <= max_chars:
        if not bg:
            return q
        candidate = f"{q} — {bg}"
        if len(candidate) <= max_chars:
            return candidate
        space_for_bg = max_chars - len(q) - 3
        if space_for_bg > 10:
            return f"{q} — {textwrap.shorten(bg, width=space_for_bg, placeholder='…')}"
        return q
    return textwrap.shorten(q, width=max_chars, placeholder="…")


def gather_research_sections(query: str) -> str:
    """Run AskNews + Tavily and return a combined research report."""
    sections: List[str] = []

    if asknews_enabled():
        try:
            stories = sync_asknews_search(query)
            sections.append(f"--- ASKNEWS ---\n{format_asknews_stories(stories)}")
        except Exception as exc:
            sections.append(f"--- ASKNEWS ---\n[AskNews error: {exc}]")
    else:
        sections.append("--- ASKNEWS ---\n[AskNews disabled: set ASKNEWS_CLIENT_ID + ASKNEWS_CLIENT_SECRET/ASKNEWS_SECRET, or ASKNEWS_API_KEY]")

    if tavily_configured():
        try:
            snippets = sync_tavily_search(query)
            tavily_text = "\n".join(snippets) if snippets else "[Tavily: No results found]"
            sections.append(f"--- TAVILY ---\n{tavily_text}")
        except Exception as exc:
            sections.append(f"--- TAVILY ---\n[Tavily error: {exc}]")
    else:
        sections.append("--- TAVILY ---\n[Tavily disabled: install tavily-python and set TAVILY_API_KEY]")

    return "\n\n".join(sections)

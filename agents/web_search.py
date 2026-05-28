from ddgs import DDGS
from ddgs.exceptions import DDGSException
from graph.state import ResearchState
from config import SEARCH_MAX_RESULTS
from utils.logger import logger
import time


def web_search_agent(state: ResearchState) -> dict:
    query = state["query"]
    logger.info(f"Web search: {query!r}")
    results = _search_with_retry(query)
    normalized = _normalize_results(results)
    logger.info(f"Found {len(normalized)} results")
    return {"search_results": normalized}


def _search_with_retry(query: str, max_results: int = SEARCH_MAX_RESULTS) -> list:
    for attempt in range(3):
        try:
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=max_results, timelimit="y"))
        except DDGSException as e:
            if attempt < 2:
                wait = 2 ** attempt
                logger.warning(f"DDGS error (attempt {attempt+1}): {e}. Retrying in {wait}s")
                time.sleep(wait)
            else:
                logger.error(f"DDGS failed after 3 attempts: {e}")
                return []
        except Exception as e:
            logger.error(f"Unexpected search error: {e}")
            return []
    return []


def _normalize_results(raw_results: list) -> list[dict]:
    normalized = []
    for r in raw_results:
        snippet = r.get("body", "").strip()
        if not snippet:
            continue
        normalized.append({
            "title": r.get("title", "Unknown Title"),
            "url": r.get("href", ""),
            "snippet": snippet,
            "date": r.get("published", None),
        })
    return normalized

from sklearn.metrics.pairwise import cosine_similarity
from models.embedder import get_embedder
from utils.formatters import format_apa_citation
from graph.state import ResearchState
from utils.logger import logger
import numpy as np
import re

DEDUP_THRESHOLD = 0.90


def deduplicate_results(results: list[dict]) -> list[dict]:
    if len(results) <= 1:
        return results

    embedder = get_embedder()
    snippets = [r["snippet"] for r in results]
    embeddings = embedder.encode(snippets)
    sim_matrix = cosine_similarity(embeddings)

    to_remove = set()
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            if sim_matrix[i][j] >= DEDUP_THRESHOLD and j not in to_remove:
                if results[i].get("relevance_score", 0) >= results[j].get("relevance_score", 0):
                    to_remove.add(j)
                else:
                    to_remove.add(i)

    return [r for idx, r in enumerate(results) if idx not in to_remove]


def add_inline_citations(summary: str, num_sources: int) -> str:
    for i in range(1, num_sources + 1):
        summary = re.sub(rf'\[\s*{i}\s*\]', f'[{i}]', summary)
    return summary


def remove_invalid_citations(summary: str, max_index: int) -> str:
    def replace_fn(match):
        n = int(match.group(1))
        return f"[{n}]" if n <= max_index else ""
    return re.sub(r'\[(\d+)\]', replace_fn, summary)


def citation_agent(state: ResearchState) -> dict:
    results = state["filtered_results"]

    if not results:
        return {"citations": [], "final_report": state["summary"]}

    logger.info(f"Citation agent: deduplicating {len(results)} results")
    unique_results = deduplicate_results(results)
    logger.info(f"After dedup: {len(unique_results)} unique sources")

    citations = []
    for i, r in enumerate(unique_results, 1):
        citations.append({
            "index": i,
            "title": r["title"],
            "url": r["url"],
            "date": r.get("date"),
            "apa_formatted": format_apa_citation(r, i),
        })

    summary = add_inline_citations(state["summary"], len(citations))
    summary = remove_invalid_citations(summary, len(citations))

    citation_block = "\n".join(c["apa_formatted"] for c in citations)
    footer = (
        f"\n\nQuality Score: {state['quality_score']:.2f}/1.00 | "
        f"Sources Used: {len(citations)} | "
        f"Search Results Evaluated: {len(state['search_results'])}"
    )

    final_report = f"{summary}\n\nSOURCES:\n{citation_block}{footer}"

    return {"citations": citations, "final_report": final_report}

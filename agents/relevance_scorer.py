from models.reranker import score_pairs
from graph.state import ResearchState
from config import RELEVANCE_THRESHOLD
from utils.logger import logger


def relevance_scoring_agent(state: ResearchState) -> dict:
    query = state["query"]
    results = state["search_results"]

    if not results:
        logger.warning("Relevance scorer: no search results to score")
        return {"filtered_results": []}

    logger.info(f"Scoring {len(results)} results for relevance")
    documents = [r["snippet"] for r in results]
    scores = score_pairs(query, documents)

    scored_results = []
    for result, score in zip(results, scores):
        if score >= RELEVANCE_THRESHOLD:
            scored_results.append({**result, "relevance_score": round(score, 4)})

    scored_results.sort(key=lambda x: x["relevance_score"], reverse=True)
    logger.info(f"Kept {len(scored_results)}/{len(results)} results above threshold {RELEVANCE_THRESHOLD}")
    return {"filtered_results": scored_results}

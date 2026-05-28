from typing import TypedDict


class ResearchState(TypedDict):
    query: str
    search_results: list[dict]
    filtered_results: list[dict]
    summary: str
    quality_score: float
    quality_report: str
    contradicted_claims: list[str]
    citations: list[dict]
    retry_count: int
    final_report: str

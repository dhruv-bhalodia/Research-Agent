from graph.state import ResearchState


def route_supervisor(state: ResearchState) -> str:
    if state["retry_count"] >= 2:
        return "citation_builder"
    if not state["search_results"]:
        return "web_search"
    if state["quality_score"] >= 0.6:
        return "citation_builder"
    # Quality was checked and failed — retry search
    if state["quality_score"] > 0 and state["retry_count"] < 2:
        return "web_search"
    return "citation_builder"


def route_after_quality(state: ResearchState) -> str:
    if state["quality_score"] >= 0.6:
        return "citation_builder"
    elif state["retry_count"] < 2:
        return "supervisor"
    else:
        return "citation_builder"

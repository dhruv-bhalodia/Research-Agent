from langgraph.graph import StateGraph, START, END
from graph.state import ResearchState
from graph.router import route_after_quality, route_supervisor
from agents.supervisor import supervisor_agent
from agents.web_search import web_search_agent
from agents.relevance_scorer import relevance_scoring_agent
from agents.summarizer import summarization_agent
from agents.quality_scorer import quality_scoring_agent
from agents.citation_builder import citation_agent


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("supervisor", supervisor_agent)
    graph.add_node("web_search", web_search_agent)
    graph.add_node("relevance_scorer", relevance_scoring_agent)
    graph.add_node("summarizer", summarization_agent)
    graph.add_node("quality_scorer", quality_scoring_agent)
    graph.add_node("citation_builder", citation_agent)

    graph.add_edge(START, "supervisor")

    graph.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "web_search": "web_search",
            "citation_builder": "citation_builder",
        },
    )

    graph.add_edge("web_search", "relevance_scorer")
    graph.add_edge("relevance_scorer", "summarizer")
    graph.add_edge("summarizer", "quality_scorer")

    graph.add_conditional_edges(
        "quality_scorer",
        route_after_quality,
        {
            "citation_builder": "citation_builder",
            "supervisor": "supervisor",
        },
    )

    graph.add_edge("citation_builder", END)

    return graph.compile()

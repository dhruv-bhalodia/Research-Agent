import sys
from graph.workflow import build_graph
from config import GEMINI_MODEL
from utils.logger import logger


def run(query: str):
    print(f"\nModel: {GEMINI_MODEL}")
    print(f"Query: {query!r}\n")
    print("=" * 60)

    app = build_graph()
    initial_state = {
        "query": query,
        "search_results": [],
        "filtered_results": [],
        "summary": "",
        "quality_score": 0.0,
        "quality_report": "",
        "contradicted_claims": [],
        "citations": [],
        "retry_count": 0,
        "final_report": "",
    }

    final_state = {}
    for step in app.stream(initial_state):
        node_name = list(step.keys())[0]
        print(f"  ✓ {node_name}")
        final_state.update(step[node_name])

    print("\n" + "=" * 60)
    print(final_state["final_report"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("Enter your research query: ").strip()

    if not query:
        print("Error: query cannot be empty")
        sys.exit(1)

    run(query)

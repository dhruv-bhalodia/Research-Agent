SUMMARIZATION_PROMPT = """You are an expert research analyst producing a comprehensive, in-depth research report.

Query: {query}

Sources:
{sources_block}

Your task is to write a FULL RESEARCH REPORT — not a short summary. This should read like a professional research document that thoroughly covers the topic.

Structure your report with these sections (use ## for headers):

## Overview
A detailed introduction to the topic — what it is, why it matters, current state of the field. 3-4 sentences minimum.

## Key Findings
The most important discoveries, facts, or developments from the sources. Use bullet points for clarity. Cover at least 4-6 distinct findings with supporting detail.

## In-Depth Analysis
A thorough multi-paragraph analysis of the topic. Explore:
- How it works or why it happens
- Different perspectives or approaches in the field
- Debates, disagreements, or open questions among experts
- Comparisons, contrasts, or evolution over time
This section should be the longest — at least 4 paragraphs of substantive analysis.

## Practical Implications
What does this mean in the real world? Applications, impact on industries, society, or individuals. Who benefits and how?

## Current Challenges & Limitations
What are the known problems, open questions, risks, or limitations? Be specific and honest.

## Conclusion
A synthesizing conclusion that ties everything together and points toward future directions.

Rules:
- After EVERY factual claim, add an inline citation like [1] using the source number
- Only use information directly from the provided sources — do not use general knowledge
- If sources disagree or show different perspectives, present both views
- Be detailed and specific — avoid vague generalizations
- Use technical terms where appropriate and explain them
- Aim for depth over breadth — go deep on what the sources actually say
- Example citation format: "IBM demonstrated a 127-qubit processor [1], while Google's Sycamore achieved quantum supremacy for a narrow task [3]."

Output the full report with all sections. Do not truncate or abbreviate."""


def format_sources_block(filtered_results: list[dict]) -> str:
    lines = []
    for i, r in enumerate(filtered_results, 1):
        date_str = f" ({r['date']})" if r.get("date") else ""
        lines.append(f"[{i}] {r['title']}{date_str}: {r['snippet']}")
    return "\n\n".join(lines)


def _build_supervisor_context(state: dict) -> str:
    if not state["search_results"]:
        return (
            f'You are a research supervisor. The user asked: "{state["query"]}"\n\n'
            "No search has been performed yet. Call route_to_web_search with the best search query to use.\n"
            "You MUST call exactly one of the provided functions. Do not respond with text."
        )

    if state["quality_score"] > 0 and state["quality_score"] < 0.6:
        contradictions = "\n".join(state["contradicted_claims"]) or "None"
        return (
            f'You are a research supervisor. Original query: "{state["query"]}"\n\n'
            f"A summary was generated but quality is low (score: {state['quality_score']:.2f}).\n"
            f"Quality report: {state['quality_report']}\n"
            f"Contradicted claims:\n{contradictions}\n\n"
            "Decide:\n"
            "- If the problem is bad search results, call route_to_web_search with an improved query\n"
            "- If summarization quality is fixable, call route_to_citation_builder\n"
            "You MUST call exactly one of the provided functions. Do not respond with text."
        )

    return (
        "Research is complete. Call route_to_citation_builder to finalize.\n"
        "You MUST call exactly one of the provided functions. Do not respond with text."
    )

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from utils.prompts import SUMMARIZATION_PROMPT, format_sources_block
from graph.state import ResearchState
from config import GEMINI_MODEL, GEMINI_API_KEY
from utils.logger import logger


llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GEMINI_API_KEY,
    temperature=0.3,
    convert_system_message_to_human=True,
)

prompt_template = ChatPromptTemplate.from_template(SUMMARIZATION_PROMPT)
chain = prompt_template | llm


def summarization_agent(state: ResearchState) -> dict:
    filtered = state["filtered_results"]

    if not filtered:
        logger.warning("Summarizer: no filtered results — returning fallback")
        return {
            "summary": "No relevant sources found for this query.",
            "quality_score": 0.0,
            "quality_report": "Skipped — no filtered results available",
        }

    logger.info(f"Summarizing {len(filtered)} sources (retry_count={state['retry_count']})")
    sources_block = format_sources_block(filtered)

    extra_instruction = ""
    if state["retry_count"] > 0 and state["quality_report"]:
        extra_instruction = f"\n\nPrevious attempt feedback: {state['quality_report']}"
        if state["contradicted_claims"]:
            claims = "\n".join(f"- {c}" for c in state["contradicted_claims"])
            extra_instruction += f"\n\nThese specific claims were contradicted by sources — do NOT repeat them:\n{claims}"

    response = chain.invoke({
        "query": state["query"],
        "sources_block": sources_block + extra_instruction,
    })

    summary = response.content.strip()
    logger.info(f"Summary generated ({len(summary)} chars)")
    return {"summary": summary}

from google import genai
from google.genai import types
from graph.state import ResearchState
from config import GEMINI_API_KEY, GEMINI_MODEL
from utils.prompts import _build_supervisor_context
from utils.logger import logger
import time

_client = genai.Client(api_key=GEMINI_API_KEY)

_tools = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="route_to_web_search",
                description="Route to the web search agent to fetch fresh information from the web",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "refined_query": types.Schema(
                            type="STRING",
                            description="The search query to use. Refine if needed, or use the original query.",
                        )
                    },
                    required=["refined_query"],
                ),
            ),
            types.FunctionDeclaration(
                name="route_to_citation_builder",
                description="Route to citation builder to finalize the report — use when summary quality is acceptable or retries are exhausted",
                parameters=types.Schema(type="OBJECT", properties={}),
            ),
        ]
    )
]


def _call_gemini_with_retry(prompt: str, max_retries: int = 3):
    for attempt in range(max_retries):
        try:
            return _client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(tools=_tools),
            )
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "quota" in err_str.lower() or "rate" in err_str.lower():
                if attempt < max_retries - 1:
                    wait = 40 * (attempt + 1)
                    logger.warning(f"Gemini rate limit hit, waiting {wait}s")
                    time.sleep(wait)
                else:
                    raise
            else:
                raise


def supervisor_agent(state: ResearchState) -> dict:
    logger.info(f"Supervisor (retry_count={state['retry_count']})")
    context = _build_supervisor_context(state)
    response = _call_gemini_with_retry(context)

    try:
        part = response.candidates[0].content.parts[0]
        if hasattr(part, "function_call") and part.function_call and part.function_call.name:
            fn_name = part.function_call.name
            fn_args = dict(part.function_call.args) if part.function_call.args else {}
            logger.info(f"Supervisor → {fn_name}")

            if fn_name == "route_to_web_search":
                refined_query = fn_args.get("refined_query", state["query"])
                # Increment retry_count after the first pipeline pass (summary or quality_report set)
                has_run_before = bool(state["summary"] or state["quality_report"])
                return {
                    "query": refined_query,
                    "retry_count": state["retry_count"] + (1 if has_run_before else 0),
                }
            else:
                return {"retry_count": state["retry_count"]}
        else:
            logger.warning("Supervisor: no function call in response — defaulting to citations")
            return {"retry_count": state["retry_count"]}
    except (AttributeError, IndexError) as e:
        logger.warning(f"Supervisor: could not parse response ({e}) — defaulting")
        return {"retry_count": state["retry_count"]}

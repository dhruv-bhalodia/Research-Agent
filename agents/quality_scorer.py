from sklearn.metrics.pairwise import cosine_similarity
from models.nli_scorer import classify_batch
from models.embedder import get_embedder
from graph.state import ResearchState
from utils.logger import logger
import numpy as np
import re


def split_into_sentences(text: str) -> list[str]:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 20]


def quality_scoring_agent(state: ResearchState) -> dict:
    summary = state["summary"]
    filtered_results = state["filtered_results"]

    if not summary or not filtered_results:
        logger.warning("Quality scorer: missing summary or sources")
        return {
            "quality_score": 0.0,
            "quality_report": "Cannot evaluate — missing summary or sources",
            "contradicted_claims": [],
        }

    embedder = get_embedder()
    sentences = split_into_sentences(summary)
    snippets = [r["snippet"] for r in filtered_results]

    logger.info(f"Quality scoring {len(sentences)} sentences against {len(snippets)} snippets")

    sentence_embeddings = embedder.encode(sentences)
    snippet_embeddings = embedder.encode(snippets)

    sim_matrix = cosine_similarity(sentence_embeddings, snippet_embeddings)

    # Build batched NLI pairs: for each sentence, use the most similar snippet as premise
    pairs = []
    best_snippet_indices = []
    for i in range(len(sentences)):
        best_idx = int(np.argmax(sim_matrix[i]))
        best_snippet_indices.append(best_idx)
        pairs.append((snippets[best_idx], sentences[i]))

    nli_results = classify_batch(pairs)

    entailed, neutral, contradicted_count = 0, 0, 0
    contradicted_claims = []

    for sentence, result in zip(sentences, nli_results):
        label = result["label"]
        if label == "entailment":
            entailed += 1
        elif label == "contradiction":
            contradicted_count += 1
            contradicted_claims.append(sentence)
        else:
            neutral += 1

    total = len(sentences)
    quality_score = entailed / total if total > 0 else 0.0

    quality_report = (
        f"{entailed}/{total} sentences entailed. "
        f"{contradicted_count} contradictions. "
        f"{neutral} neutral sentences."
    )

    logger.info(f"Quality score: {quality_score:.2f} — {quality_report}")

    return {
        "quality_score": round(quality_score, 4),
        "quality_report": quality_report,
        "contradicted_claims": contradicted_claims,
    }

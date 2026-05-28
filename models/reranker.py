from sentence_transformers import CrossEncoder
import numpy as np

_model = None


def get_reranker() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder('BAAI/bge-reranker-large', max_length=512, device='cpu')
    return _model


def score_pairs(query: str, documents: list[str]) -> list[float]:
    model = get_reranker()
    pairs = [[query, doc] for doc in documents]
    scores = model.predict(pairs, show_progress_bar=False)
    # BGE reranker outputs raw logits — apply sigmoid to normalize to [0, 1]
    scores = 1 / (1 + np.exp(-scores))
    return scores.tolist()

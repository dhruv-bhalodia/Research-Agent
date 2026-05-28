from sentence_transformers import CrossEncoder
import numpy as np

_nli_model = None

# Label order is model-specific — verified for cross-encoder/nli-deberta-v3-small
LABELS = ["contradiction", "entailment", "neutral"]


def get_nli_model() -> CrossEncoder:
    global _nli_model
    if _nli_model is None:
        _nli_model = CrossEncoder('cross-encoder/nli-deberta-v3-small', device='cpu')
    return _nli_model


def classify_batch(pairs: list[tuple]) -> list[dict]:
    model = get_nli_model()
    raw_scores = model.predict(pairs, show_progress_bar=False)
    results = []
    for scores in raw_scores:
        label_idx = int(np.argmax(scores))
        results.append({
            "label": LABELS[label_idx],
            "contradiction_score": float(scores[0]),
            "entailment_score": float(scores[1]),
            "neutral_score": float(scores[2]),
        })
    return results

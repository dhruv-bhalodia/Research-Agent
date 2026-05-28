from models.reranker import get_reranker
from models.nli_scorer import get_nli_model
from models.embedder import get_embedder

print("Loading BGE Reranker (BAAI/bge-reranker-large)...")
get_reranker()
print("  ✓ BGE Reranker loaded")

print("Loading NLI model (cross-encoder/nli-deberta-v3-small)...")
get_nli_model()
print("  ✓ NLI model loaded")

print("Loading sentence embedder (all-MiniLM-L6-v2)...")
get_embedder()
print("  ✓ Embedder loaded")

print("\nAll models loaded and cached. Ready to run.")

from typing import List
from functools import lru_cache


def _get_faiss_class():
    # Local import to avoid heavy imports at module import time
    from langchain_community.vectorstores import FAISS
    return FAISS


@lru_cache(maxsize=2)
def get_embeddings_model():
    """Lazily load HuggingFace embeddings to avoid heavy imports during app startup."""
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as e:
        # Fall back to a minimal no-op embeddings wrapper to avoid hard crashes.
        class DummyEmbeddings:
            def embed_documents(self, texts):
                return [[0.0] * 384 for _ in texts]
            def embed_query(self, text):
                return [0.0] * 384
        return DummyEmbeddings()


def load_reranker(model_name: str):
    """Try to load CrossEncoder; if unavailable, return a lightweight fallback reranker."""
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(model_name)
    except Exception:
        # Fallback: a simple reranker using embedding cosine similarity
        class FallbackReranker:
            def __init__(self):
                self.emb = get_embeddings_model()

            def _cosine(self, a, b):
                try:
                    import math
                    dot = sum(x * y for x, y in zip(a, b))
                    na = math.sqrt(sum(x * x for x in a))
                    nb = math.sqrt(sum(y * y for y in b))
                    return dot / (na * nb) if na and nb else 0.0
                except Exception:
                    return 0.0

            def predict(self, query_doc_pairs):
                queries = [q for q, _ in query_doc_pairs]
                docs = [d for _, d in query_doc_pairs]
                try:
                    q_embs = [self.emb.embed_query(q) for q in queries]
                    d_embs = self.emb.embed_documents(docs)
                except Exception:
                    # If embedding APIs are unavailable, return zeros
                    return [0.0 for _ in query_doc_pairs]
                scores = [self._cosine(qe, de) for qe, de in zip(q_embs, d_embs)]
                return scores

        return FallbackReranker()


def reranked_retrieve(query: str, k: int = 4, rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> List:
    """Retrieve from FAISS then rerank using the reranker (CrossEncoder or fallback)."""
    FAISS = _get_faiss_class()
    embeddings = get_embeddings_model()
    db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    retrieved_docs = db.similarity_search(query, k=10)
    query_doc_pairs = [(query, doc.page_content) for doc in retrieved_docs]
    reranker = load_reranker(rerank_model_name)
    try:
        scores = reranker.predict(query_doc_pairs)
    except Exception:
        # In case CrossEncoder throws, try the fallback explicitly
        reranker = load_reranker(None)
        scores = reranker.predict(query_doc_pairs)
    reranked = sorted(zip(retrieved_docs, scores), key=lambda x: x[1], reverse=True)
    top_k_docs = [doc for doc, _ in reranked[:k]]
    return top_k_docs
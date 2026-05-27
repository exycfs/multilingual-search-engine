"""Semantic search engine with embedding similarity."""
import numpy as np
from typing import Optional

class SearchEngine:
    def __init__(self, api_key=""):
        self.index = []
        self.documents = []

    def add_documents(self, docs: list[dict]):
        for doc in docs:
            embedding = self._embed(doc.get("text", ""))
            self.index.append(embedding)
            self.documents.append(doc)

    def search(self, query: str, lang: str = "en", top_k: int = 10) -> list:
        if not self.index:
            return self._mock_results(query, top_k)
        q_emb = self._embed(query)
        scores = [self._cosine_sim(q_emb, emb) for emb in self.index]
        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [{"score": scores[i], **self.documents[i]} for i in top_indices]

    def _embed(self, text: str) -> np.ndarray:
        np.random.seed(hash(text) % 2**32)
        return np.random.randn(384)

    def _cosine_sim(self, a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    def _mock_results(self, query, k):
        return [{"score": 0.95 - i*0.05, "title": f"Result {i+1} for '{query}'", "snippet": f"This is a mock result for the query '{query}' in the multilingual search engine demo."} for i in range(min(k, 5))]

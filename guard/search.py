"""Local semantic search engine for AnonGPT Guard.

Uses scikit-learn TF-IDF cosine similarity by default and supports optional
Hugging Face SentenceTransformer embeddings when `ENABLE_HF_EMBEDDINGS=1`.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SemanticSearchEngine:
    def __init__(self, enable_hf: Optional[bool] = None) -> None:
        if enable_hf is None:
            enable_hf = os.getenv("ENABLE_HF_EMBEDDINGS", "0") == "1"
        self._embedder = None
        self.search_mode = "tfidf-cosine"
        if enable_hf:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                model_name = os.getenv("HF_EMBED_MODEL", "all-MiniLM-L6-v2")
                self._embedder = SentenceTransformer(model_name)
                self.search_mode = f"hf:{model_name}"
            except Exception:
                self._embedder = None
                self.search_mode = "tfidf-cosine"

    def rank(self, query: str, notes: list[dict]) -> dict:
        if not query.strip() or not notes:
            return {"ranking": [n.get("id", i) for i, n in enumerate(notes)], "scores": []}

        texts = [n.get("text", "") for n in notes]
        ids = [n.get("id", i) for i, n in enumerate(notes)]

        if self._embedder is not None:
            q_vec = self._embedder.encode([query], normalize_embeddings=True)
            d_vecs = self._embedder.encode(texts, normalize_embeddings=True)
            sims = (d_vecs @ q_vec.T).reshape(-1)
        else:
            try:
                vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
                matrix = vectorizer.fit_transform([query] + texts)
                sims = cosine_similarity(matrix[0:1], matrix[1:]).reshape(-1)
            except ValueError:
                # Happens if query & notes contain only English stop words or punctuation
                sims = np.zeros(len(texts), dtype=float)

        q_lower = query.lower()
        scored = []
        for idx, sim in enumerate(sims):
            boost = 0.25 if q_lower in texts[idx].lower() else 0.0
            scored.append((ids[idx], float(sim) + boost))

        scored.sort(key=lambda item: item[1], reverse=True)
        filtered = [item for item in scored if item[1] > 0.0]
        if not filtered:
            filtered = scored

        return {
            "ranking": [item[0] for item in filtered],
            "scores": [round(item[1], 4) for item in filtered],
        }

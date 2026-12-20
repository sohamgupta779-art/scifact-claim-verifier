"""Hybrid retrieval: BM25 + dense (bge-large), fused with min-max normalised weighted scores."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def minmax(scores):
    scores = np.asarray(scores, dtype=float)
    return (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)


def doc_text(doc):
    return doc["title"] + " " + " ".join(doc["abstract"])


class HybridRetriever:
    """score = alpha * BM25 + (1 - alpha) * dense. alpha=1.0 gives BM25 only (no GPU or model needed)."""

    def __init__(self, corpus, alpha=0.1, dense_model="BAAI/bge-large-en-v1.5", doc_emb=None, device="cuda"):
        self.doc_ids = [d["doc_id"] for d in corpus]
        self.texts = [doc_text(d) for d in corpus]
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])
        self.alpha = alpha
        self.encoder = None
        if alpha < 1.0:
            import torch
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(dense_model, device=device)
            if doc_emb is None:
                doc_emb = self.encoder.encode(self.texts, batch_size=64, normalize_embeddings=True,
                                              convert_to_tensor=True, show_progress_bar=True)
            self.doc_emb = doc_emb.to(device).float() if isinstance(doc_emb, torch.Tensor) else doc_emb

    def scores(self, claim):
        s = self.alpha * minmax(self.bm25.get_scores(tokenize(claim)))
        if self.encoder is not None:
            q = self.encoder.encode(BGE_QUERY_PREFIX + claim, normalize_embeddings=True, convert_to_tensor=True)
            s = s + (1 - self.alpha) * minmax((self.doc_emb @ q).cpu().numpy())
        return s

    def retrieve(self, claim, k=20):
        """Top-k doc_ids, best first."""
        return [self.doc_ids[i] for i in np.argsort(-self.scores(claim))[:k]]

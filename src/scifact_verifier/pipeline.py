"""End-to-end pipeline: claim -> hybrid retrieval -> rerank -> evidence selection -> verdict."""
import os

from .retrieval import HybridRetriever, doc_text

HF_MODEL_REPO = "soh7/scifact-claim-verifier-models"


class ClaimVerifier:
    def __init__(self, corpus, retriever, reranker, selector, verifier, top_retrieve=20, top_docs=2):
        self.doc = {d["doc_id"]: d for d in corpus}
        self.texts = {d["doc_id"]: doc_text(d) for d in corpus}
        self.retriever, self.reranker, self.selector, self.verifier = retriever, reranker, selector, verifier
        self.top_retrieve, self.top_docs = top_retrieve, top_docs

    @classmethod
    def from_hub(cls, corpus, verifier="verifier_noisy", repo=HF_MODEL_REPO, device="cuda", **kw):
        """Download the fine-tuned models from the Hugging Face Hub and build the pipeline.
        verifier: "verifier_noisy" (best in-domain) or "verifier" (gold-trained, generalises better)."""
        import torch
        from huggingface_hub import snapshot_download
        from .models import EvidenceSelector, Reranker, Verifier
        local = snapshot_download(repo, allow_patterns=[
            "reranker_ft/*", "selector/*", f"{verifier}/*", "doc_emb_bge_large.pt"])
        doc_emb = torch.load(os.path.join(local, "doc_emb_bge_large.pt"), map_location="cpu")
        return cls(corpus,
                   HybridRetriever(corpus, alpha=0.1, doc_emb=doc_emb, device=device),
                   Reranker(os.path.join(local, "reranker_ft"), device=device),
                   EvidenceSelector(os.path.join(local, "selector"), device=device),
                   Verifier(os.path.join(local, verifier), device=device), **kw)

    def verify(self, claim):
        """Per retrieved abstract: {doc_id: {"label", "confidence", "sentences"}} (NEI included)."""
        cand = self.retriever.retrieve(claim, k=self.top_retrieve)
        out = {}
        for did in self.reranker.rerank(claim, cand, self.texts, top=self.top_docs):
            sents = self.doc[did]["abstract"]
            chosen = self.selector.select(claim, sents)
            if not chosen:
                out[did] = {"label": "NEI", "confidence": None, "sentences": []}
                continue
            label, conf = self.verifier.predict(" ".join(sents[i] for i in chosen), claim)
            out[did] = {"label": label, "confidence": conf, "sentences": chosen}
        return out

    def predict_scifact(self, claim):
        """SciFact submission format: only SUPPORT / CONTRADICT abstracts, keyed by str(doc_id)."""
        return {str(d): {"label": r["label"], "sentences": r["sentences"]}
                for d, r in self.verify(claim).items() if r["label"] != "NEI"}

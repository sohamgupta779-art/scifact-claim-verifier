"""Reranker, evidence selector and verifier wrappers around the fine-tuned checkpoints."""
import numpy as np
import torch
from sentence_transformers import CrossEncoder
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class Reranker:
    """Fine-tuned bge-reranker-large cross-encoder over (claim, title + abstract)."""

    def __init__(self, path, device="cuda"):
        self.model = CrossEncoder(path, device=device, max_length=512)

    def rerank(self, claim, doc_ids, texts_by_id, top=2):
        scores = self.model.predict([(claim, texts_by_id[d]) for d in doc_ids])
        return [doc_ids[i] for i in np.argsort(-scores)[:top]]


class EvidenceSelector:
    """DeBERTa-v3-large sentence classifier: is this sentence evidence for the claim?"""

    def __init__(self, path, threshold=0.45, max_sents=3, device="cuda"):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).to(device).eval()
        self.threshold, self.max_sents, self.device = threshold, max_sents, device

    @torch.no_grad()
    def select(self, claim, sentences):
        """Sorted indices of up to max_sents sentences scoring above threshold (empty list = no evidence)."""
        x = self.tok([claim] * len(sentences), sentences, truncation=True, max_length=128,
                     padding=True, return_tensors="pt").to(self.device)
        p = torch.sigmoid(self.model(**x).logits.squeeze(-1).float()).cpu().numpy().reshape(-1)
        return sorted(int(i) for i in np.argsort(-p)[:self.max_sents] if p[i] > self.threshold)


class Verifier:
    """DeBERTa-v3-large NLI model fine-tuned on SciFact. Input: (evidence, claim)."""

    def __init__(self, path, device="cuda"):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).to(device).eval()
        l2i = {k.lower(): v for k, v in self.model.config.label2id.items()}
        self.id2label = {l2i["entailment"]: "SUPPORT", l2i["neutral"]: "NEI", l2i["contradiction"]: "CONTRADICT"}
        self.device = device

    @torch.no_grad()
    def predict(self, evidence, claim):
        """Return (label, confidence)."""
        x = self.tok(evidence, claim, truncation=True, max_length=256, return_tensors="pt").to(self.device)
        probs = torch.softmax(self.model(**x).logits.float(), -1)[0]
        k = int(probs.argmax())
        return self.id2label[k], float(probs[k])

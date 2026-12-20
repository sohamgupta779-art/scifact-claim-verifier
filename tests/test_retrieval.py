from scifact_verifier.retrieval import HybridRetriever, minmax

CORPUS = [
    {"doc_id": 101, "title": "Vitamin D and bones", "abstract": ["Vitamin D improves bone density."]},
    {"doc_id": 202, "title": "Statins", "abstract": ["Statin use lowers hip fracture risk."]},
    {"doc_id": 303, "title": "Sleep", "abstract": ["Cognitive behavioral therapy treats insomnia."]},
]


def test_bm25_output_format_and_ranking():
    r = HybridRetriever(CORPUS, alpha=1.0)          # BM25 only: no GPU / model download
    out = r.retrieve("statin use and hip fractures", k=2)
    assert isinstance(out, list) and len(out) == 2
    assert all(isinstance(d, int) for d in out)
    assert out[0] == 202


def test_minmax_range():
    s = minmax([3.0, 1.0, 2.0])
    assert s.min() == 0.0 and abs(s.max() - 1.0) < 1e-6

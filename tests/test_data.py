from scifact_verifier.data import LABELS, gold_label, make_pairs, split_train

CORPUS = {
    1: {"doc_id": 1, "title": "A", "abstract": ["s0", "s1", "s2"]},
    2: {"doc_id": 2, "title": "B", "abstract": ["t0", "t1"]},
}
CLAIMS = [
    {"id": 10, "claim": "x supports", "cited_doc_ids": [1, 2],
     "evidence": {"1": [{"sentences": [2], "label": "SUPPORT"}, {"sentences": [0, 2], "label": "SUPPORT"}]}},
    {"id": 11, "claim": "y contradicts", "cited_doc_ids": [2],
     "evidence": {"2": [{"sentences": [1], "label": "CONTRADICT"}]}},
    {"id": 12, "claim": "z nei", "cited_doc_ids": [1], "evidence": {}},
]


def test_gold_labels():
    assert gold_label(CLAIMS[0], 1) == "SUPPORT"
    assert gold_label(CLAIMS[0], 2) == "NEI"      # cited but no evidence -> NEI
    assert gold_label(CLAIMS[1], 2) == "CONTRADICT"
    assert gold_label(CLAIMS[2], 1) == "NEI"


def test_make_pairs():
    rows = make_pairs(CLAIMS, CORPUS)
    assert len(rows) == 4                          # one row per cited abstract
    assert {r["label"] for r in rows} <= set(LABELS)
    r = rows[0]
    assert r["evidence_idx"] == [0, 2]             # union of rationales, sorted, unique
    assert r["abstract"] == CORPUS[1]["abstract"]
    assert all(r["evidence_idx"] == [] for r in rows if r["label"] == "NEI")


def test_split_is_reproducible_and_disjoint():
    claims = [{"id": i} for i in range(100)]
    tr1, va1 = split_train(claims)
    tr2, va2 = split_train(claims)
    assert [c["id"] for c in va1] == [c["id"] for c in va2]
    assert len(va1) == 15 and len(tr1) == 85
    assert not {c["id"] for c in tr1} & {c["id"] for c in va1}

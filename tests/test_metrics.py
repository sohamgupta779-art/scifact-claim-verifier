from scifact_verifier.metrics import retrieval_eval, scifact_eval

CLAIMS = [
    {"id": 1, "evidence": {"5": [{"sentences": [0, 1], "label": "SUPPORT"}]}},
    {"id": 2, "evidence": {"7": [{"sentences": [3], "label": "CONTRADICT"}]}},
    {"id": 3, "evidence": {}},
]


def test_perfect_predictions_score_one():
    preds = {1: {"5": {"label": "SUPPORT", "sentences": [0, 1]}},
             2: {"7": {"label": "CONTRADICT", "sentences": [3]}}}
    res = scifact_eval(CLAIMS, preds)
    assert all(v["F1"] == 1.0 for v in res.values())


def test_empty_predictions_score_zero():
    res = scifact_eval(CLAIMS, {})
    assert all(v["F1"] == 0.0 for v in res.values())


def test_wrong_label_counts_for_selection_only():
    preds = {2: {"7": {"label": "SUPPORT", "sentences": [3]}}}
    res = scifact_eval(CLAIMS, preds)
    assert res["abstract_label_only"]["P"] == 0.0
    assert res["sentence_selection"]["P"] == 1.0
    assert res["sentence_selection+label"]["P"] == 0.0


def test_incomplete_rationale_not_rewarded():
    preds = {1: {"5": {"label": "SUPPORT", "sentences": [0]}}}   # gold rationale needs {0, 1}
    res = scifact_eval(CLAIMS, preds)
    assert res["abstract_label_only"]["P"] == 1.0
    assert res["abstract_rationalized"]["P"] == 0.0
    assert res["sentence_selection"]["P"] == 0.0


def test_retrieval_eval():
    ranked = {1: [9, 5, 8], 2: [7, 1, 2], 3: [1, 2, 3]}
    res = retrieval_eval(CLAIMS, ranked, ks=(1, 2))
    assert res["R@1"] == 0.5 and res["R@2"] == 1.0
    assert res["MRR"] == 0.75                      # (1/2 + 1) / 2; claim 3 has no evidence -> skipped

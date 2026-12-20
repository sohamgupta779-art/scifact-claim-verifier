"""End-to-end smoke test on a tiny sample. Needs a GPU and downloads the models (~6 GB):
    RUN_SLOW=1 pytest tests/test_pipeline_slow.py
"""
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 (needs GPU + model download)")


def test_end_to_end_tiny_sample():
    from scifact_verifier.data import load_scifact
    from scifact_verifier.pipeline import ClaimVerifier

    corpus, _, dev = load_scifact("data")
    pipe = ClaimVerifier.from_hub(corpus)
    for c in dev[:3]:
        out = pipe.verify(c["claim"])
        assert 1 <= len(out) <= 2
        for r in out.values():
            assert r["label"] in {"SUPPORT", "CONTRADICT", "NEI"}
            assert all(isinstance(i, int) for i in r["sentences"])

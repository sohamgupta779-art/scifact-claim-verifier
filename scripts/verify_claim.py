"""Verify a single claim from the command line.

Usage: python scripts/verify_claim.py "Chenodeosycholic acid treatment increases whole-body energy expenditure."
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scifact_verifier.data import load_scifact  # noqa: E402
from scifact_verifier.pipeline import ClaimVerifier  # noqa: E402

claim = " ".join(sys.argv[1:]) or "Chenodeosycholic acid treatment increases whole-body energy expenditure."
corpus, _, _ = load_scifact("data")
pipe = ClaimVerifier.from_hub(corpus)
doc = {d["doc_id"]: d for d in corpus}
print(f"CLAIM: {claim}\n")
for did, r in pipe.verify(claim).items():
    conf = f" ({r['confidence']:.0%})" if r["confidence"] is not None else ""
    print(f"[{did}] {doc[did]['title']}\n  VERDICT: {r['label']}{conf}")
    for i in r["sentences"]:
        print(f"  - {doc[did]['abstract'][i]}")
    print()

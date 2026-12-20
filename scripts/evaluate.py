"""Reproduce the main end-to-end result on SciFact dev and save predictions + metrics.

Usage:
    python scripts/evaluate.py                       # noisy-trained verifier (main result)
    python scripts/evaluate.py --verifier verifier   # gold-trained verifier
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scifact_verifier.data import load_scifact  # noqa: E402
from scifact_verifier.metrics import scifact_eval  # noqa: E402
from scifact_verifier.pipeline import ClaimVerifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--verifier", default="verifier_noisy", choices=["verifier_noisy", "verifier"])
    ap.add_argument("--top-docs", type=int, default=2)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N dev claims (quick check)")
    args = ap.parse_args()

    corpus, _, dev = load_scifact(args.data_dir)
    if args.limit:
        dev = dev[:args.limit]
    pipe = ClaimVerifier.from_hub(corpus, verifier=args.verifier, top_docs=args.top_docs)

    t0 = time.time()
    preds = {}
    for i, c in enumerate(dev, 1):
        preds[c["id"]] = pipe.predict_scifact(c["claim"])
        if i % 50 == 0:
            print(f"{i}/{len(dev)} claims", flush=True)
    metrics = scifact_eval(dev, preds)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"dev_{args.verifier}_k{args.top_docs}"
    with open(out / f"preds_{tag}.jsonl", "w", encoding="utf-8") as f:
        for c in dev:
            f.write(json.dumps({"id": c["id"], "evidence": preds.get(c["id"], {})}) + "\n")
    json.dump(metrics, open(out / f"metrics_{tag}.json", "w"), indent=2)

    print(f"\n{len(dev)} claims in {time.time() - t0:.0f}s")
    for k, v in metrics.items():
        print(f"{k:26s} P={v['P']:.3f}  R={v['R']:.3f}  F1={v['F1']:.3f}")
    print(f"\nSaved: {out}/preds_{tag}.jsonl and {out}/metrics_{tag}.json")


if __name__ == "__main__":
    main()

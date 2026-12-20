"""Loading SciFact and building claim-abstract pairs (same logic as the experiment notebook)."""
import json
import random
import tarfile
import urllib.request
from pathlib import Path

SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
LABELS = ("SUPPORT", "CONTRADICT", "NEI")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def download_scifact(root="data"):
    """Download and extract SciFact into <root>/data/ (skipped if already present)."""
    root = Path(root)
    if (root / "data" / "corpus.jsonl").exists():
        return root / "data"
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "scifact.tar.gz"
    urllib.request.urlretrieve(SCIFACT_URL, archive)
    with tarfile.open(archive) as t:
        t.extractall(root)
    return root / "data"


def load_scifact(root="data"):
    """Return (corpus, train_claims, dev_claims). SciFact test labels are hidden, so dev is used as the test set."""
    d = download_scifact(root)
    return (load_jsonl(d / "corpus.jsonl"),
            load_jsonl(d / "claims_train.jsonl"),
            load_jsonl(d / "claims_dev.jsonl"))


def split_train(train, val_frac=0.15, seed=42):
    """Split SciFact train claims into (train, val) by claim, reproducibly."""
    claims = list(train)
    random.Random(seed).shuffle(claims)
    n_val = int(val_frac * len(claims))
    return claims[n_val:], claims[:n_val]


def gold_label(claim, doc_id):
    """Gold label of one (claim, cited abstract) pair: SUPPORT / CONTRADICT, or NEI if the abstract has no evidence."""
    ev = claim["evidence"].get(str(doc_id))
    return ev[0]["label"] if ev else "NEI"


def make_pairs(claims, corpus_by_id):
    """One row per (claim, cited abstract) with label and gold evidence sentence indices."""
    rows = []
    for c in claims:
        for did in c["cited_doc_ids"]:
            ev = c["evidence"].get(str(did))
            sents = sorted({s for e in ev for s in e["sentences"]}) if ev else []
            rows.append({
                "claim_id": c["id"],
                "claim": c["claim"],
                "doc_id": did,
                "abstract": corpus_by_id[did]["abstract"],
                "label": gold_label(c, did),
                "evidence_idx": sents,
            })
    return rows

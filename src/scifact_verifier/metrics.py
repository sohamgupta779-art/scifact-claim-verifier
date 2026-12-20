"""SciFact metrics. Matches AllenAI's official evaluator (verisci/evaluate/pipeline.py) on our predictions."""


def _f1(p, r):
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def scifact_eval(claims, preds):
    """claims: SciFact claim dicts with gold "evidence". preds: {claim_id: {str(doc_id): {"label", "sentences"}}}."""
    a = dict(pred=0, gold=0, label=0, rat=0)
    s = dict(pred=0, gold=0, sel=0, lab=0)
    for c in claims:
        gold, pr = c["evidence"], preds.get(c["id"], {})
        a["gold"] += len(gold)
        s["gold"] += sum(len(r["sentences"]) for rs in gold.values() for r in rs)
        for did, pe in pr.items():
            ps = set(pe["sentences"][:3])
            a["pred"] += 1
            s["pred"] += len(ps)
            if did not in gold:
                continue
            g = gold[did]
            glabel = g[0]["label"]
            if pe["label"] == glabel:
                a["label"] += 1
                if any(set(r["sentences"]) <= ps for r in g):
                    a["rat"] += 1
            for sent in ps:
                if any(sent in r["sentences"] and set(r["sentences"]) <= ps for r in g):
                    s["sel"] += 1
                    if pe["label"] == glabel:
                        s["lab"] += 1
    res = {}
    for name, num, P, G in [("abstract_label_only", a["label"], a["pred"], a["gold"]),
                            ("abstract_rationalized", a["rat"], a["pred"], a["gold"]),
                            ("sentence_selection", s["sel"], s["pred"], s["gold"]),
                            ("sentence_selection+label", s["lab"], s["pred"], s["gold"])]:
        p, r = num / max(P, 1), num / max(G, 1)
        res[name] = {"P": round(p, 3), "R": round(r, 3), "F1": round(_f1(p, r), 3)}
    return res


def retrieval_eval(claims, ranked, ks=(1, 3, 5, 10, 20)):
    """ranked: {claim_id: [doc_id, ...] best first}. Uses claims that have gold evidence."""
    hits = {k: 0 for k in ks}
    mrr, n = 0.0, 0
    for c in claims:
        gold = {int(d) for d in c["evidence"]}
        if not gold:
            continue
        n += 1
        r = ranked[c["id"]]
        for k in ks:
            hits[k] += bool(gold & set(r[:k]))
        mrr += next((1 / (i + 1) for i, d in enumerate(r) if d in gold), 0.0)
    res = {f"R@{k}": round(hits[k] / max(n, 1), 3) for k in ks}
    res["MRR"] = round(mrr / max(n, 1), 3)
    return res

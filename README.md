# 🔬 Scientific Claim Verification Engine

An end-to-end, evidence-grounded system that takes a scientific claim, retrieves relevant research abstracts, selects evidence sentences, and predicts whether the evidence **SUPPORTS**, **CONTRADICTS**, or gives **NOT ENOUGH INFO** — with an LLM-generated explanation.

Built and evaluated on **SciFact**, with out-of-domain tests on **HealthVer** and **Climate-FEVER**.

**Main result:** **0.691 abstract-level label F1** on SciFact dev (end-to-end, verified with the official SciFact evaluator).

## Demo

- 🚀 **Live demo:** [huggingface.co/spaces/soh7/scifact-claim-verifier](https://huggingface.co/spaces/soh7/scifact-claim-verifier)
- 🤗 **Models:** [huggingface.co/soh7/scifact-claim-verifier-models](https://huggingface.co/soh7/scifact-claim-verifier-models)
- 🎬 **Demo video** (full GPU pipeline, with LLM explanations):

[PASTE_VIDEO_LINK_HERE](https://github.com/user-attachments/assets/4a217f5e-805e-44e5-93a6-6540d827c220)

---

## Pipeline

```
Claim
  → Hybrid retrieval (BM25 + bge-large dense, weighted fusion)
  → Fine-tuned cross-encoder reranker (bge-reranker-large) → top-2 abstracts
  → Evidence sentence selector (fine-tuned DeBERTa-v3-large)
  → Verifier (DeBERTa-v3-large NLI, fine-tuned on SciFact)
  → LLM explanation (Qwen2.5-7B-Instruct, 4-bit)
  → Verdict + evidence + explanation
```

Also explored: a **QLoRA-fine-tuned Qwen2.5-7B** as an alternative verifier.

---

## Results

All numbers are on the **SciFact dev set** (used as test; SciFact test labels are hidden). Hyperparameters were tuned on a held-out split of SciFact train, never on dev.

### 1. Retrieval (188 dev claims with evidence)

| Method | R@1 | R@3 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|
| BM25 | 0.702 | – | 0.904 | 0.931 | 0.784 |
| Dense (bge-large-en-v1.5) | 0.840 | – | 0.957 | 0.984 | 0.891 |
| RRF fusion | 0.782 | – | 0.941 | 0.963 | 0.852 |
| Hybrid weighted (α=0.1) | 0.846 | 0.926 | 0.973 | 0.984 | 0.895 |
| + Pretrained reranker | 0.803 | 0.920 | 0.963 | 0.984 | 0.865 |
| **+ Fine-tuned reranker** | **0.883** | **0.952** | 0.968 | 0.984 | **0.921** |

### 2. Evidence sentence selection (gold abstracts)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| DeBERTa-v3-large selector | 0.745 | 0.653 | 0.696 |

### 3. Verification with gold evidence (oracle setting, macro-F1)

| Model | Macro-F1 |
|---|---|
| TF-IDF + Logistic Regression | 0.422 |
| DeBERTa-v3-large NLI, zero-shot | 0.734 |
| Qwen2.5-7B-Instruct, zero-shot | 0.776 |
| Qwen2.5-7B-Instruct, few-shot | 0.750 |
| DeBERTa-v3-large, fine-tuned (gold evidence) | 0.867 |
| DeBERTa-v3-large, fine-tuned (+ noisy evidence) | 0.825 |
| **Qwen2.5-7B QLoRA** | **0.877** |

### 4. End-to-end (official SciFact metrics, F1)

| Verifier | Abstract label-only | Abstract rationalized | Sentence selection | Sentence selection + label |
|---|---|---|---|---|
| DeBERTa (gold-trained) | 0.660 | 0.619 | 0.573 | 0.552 |
| QLoRA Qwen2.5-7B | 0.645 | 0.605 | 0.592 | 0.528 |
| **DeBERTa (noisy-trained)** | **0.691** | **0.657** | **0.587** | **0.577** |

### 5. Out-of-domain generalization (verifier only, macro-F1, no training on these datasets)

| Verifier | HealthVer (test) | Climate-FEVER |
|---|---|---|
| DeBERTa NLI, zero-shot | 0.455 | 0.459 |
| **DeBERTa, SciFact gold-trained** | **0.499** | **0.561** |
| DeBERTa, SciFact noisy-trained | 0.409 | 0.489 |

---

## Key findings

1. **Dense retrieval beats BM25** on scientific claims (MRR 0.891 vs 0.784); naive RRF fusion with BM25 *hurts* compared to dense alone.
2. **A pretrained reranker hurt; domain fine-tuning fixed it** (MRR 0.865 → 0.921).
3. **A 435M DeBERTa matches a 7B LLM.** QLoRA Qwen-7B was slightly better with gold evidence (0.877 vs 0.867, within noise on 340 examples) but **worse end-to-end** (0.645 vs 0.660) — the smaller model is the better production choice.
4. **Train/test mismatch matters.** Training the verifier on pipeline-style noisy evidence lowered oracle F1 (0.867 → 0.825) but **raised end-to-end F1 (0.660 → 0.691)**, mainly through higher precision.
5. **Robustness trade-off.** The noisy-trained verifier is best in-domain but generalizes worse; SciFact fine-tuning still beats zero-shot NLI out-of-domain on two different fields (health and climate).

## Limitations

- Oracle NEI examples use randomly sampled sentences, which makes NEI easier than in practice.
- Two claims appear in both SciFact's official train and dev splits (dataset artifact; dev kept unchanged for comparability).
- bge-large may have seen SciFact *train* claims during its own pre-training.
- Out-of-domain performance drops sharply; all verifiers over-predict NOT ENOUGH INFO on HealthVer/Climate-FEVER.

---

## Repository

- `xy.ipynb` — full experiment notebook (Phases 1–12)
- `results/` — all metrics and prediction files (JSON / JSONL)
- Live demo code: [`app.py` on the Hugging Face Space](https://huggingface.co/spaces/soh7/scifact-claim-verifier/tree/main)
- Trained models (reranker, selector, verifiers, QLoRA adapter): [Hugging Face Hub](https://huggingface.co/soh7/scifact-claim-verifier-models)

## Tech stack

PyTorch · Hugging Face Transformers · PEFT / QLoRA · bitsandbytes · sentence-transformers · rank_bm25 · scikit-learn · Gradio

Hardware: single NVIDIA RTX A5000 (24 GB).

## Data

- [SciFact](https://github.com/allenai/scifact) (Wadden et al., 2020)
- [HealthVer](https://github.com/sarrouti/HealthVer)
- [Climate-FEVER](https://huggingface.co/datasets/tdiggelm/climate_fever)

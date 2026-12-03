# PolicyLens RAG Evaluation Report

- **Dataset:** `evals/dataset.jsonl` (35 queries: 28 bilingual in-scope + 7 out-of-scope abstention traps)
- **Mode:** Quantized CPU ONNX / local embeddings (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) + extractive synthesizer ($0.00 API cost)

| Configuration | HitRate@5 | Recall@5 | MRR@10 | CitationPrecision | AbstentionAcc | p50 (ms) | p95 (ms) | Est. Cloud $/1k req |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_only` | 0.8214 | 0.8036 | 0.6009 | 0.5536 | 0.6857 | 29.50 | 47.50 | $0.1051 |
| `hybrid_rrf` | 0.9643 | 0.9643 | 0.8152 | 0.8036 | 0.8857 | 45.91 | 106.44 | $0.1509 |
| `hybrid_rrf_rerank` | 1.0000 | 1.0000 | 0.9821 | 0.9583 | 1.0000 | 78.21 | 122.18 | $0.1825 |

## Paired Bootstrap 95% Confidence Intervals (`1,000` resamples, `seed=42`, `n=28` in-scope queries)

| Configuration / Comparison | HitRate@5 (Mean) | HitRate@5 95% CI | MRR@10 (Mean) | MRR@10 95% CI |
| :--- | :---: | :---: | :---: | :---: |
| `dense_only` | 0.8214 | `[0.6786, 0.9643]` | 0.6009 | `[0.4547, 0.7363]` |
| `hybrid_rrf` | 0.9643 | `[0.8929, 1.0000]` | 0.8152 | `[0.6919, 0.9224]` |
| `hybrid_rrf_rerank` | 1.0000 | `[1.0000, 1.0000]` | 0.9821 | `[0.9464, 1.0000]` |
| `Δ (hybrid_rrf - dense_only)` | +0.1429 | `[+0.0357, +0.2857]` | +0.2143 | `[+0.1298, +0.3048]` |
| `Δ (hybrid_rrf_rerank - dense_only)` | +0.1786 | `[+0.0357, +0.3214]` | +0.3812 | `[+0.2470, +0.5275]` |

## Per-Language Retrieval & Abstention Breakdown (`vi` vs `en`)

| Configuration | Language | Queries (In-Scope / Traps) | HitRate@5 | MRR@10 | AbstentionAcc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense_only` | `vi` | 18 (15 / 3) | 0.7333 | 0.4994 | 0.6111 |
| `dense_only` | `en` | 17 (13 / 4) | 0.9231 | 0.7179 | 0.7647 |
| `hybrid_rrf` | `vi` | 18 (15 / 3) | 0.9333 | 0.7417 | 0.8333 |
| `hybrid_rrf` | `en` | 17 (13 / 4) | 1.0000 | 0.9000 | 0.9412 |
| `hybrid_rrf_rerank` | `vi` | 18 (15 / 3) | 1.0000 | 1.0000 | 1.0000 |
| `hybrid_rrf_rerank` | `en` | 17 (13 / 4) | 1.0000 | 0.9615 | 1.0000 |

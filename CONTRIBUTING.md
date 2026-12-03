# Contributing

Thank you for contributing to **PolicyLens RAG**.

## Development Setup

```bash
# Prerequisites: Python 3.13+, Docker (optional for Qdrant Server smoke tests)
git clone https://github.com/bachiep/policylens-rag.git
cd policylens-rag
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
EMBEDDING_PROVIDER=hash pytest -q    # fast deterministic test suite without model downloads
```

## Workflow

1. **Open an Issue** describing the bug or feature.
2. **Create a branch** from `main`: `feat/issue-<n>-<slug>` or `fix/issue-<n>-<slug>`.
3. **Write tests** for any new ingestion, retrieval, or guardrail logic.
4. **Follow Conventional Commits**: `feat(retrieval): add cross-encoder reranking (#10)`.
5. **Verify locally** before pushing: `ruff check . && EMBEDDING_PROVIDER=hash pytest -q`.
6. **Open a Pull Request** referencing the issue: `Closes #<n>`.

## Code Standards

- Python 3.13, async FastAPI handlers, Pydantic v2 strict schemas.
- `ruff check .` with zero warnings.
- `EMBEDDING_PROVIDER=hash` is strictly for fast offline CI/unit tests; production and retrieval benchmarks use quantized ONNX `fastembed` (`paraphrase-multilingual-MiniLM-L12-v2`).
- Dual-layer abstention guardrails: pre-generation relevance/term-coverage check plus post-generation `CitationSpan` chunk-ID verification.

## Docker Smoke Tests

```bash
docker compose up -d --build qdrant api
curl -fsS http://127.0.0.1:8301/health
docker compose down -v
```

## Evaluation

```bash
python -m evals.run_eval                 # 35-query fastembed ONNX + BM25 RRF benchmark (do not override with hash)
LLM_PROVIDER=gemini python -m evals.run_eval  # end-to-end cloud LLM generation (requires API key)
```

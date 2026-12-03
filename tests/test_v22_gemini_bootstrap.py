"""Unit and integration tests for v2.2 Gemini Interactions API v1 and bootstrap evals."""

import json
from pathlib import Path

import httpx
import pytest
from evals.run_eval import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    compute_language_breakdown,
    compute_paired_bootstrap,
    run_benchmark,
)
from fastapi.testclient import TestClient

from policylens.api.main import create_app
from policylens.config import DEFAULT_GEMINI_MODEL, Settings, resolve_gemini_model
from policylens.generation.llm_client import (
    GEMINI_API_REVISION,
    GEMINI_INTERACTIONS_URL,
    GeminiLLMClient,
    LLMGenerationResult,
    build_llm_client,
)
from policylens.retrieval.models import RetrievedChunk


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="SEC-POL-07#c02",
        doc_id="SEC-POL-07",
        title="Data Classification & Encryption",
        domain="security",
        language="en",
        effective_date="2026-02-01",
        section_path="2. Encryption Standards",
        section_title="2. Encryption Standards",
        char_start=0,
        char_end=72,
        text="KMS master encryption keys rotate every 90 days and enforce TLS 1.3.",
        rerank_score=0.92,
    )


def test_resolve_gemini_model_and_build_llm_client_routing() -> None:
    assert DEFAULT_GEMINI_MODEL == "gemini-4-hydrogen"
    for legacy_or_placeholder in (
        None,
        "",
        "   ",
        "gpt-4o-mini",
        "gemini-1.5-pro",
        "gemini-1.5-flash",
        "gemini-2.0-flash",
        "gemini-2.5-flash",
        "gemini-3.5-flash",
        "gemini-3.7-flash",
        "models/gemini-2.0-flash",
    ):
        assert resolve_gemini_model(legacy_or_placeholder) == "gemini-4-hydrogen"

    assert resolve_gemini_model("gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"
    assert resolve_gemini_model("gemini-3.1-flash-lite") == "gemini-3.1-flash-lite"
    assert resolve_gemini_model("models/gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"
    assert resolve_gemini_model("gemini-4-hydrogen") == "gemini-4-hydrogen"

    default_gemini = build_llm_client(
        Settings(
            _env_file=None,
            llm_provider="gemini",
            gemini_api_key="gm-key-test",
            llm_model="gpt-4o-mini",
        )
    )
    assert isinstance(default_gemini, GeminiLLMClient)
    assert default_gemini.model_name == "gemini-4-hydrogen"

    legacy_gemini = build_llm_client(
        Settings(
            _env_file=None,
            llm_provider="gemini",
            gemini_api_key="gm-key-test",
            llm_model="gemini-2.0-flash",
        )
    )
    assert isinstance(legacy_gemini, GeminiLLMClient)
    assert legacy_gemini.model_name == "gemini-4-hydrogen"

    lite_gemini = build_llm_client(
        Settings(
            _env_file=None,
            llm_provider="gemini",
            gemini_api_key="gm-key-test",
            llm_model="gemini-3.5-flash-lite",
        )
    )
    assert isinstance(lite_gemini, GeminiLLMClient)
    assert lite_gemini.model_name == "gemini-3.5-flash-lite"


async def test_gemini_interactions_v1_client_request_and_response_parsing() -> None:
    secret_key = "AIzaSyTestSecretKeyDoNotLeak999"
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        if len(captured_requests) == 1:
            return httpx.Response(429, json={"error": {"message": "rate limited"}})

        return httpx.Response(
            200,
            json={
                "id": "inter_01",
                "status": "COMPLETED",
                "steps": [
                    {
                        "type": "thought",
                        "summary": [{"type": "text", "text": "Checking SEC-POL-07 context."}],
                    },
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "answer": (
                                            "KMS master keys rotate every 90 days with TLS 1.3 "
                                            "[SEC-POL-07#c02]."
                                        ),
                                        "cited_chunk_ids": ["SEC-POL-07#c02"],
                                    }
                                ),
                            }
                        ],
                    },
                ],
                "usage": {
                    "total_input_tokens": 218,
                    "total_output_tokens": 29,
                    "total_tokens": 247,
                },
            },
        )

    client = GeminiLLMClient(
        api_key=secret_key,
        model_name="gpt-4o-mini",
        max_retries=1,
        transport=httpx.MockTransport(handler),
    )
    assert client.model_name == "gemini-4-hydrogen"

    result = await client.generate(
        "How often must KMS master keys rotate under SEC-POL-07?",
        [_sample_chunk()],
    )

    assert len(captured_requests) == 2
    req = captured_requests[-1]
    assert str(req.url) == GEMINI_INTERACTIONS_URL
    assert "key=" not in str(req.url)
    assert secret_key not in str(req.url)
    assert req.headers["x-goog-api-key"] == secret_key
    assert req.headers["api-revision"] == GEMINI_API_REVISION
    assert req.headers["content-type"] == "application/json"

    payload = json.loads(req.content.decode("utf-8"))
    assert payload["model"] == "gemini-4-hydrogen"
    assert payload["store"] is False
    assert "temperature" not in payload
    assert "generation_config" not in payload
    assert isinstance(payload["system_instruction"], str) and payload["system_instruction"]
    assert "<context>" in payload["input"]
    assert payload["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "cited_chunk_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["answer", "cited_chunk_ids"],
        },
    }

    assert result.cited_chunk_ids == ["SEC-POL-07#c02"]
    assert "90 days" in result.answer
    assert result.prompt_tokens == 218
    assert result.completion_tokens == 29
    assert result.model_name == "gemini-4-hydrogen"


async def test_gemini_client_never_leaks_api_key_in_errors_and_retries_empty_steps() -> None:
    secret_key = "AIzaSySensitiveKeyValue777"
    auth_calls = {"count": 0}

    def auth_fail_handler(_: httpx.Request) -> httpx.Response:
        auth_calls["count"] += 1
        return httpx.Response(401, text=f"Invalid key {secret_key} rejected")

    bad_auth_client = GeminiLLMClient(
        api_key=secret_key,
        model_name="gemini-3.5-flash-lite",
        max_retries=2,
        transport=httpx.MockTransport(auth_fail_handler),
    )
    with pytest.raises(RuntimeError) as exc_info:
        await bad_auth_client.generate("Test query?", [_sample_chunk()])
    assert secret_key not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    # Non-transient 401 should not burn retry attempts.
    assert auth_calls["count"] == 1

    empty_calls = {"count": 0}

    def empty_then_valid_handler(_: httpx.Request) -> httpx.Response:
        empty_calls["count"] += 1
        if empty_calls["count"] == 1:
            return httpx.Response(200, json={"steps": [], "usage": {}})
        return httpx.Response(
            200,
            json={
                "steps": [
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "answer": "TLS 1.3 is enforced [SEC-POL-07#c02].",
                                        "cited_chunk_ids": ["SEC-POL-07#c02"],
                                    }
                                ),
                            }
                        ],
                    }
                ],
                "usage": {},
            },
        )

    retry_client = GeminiLLMClient(
        api_key=secret_key,
        model_name="gemini-3.5-flash-lite",
        max_retries=1,
        transport=httpx.MockTransport(empty_then_valid_handler),
    )
    recovered = await retry_client.generate("Which TLS version?", [_sample_chunk()])
    assert empty_calls["count"] == 2
    assert recovered.prompt_tokens > 0
    assert recovered.completion_tokens > 0
    assert recovered.model_name == "gemini-3.5-flash-lite"


def test_paired_bootstrap_ci_determinism_and_paired_deltas() -> None:
    vectors = {
        "dense_only": {
            "hit_rate_at_5": [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0] * 3 + [1.0, 0.0, 1.0, 1.0],
            "mrr_at_10": [0.5, 0.0, 0.5, 0.25, 1.0, 0.5, 0.0, 0.5] * 3 + [0.5, 0.0, 1.0, 0.5],
        },
        "hybrid_rrf": {
            "hit_rate_at_5": [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0] * 3 + [1.0, 1.0, 1.0, 1.0],
            "mrr_at_10": [1.0, 0.5, 1.0, 0.25, 1.0, 1.0, 0.5, 1.0] * 3 + [1.0, 0.5, 1.0, 1.0],
        },
        "hybrid_rrf_rerank": {
            "hit_rate_at_5": [1.0] * 28,
            "mrr_at_10": [1.0] * 27 + [0.5],
        },
    }

    first = compute_paired_bootstrap(vectors)
    second = compute_paired_bootstrap(vectors)
    assert first == second
    assert first["n_resamples"] == BOOTSTRAP_RESAMPLES == 1000
    assert first["seed"] == BOOTSTRAP_SEED == 42
    assert first["answerable_queries"] == 28

    for mode_name in ("dense_only", "hybrid_rrf", "hybrid_rrf_rerank"):
        for metric_key in ("hit_rate_at_5", "mrr_at_10"):
            entry = first["per_mode"][mode_name][metric_key]
            low, high = entry["ci95"]
            assert low <= entry["mean"] <= high

    rerank_delta = first["paired_deltas"]["hybrid_rrf_rerank_vs_dense_only"]
    assert rerank_delta["comparison"] == "hybrid_rrf_rerank - dense_only"
    assert rerank_delta["hit_rate_at_5_delta"] > 0.0
    assert rerank_delta["hit_rate_at_5_ci95"][0] > 0.0
    assert rerank_delta["mrr_at_10_delta"] > 0.0
    assert rerank_delta["mrr_at_10_ci95"][0] > 0.0


async def test_eval_language_breakdown_and_cloud_benchmark_preservation(tmp_path: Path) -> None:
    rows = [
        {
            "id": "Q1",
            "language": "vi",
            "is_unanswerable": False,
            "is_abstained": False,
            "hit_at_5": 1.0,
            "mrr": 1.0,
        },
        {
            "id": "Q2",
            "language": "vi",
            "is_unanswerable": True,
            "is_abstained": True,
            "hit_at_5": None,
            "mrr": None,
        },
        {
            "id": "Q3",
            "language": "en",
            "is_unanswerable": False,
            "is_abstained": False,
            "hit_at_5": 0.0,
            "mrr": 0.5,
        },
        {
            "id": "Q4",
            "language": "en",
            "is_unanswerable": True,
            "is_abstained": False,
            "hit_at_5": None,
            "mrr": None,
        },
    ]
    breakdown = compute_language_breakdown(rows)
    assert breakdown["vi"] == {
        "total_queries": 2,
        "answerable_queries": 1,
        "trap_queries": 1,
        "hit_rate_at_5": 1.0,
        "mrr_at_10": 1.0,
        "abstention_accuracy": 1.0,
    }
    assert breakdown["en"] == {
        "total_queries": 2,
        "answerable_queries": 1,
        "trap_queries": 1,
        "hit_rate_at_5": 0.0,
        "mrr_at_10": 0.5,
        "abstention_accuracy": 0.5,
    }

    mini_dataset = tmp_path / "mini_dataset.jsonl"
    raw_lines = Path("evals/dataset.jsonl").read_text(encoding="utf-8").splitlines()
    # Select 2 answerable (Q01 vi, Q03 en) + 2 traps (Q29 en, Q30 vi)
    selected = [raw_lines[0], raw_lines[2], raw_lines[28], raw_lines[29]]
    mini_dataset.write_text("\n".join(selected) + "\n", encoding="utf-8")
    out_dir = tmp_path / "results"

    local_results = await run_benchmark(
        dataset_path=mini_dataset,
        corpus_dir=Path("data/sample"),
        output_dir=out_dir,
        embedding_provider="hash",
        llm_provider="local",
    )
    assert len(local_results) == 3
    assert (out_dir / "benchmark_summary.json").exists()
    assert (out_dir / "benchmark_report.md").exists()
    assert not (out_dir / "cloud_gemini_summary.json").exists()

    class MockCloudGemini(GeminiLLMClient):
        def __init__(self) -> None:
            super().__init__(api_key="mock-key", model_name="gemini-4-hydrogen")

        async def generate(
            self, query: str, chunks: list[RetrievedChunk]
        ) -> LLMGenerationResult:
            top_id = chunks[0].chunk_id if chunks else ""
            return LLMGenerationResult(
                answer=f"Grounded policy synthesis [{top_id}].",
                cited_chunk_ids=[top_id] if top_id else [],
                prompt_tokens=150,
                completion_tokens=24,
                model_name=self.model_name,
            )

    await run_benchmark(
        dataset_path=mini_dataset,
        corpus_dir=Path("data/sample"),
        output_dir=out_dir,
        embedding_provider="hash",
        llm_provider="gemini",
        llm_client=MockCloudGemini(),
    )

    assert (out_dir / "cloud_gemini_summary.json").exists()
    assert (out_dir / "cloud_gemini_report.md").exists()

    baseline_json = json.loads((out_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    cloud_json = json.loads((out_dir / "cloud_gemini_summary.json").read_text(encoding="utf-8"))
    assert baseline_json["metadata"]["llm_provider"] == "local"
    assert cloud_json["metadata"]["llm_provider"] == "gemini"
    assert cloud_json["metadata"]["llm_model"] == "gemini-4-hydrogen"
    assert set(baseline_json["language_breakdown"]["hybrid_rrf_rerank"].keys()) == {"vi", "en"}

    settings = Settings(_env_file=None, qdrant_path=":memory:", embedding_provider="hash")
    app = create_app(settings=settings)
    with TestClient(app) as client:
        app.state.evals_results_dir = out_dir
        resp = client.get("/v1/evals/latest")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["paired_bootstrap"]["n_resamples"] == 1000
        assert "vi" in payload["language_breakdown"]["hybrid_rrf_rerank"]
        assert "gemini" in payload["cloud_benchmarks"]

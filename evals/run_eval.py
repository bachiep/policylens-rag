"""Automated evaluation harness comparing dense_only, hybrid_rrf, and hybrid_rrf_rerank."""

import asyncio
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from policylens.config import Settings
from policylens.generation.llm_client import (
    BaseLLMClient,
    LocalExtractiveLLMClient,
    build_llm_client,
)
from policylens.generation.schemas import QueryRequest
from policylens.generation.service import RagPipelineService
from policylens.ingestion.pipeline import IdempotentIngestionPipeline
from policylens.prompts.rag_qa_v1 import estimate_cost_usd
from policylens.retrieval.abstention import AbstentionGuard
from policylens.retrieval.bm25 import BM25Index
from policylens.retrieval.embeddings import build_embedding_provider
from policylens.retrieval.hybrid import HybridRetriever
from policylens.retrieval.reranker import LocalCrossScorerReranker
from policylens.retrieval.vector_store import QdrantVectorStore

EvalMode = Literal["dense_only", "hybrid_rrf", "hybrid_rrf_rerank"]
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42


@dataclass(frozen=True)
class EvalSample:
    """Single golden benchmark query loaded from evals/dataset.jsonl."""

    id: str
    category: str
    language: str
    query: str
    is_unanswerable: bool
    expected_doc_ids: list[str]
    expected_chunk_ids: list[str]
    expected_keywords: list[str]


@dataclass(frozen=True)
class ModeBenchmarkMetrics:
    """Aggregated retrieval, faithfulness, safety, latency, and cost metrics for one mode."""

    mode: str
    total_queries: int
    answerable_queries: int
    trap_queries: int
    hit_rate_at_5: float
    recall_at_5: float
    mrr_at_10: float
    citation_precision: float
    keyword_recall: float
    abstention_accuracy: float
    trap_abstention_recall: float
    false_abstention_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_total_tokens: float
    est_cloud_cost_per_1k_usd: float
    hit_rate_at_5_ci95: list[float] = field(default_factory=list)
    mrr_at_10_ci95: list[float] = field(default_factory=list)
    by_language: dict[str, dict[str, float | int]] = field(default_factory=dict)


def load_eval_dataset(path: Path = Path("evals/dataset.jsonl")) -> list[EvalSample]:
    """Load JSONL evaluation samples from disk."""
    samples: list[EvalSample] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        samples.append(
            EvalSample(
                id=str(item["id"]),
                category=str(item["category"]),
                language=str(item["language"]),
                query=str(item["query"]),
                is_unanswerable=bool(item["is_unanswerable"]),
                expected_doc_ids=list(item.get("expected_doc_ids", [])),
                expected_chunk_ids=list(item.get("expected_chunk_ids", [])),
                expected_keywords=list(item.get("expected_keywords", [])),
            )
        )
    return samples


def compute_paired_bootstrap(
    mode_vectors: dict[str, dict[str, list[float]]],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute deterministic paired bootstrap 95% CIs per mode and vs dense_only."""
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1.")

    modes = list(mode_vectors.keys())
    if not modes:
        return {}

    n_queries = len(mode_vectors[modes[0]]["hit_rate_at_5"])
    if n_queries == 0:
        return {}

    for mode in modes:
        if (
            len(mode_vectors[mode]["hit_rate_at_5"]) != n_queries
            or len(mode_vectors[mode]["mrr_at_10"]) != n_queries
        ):
            raise ValueError(f"Mismatched answerable query vector length for mode '{mode}'.")

    rng = random.Random(seed)
    sampled_hits: dict[str, list[float]] = {m: [] for m in modes}
    sampled_mrrs: dict[str, list[float]] = {m: [] for m in modes}

    delta_specs = [
        ("hybrid_rrf_vs_dense_only", "hybrid_rrf", "dense_only"),
        ("hybrid_rrf_rerank_vs_dense_only", "hybrid_rrf_rerank", "dense_only"),
    ]
    active_deltas = [
        (key, lhs, rhs)
        for key, lhs, rhs in delta_specs
        if lhs in mode_vectors and rhs in mode_vectors
    ]
    sampled_hit_deltas: dict[str, list[float]] = {key: [] for key, _, _ in active_deltas}
    sampled_mrr_deltas: dict[str, list[float]] = {key: [] for key, _, _ in active_deltas}

    for _ in range(n_resamples):
        indices = [rng.randrange(n_queries) for _ in range(n_queries)]
        iter_hit_mean: dict[str, float] = {}
        iter_mrr_mean: dict[str, float] = {}
        for mode in modes:
            h_vec = mode_vectors[mode]["hit_rate_at_5"]
            r_vec = mode_vectors[mode]["mrr_at_10"]
            h_mean = sum(h_vec[idx] for idx in indices) / n_queries
            r_mean = sum(r_vec[idx] for idx in indices) / n_queries
            sampled_hits[mode].append(h_mean)
            sampled_mrrs[mode].append(r_mean)
            iter_hit_mean[mode] = h_mean
            iter_mrr_mean[mode] = r_mean

        for key, lhs, rhs in active_deltas:
            sampled_hit_deltas[key].append(iter_hit_mean[lhs] - iter_hit_mean[rhs])
            sampled_mrr_deltas[key].append(iter_mrr_mean[lhs] - iter_mrr_mean[rhs])

    def _ci95(values: list[float]) -> list[float]:
        low, high = np.percentile(values, [2.5, 97.5])
        return [round(float(low), 4), round(float(high), 4)]

    per_mode: dict[str, Any] = {}
    for mode in modes:
        h_vec = mode_vectors[mode]["hit_rate_at_5"]
        r_vec = mode_vectors[mode]["mrr_at_10"]
        per_mode[mode] = {
            "hit_rate_at_5": {
                "mean": round(float(np.mean(h_vec)), 4),
                "ci95": _ci95(sampled_hits[mode]),
            },
            "mrr_at_10": {
                "mean": round(float(np.mean(r_vec)), 4),
                "ci95": _ci95(sampled_mrrs[mode]),
            },
        }

    paired_deltas: dict[str, Any] = {}
    for key, lhs, rhs in active_deltas:
        lhs_hit = float(np.mean(mode_vectors[lhs]["hit_rate_at_5"]))
        rhs_hit = float(np.mean(mode_vectors[rhs]["hit_rate_at_5"]))
        lhs_mrr = float(np.mean(mode_vectors[lhs]["mrr_at_10"]))
        rhs_mrr = float(np.mean(mode_vectors[rhs]["mrr_at_10"]))
        paired_deltas[key] = {
            "comparison": f"{lhs} - {rhs}",
            "hit_rate_at_5_delta": round(lhs_hit - rhs_hit, 4),
            "hit_rate_at_5_ci95": _ci95(sampled_hit_deltas[key]),
            "mrr_at_10_delta": round(lhs_mrr - rhs_mrr, 4),
            "mrr_at_10_ci95": _ci95(sampled_mrr_deltas[key]),
        }

    return {
        "n_resamples": n_resamples,
        "seed": seed,
        "confidence_level": 0.95,
        "answerable_queries": n_queries,
        "per_mode": per_mode,
        "paired_deltas": paired_deltas,
    }


def compute_language_breakdown(
    mode_rows: list[dict[str, Any]],
    exact_mrr_by_id: dict[str, float] | None = None,
) -> dict[str, dict[str, float | int]]:
    """Compute per-language (vi vs en) HitRate@5, MRR@10, AbstentionAcc, and query counts."""
    languages: list[str] = []
    for preferred in ("vi", "en"):
        if any(row.get("language") == preferred for row in mode_rows):
            languages.append(preferred)
    for row in mode_rows:
        lang = str(row.get("language", "")).strip()
        if lang and lang not in languages:
            languages.append(lang)

    breakdown: dict[str, dict[str, float | int]] = {}
    for lang in languages:
        lang_rows = [r for r in mode_rows if r.get("language") == lang]
        ans_rows = [r for r in lang_rows if not r.get("is_unanswerable")]
        trap_rows = [r for r in lang_rows if r.get("is_unanswerable")]

        hits = [float(r["hit_at_5"]) for r in ans_rows if r.get("hit_at_5") is not None]
        mrrs = [
            (
                exact_mrr_by_id[str(r["id"])]
                if exact_mrr_by_id and str(r.get("id")) in exact_mrr_by_id
                else float(r["mrr"])
            )
            for r in ans_rows
            if r.get("mrr") is not None
        ]
        abstention_correct = sum(
            1
            for r in lang_rows
            if (bool(r.get("is_unanswerable")) and bool(r.get("is_abstained")))
            or (not bool(r.get("is_unanswerable")) and not bool(r.get("is_abstained")))
        )
        n_total = max(1, len(lang_rows))
        breakdown[lang] = {
            "total_queries": len(lang_rows),
            "answerable_queries": len(ans_rows),
            "trap_queries": len(trap_rows),
            "hit_rate_at_5": round(float(np.mean(hits)) if hits else 0.0, 4),
            "mrr_at_10": round(float(np.mean(mrrs)) if mrrs else 0.0, 4),
            "abstention_accuracy": round(abstention_correct / n_total, 4),
        }
    return breakdown


async def _retrieve_top_10(
    service: RagPipelineService,
    query: str,
    mode: EvalMode,
) -> list[str]:
    if mode == "dense_only":
        hits = await service.retriever.retrieve(query, mode="dense_only", top_k=10)
    elif mode == "hybrid_rrf":
        hits = await service.retriever.retrieve(query, mode="hybrid_rrf", top_k=10)
    else:
        fused = await service.retriever.retrieve(query, mode="hybrid_rrf", top_k=15)
        hits = await service.reranker.rerank(query, fused, top_k=10)
    return [c.chunk_id for c in hits]


async def _evaluate_mode(
    service: RagPipelineService,
    samples: list[EvalSample],
    mode: EvalMode,
    cost_reference_model: str = "gpt-4o-mini",
) -> tuple[ModeBenchmarkMetrics, list[dict[str, Any]], dict[str, list[float]]]:
    hits_at_5: list[float] = []
    recalls_at_5: list[float] = []
    mrrs_at_10: list[float] = []
    exact_mrr_by_id: dict[str, float] = {}
    citation_precisions: list[float] = []
    keyword_recalls: list[float] = []
    abstention_correct = 0
    trap_correct = 0
    false_abstentions = 0
    latencies_ms: list[float] = []
    total_tokens_list: list[int] = []
    cloud_costs: list[float] = []
    per_query_rows: list[dict[str, Any]] = []

    answerable_samples = [s for s in samples if not s.is_unanswerable]
    trap_samples = [s for s in samples if s.is_unanswerable]

    for sample in samples:
        started = time.perf_counter()
        top_10_ids = await _retrieve_top_10(service, sample.query, mode)
        answer = await service.answer_query(
            QueryRequest(query=sample.query, top_k=4, retrieval_mode=mode)
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        latencies_ms.append(elapsed_ms)
        total_tokens_list.append(answer.usage.total_tokens)
        cloud_costs.append(
            estimate_cost_usd(
                answer.usage.prompt_tokens,
                answer.usage.completion_tokens,
                model_name=cost_reference_model,
            )
        )

        if sample.is_unanswerable:
            if answer.is_abstained:
                abstention_correct += 1
                trap_correct += 1
            per_query_rows.append(
                {
                    "id": sample.id,
                    "mode": mode,
                    "category": sample.category,
                    "language": sample.language,
                    "query": sample.query,
                    "is_unanswerable": True,
                    "is_abstained": answer.is_abstained,
                    "confidence_score": answer.confidence_score,
                    "hit_at_5": None,
                    "mrr": None,
                    "citation_precision": None,
                    "passed": answer.is_abstained,
                    "latency_ms": round(elapsed_ms, 2),
                }
            )
            continue

        # Answerable query retrieval metrics
        expected_set = set(sample.expected_chunk_ids)
        top_5_ids = top_10_ids[:5]
        matched_5 = len(expected_set & set(top_5_ids))
        hit_5 = 1.0 if matched_5 > 0 else 0.0
        hits_at_5.append(hit_5)
        recalls_at_5.append(matched_5 / max(1, len(expected_set)))

        rr = 0.0
        for rank, cid in enumerate(top_10_ids, start=1):
            if cid in expected_set:
                rr = 1.0 / rank
                break
        mrrs_at_10.append(rr)
        exact_mrr_by_id[sample.id] = rr

        if answer.is_abstained:
            false_abstentions += 1
            cite_prec = 0.0
            kw_rec = 0.0
            citation_precisions.append(0.0)
            keyword_recalls.append(0.0)
        else:
            abstention_correct += 1
            if answer.citations:
                valid_cites = sum(
                    1
                    for cite in answer.citations
                    if cite.chunk_id in expected_set or cite.doc_id in sample.expected_doc_ids
                )
                cite_prec = valid_cites / len(answer.citations)
                citation_precisions.append(cite_prec)
            else:
                cite_prec = 0.0
                citation_precisions.append(0.0)

            combined_evidence = (
                answer.answer + " " + " ".join(c.quote for c in answer.citations)
            ).lower()
            if sample.expected_keywords:
                kw_hits = sum(
                    1 for kw in sample.expected_keywords if kw.lower() in combined_evidence
                )
                kw_rec = kw_hits / len(sample.expected_keywords)
                keyword_recalls.append(kw_rec)
            else:
                kw_rec = 1.0
                keyword_recalls.append(1.0)

        per_query_rows.append(
            {
                "id": sample.id,
                "mode": mode,
                "category": sample.category,
                "language": sample.language,
                "query": sample.query,
                "is_unanswerable": False,
                "is_abstained": answer.is_abstained,
                "confidence_score": answer.confidence_score,
                "hit_at_5": hit_5,
                "mrr": round(rr, 4),
                "citation_precision": round(cite_prec, 4),
                "keyword_recall": round(kw_rec, 4),
                "top_retrieved": top_5_ids[:3],
                "expected_chunk_ids": sample.expected_chunk_ids,
                "passed": bool(not answer.is_abstained and hit_5 > 0.0),
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    n_ans = max(1, len(answerable_samples))
    n_trap = max(1, len(trap_samples))
    n_total = max(1, len(samples))

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    avg_cost_per_1k = float(np.mean(cloud_costs)) * 1000.0
    by_language = compute_language_breakdown(per_query_rows, exact_mrr_by_id=exact_mrr_by_id)

    summary = ModeBenchmarkMetrics(
        mode=mode,
        total_queries=len(samples),
        answerable_queries=len(answerable_samples),
        trap_queries=len(trap_samples),
        hit_rate_at_5=round(float(np.mean(hits_at_5)), 4),
        recall_at_5=round(float(np.mean(recalls_at_5)), 4),
        mrr_at_10=round(float(np.mean(mrrs_at_10)), 4),
        citation_precision=round(float(np.mean(citation_precisions)), 4),
        keyword_recall=round(float(np.mean(keyword_recalls)), 4),
        abstention_accuracy=round(abstention_correct / n_total, 4),
        trap_abstention_recall=round(trap_correct / n_trap, 4),
        false_abstention_rate=round(false_abstentions / n_ans, 4),
        p50_latency_ms=round(p50, 2),
        p95_latency_ms=round(p95, 2),
        avg_total_tokens=round(float(np.mean(total_tokens_list)), 1),
        est_cloud_cost_per_1k_usd=round(avg_cost_per_1k, 4),
        by_language=by_language,
    )
    vectors = {
        "hit_rate_at_5": hits_at_5,
        "mrr_at_10": mrrs_at_10,
    }
    return summary, per_query_rows, vectors


async def run_benchmark(
    dataset_path: Path = Path("evals/dataset.jsonl"),
    corpus_dir: Path = Path("data/sample"),
    output_dir: Path | None = Path("evals/results"),
    embedding_provider: str | None = None,
    llm_provider: str | None = None,
    llm_client: BaseLLMClient | None = None,
    env_file: str | Path | None = None,
) -> list[ModeBenchmarkMetrics]:
    """Run all 3 retrieval configurations against the benchmark dataset in memory."""
    samples = load_eval_dataset(dataset_path)

    requested_llm_provider = llm_provider or os.getenv("LLM_PROVIDER", "local")
    effective_env_file: str | Path | None = env_file
    if effective_env_file is None and requested_llm_provider != "local" and Path(".env").exists():
        effective_env_file = ".env"

    overrides: dict[str, Any] = {
        "_env_file": effective_env_file,
        "qdrant_path": ":memory:",
    }
    if embedding_provider is not None:
        overrides["embedding_provider"] = embedding_provider
    if llm_provider is not None:
        overrides["llm_provider"] = llm_provider

    settings = Settings(**overrides)
    embedder = build_embedding_provider(settings)
    store = QdrantVectorStore(settings=settings, embedder=embedder)

    try:
        pipeline = IdempotentIngestionPipeline(
            store=store,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        pipeline.ingest_directory(corpus_dir)

        retriever = HybridRetriever(
            embedder=embedder,
            vector_store=store,
            bm25_index=BM25Index(),
            rrf_k=settings.rrf_k,
            top_k_dense=settings.top_k_dense,
            top_k_sparse=settings.top_k_sparse,
        )
        retriever.sync_bm25_from_store()

        if llm_client is not None:
            active_llm = llm_client
        elif settings.llm_provider == "local":
            active_llm = LocalExtractiveLLMClient()
        else:
            active_llm = build_llm_client(settings)
            if isinstance(active_llm, LocalExtractiveLLMClient):
                raise RuntimeError(
                    f"LLM_PROVIDER='{settings.llm_provider}' requires an API key / endpoint "
                    "configured in environment or .env to run cloud evaluation."
                )

        cost_ref_model = (
            "gpt-4o-mini"
            if active_llm.model_name.startswith("local-")
            else active_llm.model_name
        )

        service = RagPipelineService(
            settings=settings,
            retriever=retriever,
            reranker=LocalCrossScorerReranker(),
            abstention_guard=AbstentionGuard(score_threshold=settings.abstention_threshold),
            llm_client=active_llm,
        )

        modes: tuple[EvalMode, ...] = ("dense_only", "hybrid_rrf", "hybrid_rrf_rerank")
        # Warm up dense embedding model once so cold start does not skew dense_only latency.
        await embedder.embed_query("warmup")
        raw_results: list[ModeBenchmarkMetrics] = []
        all_per_query: list[dict[str, Any]] = []
        mode_vectors: dict[str, dict[str, list[float]]] = {}

        for mode in modes:
            metrics, mode_rows, vectors = await _evaluate_mode(
                service,
                samples,
                mode,
                cost_reference_model=cost_ref_model,
            )
            raw_results.append(metrics)
            all_per_query.extend(mode_rows)
            mode_vectors[mode] = vectors

        paired_bootstrap = compute_paired_bootstrap(
            mode_vectors,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        results: list[ModeBenchmarkMetrics] = []
        language_breakdown: dict[str, dict[str, dict[str, float | int]]] = {}
        per_mode_boot = paired_bootstrap.get("per_mode", {})
        for r in raw_results:
            m_boot = per_mode_boot.get(r.mode, {})
            enriched = replace(
                r,
                hit_rate_at_5_ci95=list(m_boot.get("hit_rate_at_5", {}).get("ci95", [])),
                mrr_at_10_ci95=list(m_boot.get("mrr_at_10", {}).get("ci95", [])),
            )
            results.append(enriched)
            language_breakdown[r.mode] = enriched.by_language

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            embedder_label = getattr(embedder, "model_name", embedder.embedder_id)
            metadata_payload = {
                "generated_at": datetime.now(UTC).isoformat(),
                "embedding_provider": settings.embedding_provider,
                "embedding_model": embedder_label,
                "embedding_dim": embedder.dimension,
                "llm_provider": settings.llm_provider,
                "llm_model": active_llm.model_name,
                "abstention_threshold": settings.abstention_threshold,
                "dataset_queries": len(samples),
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "bootstrap_seed": BOOTSTRAP_SEED,
            }
            summary_payload = {
                "modes": [asdict(r) for r in results],
                "paired_bootstrap": paired_bootstrap,
                "language_breakdown": language_breakdown,
                "metadata": metadata_payload,
            }
            report_text = format_markdown_report(
                results,
                embedder_label=embedder_label,
                paired_bootstrap=paired_bootstrap,
                llm_provider=settings.llm_provider,
                llm_model=active_llm.model_name,
            )

            json_path = output_dir / "benchmark_summary.json"
            md_path = output_dir / "benchmark_report.md"
            per_query_path = output_dir / "per_query_results.json"
            metadata_path = output_dir / "eval_metadata.json"

            if settings.llm_provider != "local":
                cloud_slug = settings.llm_provider.lower()
                cloud_json_path = output_dir / f"cloud_{cloud_slug}_summary.json"
                cloud_md_path = output_dir / f"cloud_{cloud_slug}_report.md"
                cloud_json_path.write_text(
                    json.dumps(summary_payload, indent=2),
                    encoding="utf-8",
                )
                cloud_md_path.write_text(report_text, encoding="utf-8")

            if settings.llm_provider == "local" or not json_path.exists():
                json_path.write_text(
                    json.dumps(summary_payload, indent=2),
                    encoding="utf-8",
                )
                per_query_path.write_text(
                    json.dumps(all_per_query, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                metadata_path.write_text(
                    json.dumps(metadata_payload, indent=2),
                    encoding="utf-8",
                )
                md_path.write_text(report_text, encoding="utf-8")

        return results
    finally:
        store.close()


def format_markdown_report(
    results: list[ModeBenchmarkMetrics],
    embedder_label: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    paired_bootstrap: dict[str, Any] | None = None,
    llm_provider: str = "local",
    llm_model: str = "local-extractive-v1",
) -> str:
    """Format benchmark results, paired bootstrap 95% CIs, and VI/EN breakdown into Markdown."""
    llm_desc = (
        "extractive synthesizer ($0.00 API cost)"
        if llm_provider == "local"
        else f"cloud LLM `{llm_provider}` (`{llm_model}`)"
    )
    lines = [
        "# PolicyLens RAG Evaluation Report",
        "",
        (
            f"- **Dataset:** `evals/dataset.jsonl` ({results[0].total_queries} queries: "
            f"{results[0].answerable_queries} bilingual in-scope + "
            f"{results[0].trap_queries} out-of-scope abstention traps)"
        ),
        f"- **Mode:** Quantized CPU ONNX / local embeddings (`{embedder_label}`) + {llm_desc}",
        "",
        (
            "| Configuration | HitRate@5 | Recall@5 | MRR@10 | CitationPrecision | "
            "AbstentionAcc | p50 (ms) | p95 (ms) | Est. Cloud $/1k req |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.mode}` | {r.hit_rate_at_5:.4f} | {r.recall_at_5:.4f} | "
            f"{r.mrr_at_10:.4f} | {r.citation_precision:.4f} | "
            f"{r.abstention_accuracy:.4f} | {r.p50_latency_ms:.2f} | "
            f"{r.p95_latency_ms:.2f} | ${r.est_cloud_cost_per_1k_usd:.4f} |"
        )

    has_ci = any(r.hit_rate_at_5_ci95 and r.mrr_at_10_ci95 for r in results)
    if has_ci or paired_bootstrap:
        n_boot = (
            paired_bootstrap.get("n_resamples", BOOTSTRAP_RESAMPLES)
            if paired_bootstrap
            else BOOTSTRAP_RESAMPLES
        )
        seed_boot = (
            paired_bootstrap.get("seed", BOOTSTRAP_SEED)
            if paired_bootstrap
            else BOOTSTRAP_SEED
        )
        lines.extend(
            [
                "",
                (
                    f"## Paired Bootstrap 95% Confidence Intervals "
                    f"(`{n_boot:,}` resamples, `seed={seed_boot}`, "
                    f"`n={results[0].answerable_queries}` in-scope queries)"
                ),
                "",
                (
                    "| Configuration / Comparison | HitRate@5 (Mean) | "
                    "HitRate@5 95% CI | MRR@10 (Mean) | MRR@10 95% CI |"
                ),
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in results:
            h_ci = (
                f"[{r.hit_rate_at_5_ci95[0]:.4f}, {r.hit_rate_at_5_ci95[1]:.4f}]"
                if len(r.hit_rate_at_5_ci95) == 2
                else "N/A"
            )
            m_ci = (
                f"[{r.mrr_at_10_ci95[0]:.4f}, {r.mrr_at_10_ci95[1]:.4f}]"
                if len(r.mrr_at_10_ci95) == 2
                else "N/A"
            )
            lines.append(
                f"| `{r.mode}` | {r.hit_rate_at_5:.4f} | `{h_ci}` | "
                f"{r.mrr_at_10:.4f} | `{m_ci}` |"
            )
        if paired_bootstrap and paired_bootstrap.get("paired_deltas"):
            for delta_info in paired_bootstrap["paired_deltas"].values():
                comp = delta_info["comparison"]
                h_delta = delta_info["hit_rate_at_5_delta"]
                h_ci_vals = delta_info["hit_rate_at_5_ci95"]
                m_delta = delta_info["mrr_at_10_delta"]
                m_ci_vals = delta_info["mrr_at_10_ci95"]
                lines.append(
                    f"| `Δ ({comp})` | {h_delta:+.4f} | "
                    f"`[{h_ci_vals[0]:+.4f}, {h_ci_vals[1]:+.4f}]` | "
                    f"{m_delta:+.4f} | `[{m_ci_vals[0]:+.4f}, {m_ci_vals[1]:+.4f}]` |"
                )

    if any(r.by_language for r in results):
        lines.extend(
            [
                "",
                "## Per-Language Retrieval & Abstention Breakdown (`vi` vs `en`)",
                "",
                (
                    "| Configuration | Language | Queries (In-Scope / Traps) | "
                    "HitRate@5 | MRR@10 | AbstentionAcc |"
                ),
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in results:
            for lang, stats in r.by_language.items():
                lines.append(
                    f"| `{r.mode}` | `{lang}` | "
                    f"{int(stats['total_queries'])} "
                    f"({int(stats['answerable_queries'])} / {int(stats['trap_queries'])}) | "
                    f"{float(stats['hit_rate_at_5']):.4f} | "
                    f"{float(stats['mrr_at_10']):.4f} | "
                    f"{float(stats['abstention_accuracy']):.4f} |"
                )

    return "\n".join(lines) + "\n"


def main() -> None:
    results = asyncio.run(run_benchmark())
    provider = os.getenv("LLM_PROVIDER", "local").strip().lower() or "local"
    summary_file = (
        f"cloud_{provider}_summary.json"
        if provider != "local"
        else "benchmark_summary.json"
    )
    summary_path = Path("evals/results") / summary_file
    paired_bootstrap: dict[str, Any] | None = None
    embedder_label = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    llm_model = "local-extractive-v1"
    if summary_path.exists():
        loaded = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            paired_bootstrap = loaded.get("paired_bootstrap")
            meta = loaded.get("metadata", {})
            embedder_label = str(meta.get("embedding_model", embedder_label))
            llm_model = str(meta.get("llm_model", llm_model))
    print(
        format_markdown_report(
            results,
            embedder_label=embedder_label,
            paired_bootstrap=paired_bootstrap,
            llm_provider=provider,
            llm_model=llm_model,
        )
    )


if __name__ == "__main__":
    main()

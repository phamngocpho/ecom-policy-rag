import argparse
import json
import math
import time
import unicodedata
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ecom_rag.api.dependencies import build_chat_pipeline
from ecom_rag.config import get_settings
from ecom_rag.generation.pipeline import RAGChatPipeline
from ecom_rag.ingestion.metadata import EffectiveStatus, PolicyChunk, SourceType
from ecom_rag.retrieval.hybrid import reciprocal_rank_fusion
from ecom_rag.retrieval.precedence import apply_source_precedence
from ecom_rag.retrieval.vector_store import MetadataFilter, RetrievedChunk


class ExpectedSource(BaseModel):
    source_name: str
    article: str | None = None
    section: str | None = None


class GoldenQuestion(BaseModel):
    id: str
    question: str
    ground_truth: str
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    filters: dict[str, str] | None = None
    expect_no_context: bool = False


class QuestionEvalResult(BaseModel):
    id: str
    question: str
    ground_truth: str
    answer: str
    contexts: list[str]
    has_context: bool
    expect_no_context: bool
    abstention_correct: bool | None = None
    recall_at_k: dict[int, float | None] = Field(default_factory=dict)
    hit_at_k: dict[int, float | None] = Field(default_factory=dict)
    reciprocal_rank: float | None = None
    top_source: str | None = None
    latency_ms: float = 0.0
    total_tokens: int | None = None


class EvalReport(BaseModel):
    total_questions: int
    recall_at_k: dict[int, float]
    hit_at_k: dict[int, float] = Field(default_factory=dict)
    mrr: float | None = None
    abstention_accuracy: float | None = None
    faithfulness: float | None = None
    avg_latency_ms: float | None = None
    results: list[QuestionEvalResult]


class MethodBenchmark(BaseModel):
    method: str
    questions_evaluated: int
    hit_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    mrr: float
    avg_latency_ms: float


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip().lower()
    return " ".join(normalized.split())


def load_golden_questions(path: Path) -> list[GoldenQuestion]:
    questions: list[GoldenQuestion] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        questions.append(GoldenQuestion.model_validate(json.loads(line)))
    return questions


def matches_expected_source(chunk: PolicyChunk, expected: ExpectedSource) -> bool:
    expected_name = normalize_text(expected.source_name)
    actual_name = normalize_text(chunk.source_name)
    name_matches = expected_name in actual_name or actual_name in expected_name
    if not name_matches:
        return False
    if expected.article is not None:
        return (
            chunk.article is not None
            and normalize_text(chunk.article) == normalize_text(expected.article)
        )
    if expected.section is not None:
        if chunk.section is None:
            return False
        exp_sec = normalize_text(expected.section)
        act_sec = normalize_text(chunk.section)
        return act_sec == exp_sec or act_sec.startswith(f"{exp_sec}.")
    return True


def compute_recall_at_k(
    retrieved_chunks: list[PolicyChunk],
    expected_sources: list[ExpectedSource],
    k: int,
) -> float | None:
    if not expected_sources:
        return None
    top_chunks = retrieved_chunks[:k]
    hits = sum(
        1
        for expected in expected_sources
        if any(matches_expected_source(chunk, expected) for chunk in top_chunks)
    )
    return hits / len(expected_sources)


def compute_hit_at_k(
    retrieved_chunks: list[PolicyChunk],
    expected_sources: list[ExpectedSource],
    k: int,
) -> float | None:
    if not expected_sources:
        return None
    top_chunks = retrieved_chunks[:k]
    matched = any(
        matches_expected_source(chunk, expected)
        for expected in expected_sources
        for chunk in top_chunks
    )
    return 1.0 if matched else 0.0


def compute_reciprocal_rank(
    retrieved_chunks: list[PolicyChunk],
    expected_sources: list[ExpectedSource],
) -> float | None:
    if not expected_sources:
        return None
    for rank, chunk in enumerate(retrieved_chunks, start=1):
        if any(matches_expected_source(chunk, expected) for expected in expected_sources):
            return 1.0 / rank
    return 0.0


def _format_chunk_source(chunk: PolicyChunk) -> str:
    if chunk.article:
        return f"{chunk.source_name} (art.{chunk.article})"
    if chunk.section:
        return f"{chunk.source_name} (sec.{chunk.section})"
    return chunk.source_name


def _build_metadata_filter(raw_filters: dict[str, str] | None) -> MetadataFilter | None:
    if not raw_filters:
        return None
    status_val = raw_filters.get("effective_status")
    source_val = raw_filters.get("source_type")
    if not status_val and not source_val:
        return None
    return MetadataFilter(
        effective_status=EffectiveStatus(status_val) if status_val else None,
        source_type=SourceType(source_val) if source_val else None,
    )


def strip_disclaimer(text: str, disclaimer: str) -> str:
    if not disclaimer:
        return text.strip()
    return text.replace(disclaimer, "").strip()


def build_ragas_samples(
    results: list[QuestionEvalResult],
    disclaimer: str = "",
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for item in results:
        if item.expect_no_context or not item.contexts:
            continue
        samples.append(
            {
                "user_input": item.question,
                "response": strip_disclaimer(item.answer, disclaimer),
                "retrieved_contexts": item.contexts,
                "reference": item.ground_truth,
            }
        )
    return samples


def _build_ragas_llm():
    from openai import OpenAI
    from ragas.llms import llm_factory

    from ecom_rag.generation.llm_client import PROVIDER_BASE_URLS

    settings = get_settings()
    provider = settings.llm_provider.strip().lower()
    base_url = settings.llm_base_url or PROVIDER_BASE_URLS.get(provider)
    api_key = settings.llm_api_key
    if provider == "xai":
        api_key = settings.xai_api_key or settings.llm_api_key
    elif provider == "groq":
        api_key = settings.groq_api_key or settings.llm_api_key
    client = OpenAI(api_key=api_key, base_url=base_url)
    return llm_factory(settings.llm_model_name, client=client, max_tokens=8192)


def evaluate_faithfulness_with_ragas(samples: list[dict[str, Any]]) -> float | None:
    if not samples:
        return None
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import Faithfulness

    dataset = EvaluationDataset.from_list(samples)
    eval_result = evaluate(dataset=dataset, metrics=[Faithfulness()], llm=_build_ragas_llm())
    scores = eval_result["faithfulness"]
    if isinstance(scores, list):
        valid = [float(val) for val in scores if val is not None and not math.isnan(float(val))]
        return round(sum(valid) / len(valid), 4) if valid else None
    return round(float(scores), 4)


def _mean_optional(values: list[float | None]) -> float:
    valid = [val for val in values if val is not None]
    return round(sum(valid) / len(valid), 4) if valid else 0.0


def run_evaluation(
    questions: list[GoldenQuestion],
    chat_pipeline: RAGChatPipeline,
    k_values: list[int] | None = None,
    use_ragas: bool = True,
    retrieval_only: bool = False,
) -> EvalReport:
    resolved_k = sorted(set(k_values or [1, 5, 10, 30]))
    max_k = max(resolved_k)
    per_question: list[QuestionEvalResult] = []

    for item in questions:
        metadata_filter = _build_metadata_filter(item.filters)
        start = time.perf_counter()

        if retrieval_only:
            candidates = chat_pipeline.retrieval_pipeline.retrieve(
                query=item.question,
                metadata_filter=metadata_filter,
                top_k=max_k,
            )
            answer = ""
            has_context = len(candidates) > 0
            total_tokens = None
        else:
            candidates = chat_pipeline.retrieval_pipeline.retrieve(
                query=item.question,
                metadata_filter=metadata_filter,
                top_k=max_k,
            )
            chat_result = chat_pipeline.answer(
                query=item.question,
                metadata_filter=metadata_filter,
                top_k=min(chat_pipeline.retrieval_pipeline.rerank_top_k, max_k),
            )
            answer = chat_result.answer
            has_context = chat_result.has_context
            total_tokens = chat_result.usage.total_tokens if chat_result.usage else None

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)
        retrieved_chunks = [candidate.chunk for candidate in candidates]

        recalls = {
            k: compute_recall_at_k(retrieved_chunks, item.expected_sources, k)
            for k in resolved_k
        }
        hits = {
            k: compute_hit_at_k(retrieved_chunks, item.expected_sources, k)
            for k in resolved_k
        }
        rr = compute_reciprocal_rank(retrieved_chunks, item.expected_sources)
        abstention_correct = (not has_context) if item.expect_no_context else None
        top_source = _format_chunk_source(retrieved_chunks[0]) if retrieved_chunks else None

        per_question.append(
            QuestionEvalResult(
                id=item.id,
                question=item.question,
                ground_truth=item.ground_truth,
                answer=answer,
                contexts=[chunk.text for chunk in retrieved_chunks[:5]],
                has_context=has_context,
                expect_no_context=item.expect_no_context,
                abstention_correct=abstention_correct,
                recall_at_k=recalls,
                hit_at_k=hits,
                reciprocal_rank=rr,
                top_source=top_source,
                latency_ms=elapsed_ms,
                total_tokens=total_tokens,
            )
        )

    mean_recalls = {
        k: _mean_optional([res.recall_at_k.get(k) for res in per_question]) for k in resolved_k
    }
    mean_hits = {
        k: _mean_optional([res.hit_at_k.get(k) for res in per_question]) for k in resolved_k
    }
    rr_values = [res.reciprocal_rank for res in per_question if res.reciprocal_rank is not None]
    mrr = round(sum(rr_values) / len(rr_values), 4) if rr_values else None

    abstention_checks = [
        res.abstention_correct for res in per_question if res.abstention_correct is not None
    ]
    abstention_accuracy = (
        round(sum(1 for ok in abstention_checks if ok) / len(abstention_checks), 4)
        if abstention_checks
        else None
    )
    avg_latency_ms = (
        round(sum(res.latency_ms for res in per_question) / len(per_question), 1)
        if per_question
        else None
    )

    faithfulness_score = None
    if use_ragas and not retrieval_only:
        samples = build_ragas_samples(per_question, disclaimer=chat_pipeline.prompt_config.disclaimer)
        faithfulness_score = evaluate_faithfulness_with_ragas(samples)

    return EvalReport(
        total_questions=len(questions),
        recall_at_k=mean_recalls,
        hit_at_k=mean_hits,
        mrr=mrr,
        abstention_accuracy=abstention_accuracy,
        faithfulness=faithfulness_score,
        avg_latency_ms=avg_latency_ms,
        results=per_question,
    )


def run_ablation_comparison(
    questions: list[GoldenQuestion],
    chat_pipeline: RAGChatPipeline,
    k_values: list[int] | None = None,
) -> list[MethodBenchmark]:
    resolved_k = sorted(set(k_values or [1, 5, 10]))
    max_k = max(resolved_k)
    retrieval = chat_pipeline.retrieval_pipeline
    hybrid = retrieval.hybrid_retriever
    if not hybrid.bm25_index.is_fitted:
        hybrid.refresh_sparse_index()

    target_questions = [q for q in questions if not q.expect_no_context and q.expected_sources]
    methods = ("bm25_only", "dense_only", "hybrid_rrf", "hybrid_rrf_rerank")
    accumulators: dict[str, dict[str, list[float | None]]] = {
        name: {
            "rr": [],
            "latency": [],
            **{f"hit_{k}": [] for k in resolved_k},
            **{f"recall_{k}": [] for k in resolved_k},
        }
        for name in methods
    }

    for item in target_questions:
        metadata_filter = _build_metadata_filter(item.filters)

        t0 = time.perf_counter()
        bm25_res = hybrid.bm25_index.search(
            query=item.question,
            top_k=max(hybrid.sparse_top_k, max_k),
            metadata_filter=metadata_filter,
        )
        bm25_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        q_vec = hybrid.embedder.embed_query(item.question)
        dense_res = hybrid.vector_store.search_dense(
            query_vector=q_vec,
            top_k=max(hybrid.dense_top_k, max_k),
            metadata_filter=metadata_filter,
        )
        dense_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        fused_res = reciprocal_rank_fusion(
            dense_results=dense_res,
            sparse_results=bm25_res,
            rrf_k=hybrid.rrf_k,
            top_k=max(hybrid.fusion_top_k, max_k),
        )
        rrf_ms = bm25_ms + dense_ms + (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        if retrieval.reranker is not None and fused_res:
            reranked_res: list[RetrievedChunk] = retrieval.reranker.rerank(
                query=item.question,
                candidates=fused_res,
                top_k=max_k,
            )
            reranked_res = apply_source_precedence(reranked_res)
        else:
            reranked_res = apply_source_precedence(fused_res[:max_k])
        rerank_ms = rrf_ms + (time.perf_counter() - t3) * 1000.0

        outputs = {
            "bm25_only": (bm25_res, bm25_ms),
            "dense_only": (dense_res, dense_ms),
            "hybrid_rrf": (fused_res, rrf_ms),
            "hybrid_rrf_rerank": (reranked_res, rerank_ms),
        }
        for name, (ranked, elapsed_ms) in outputs.items():
            chunks = [entry.chunk for entry in ranked]
            acc = accumulators[name]
            acc["rr"].append(compute_reciprocal_rank(chunks, item.expected_sources))
            acc["latency"].append(elapsed_ms)
            for k in resolved_k:
                acc[f"hit_{k}"].append(compute_hit_at_k(chunks, item.expected_sources, k))
                acc[f"recall_{k}"].append(compute_recall_at_k(chunks, item.expected_sources, k))

    benchmarks: list[MethodBenchmark] = []
    for name in methods:
        acc = accumulators[name]
        lat_vals = [float(v) for v in acc["latency"] if v is not None]
        benchmarks.append(
            MethodBenchmark(
                method=name,
                questions_evaluated=len(target_questions),
                hit_at_k={k: _mean_optional(acc[f"hit_{k}"]) for k in resolved_k},
                recall_at_k={k: _mean_optional(acc[f"recall_{k}"]) for k in resolved_k},
                mrr=_mean_optional(acc["rr"]),
                avg_latency_ms=round(sum(lat_vals) / len(lat_vals), 1) if lat_vals else 0.0,
            )
        )
    return benchmarks


def _render_ascii_table(headers: list[str], rows: list[list[str]], right_align: set[int]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def format_row(cells: list[str]) -> str:
        formatted = []
        for idx, cell in enumerate(cells):
            if idx in right_align:
                formatted.append(cell.rjust(widths[idx]))
            else:
                formatted.append(cell.ljust(widths[idx]))
        return "| " + " | ".join(formatted) + " |"

    border = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [border, format_row(headers), border]
    for row in rows:
        lines.append(format_row(row))
    lines.append(border)
    return "\n".join(lines)


def format_ablation_table(benchmarks: list[MethodBenchmark], k_values: list[int]) -> str:
    headers = (
        ["Method"]
        + [f"Hit@{k}" for k in k_values]
        + [f"Rec@{k}" for k in k_values]
        + ["MRR", "Latency (ms)"]
    )
    rows: list[list[str]] = []
    for item in benchmarks:
        rows.append(
            [item.method]
            + [f"{item.hit_at_k[k]:.4f}" for k in k_values]
            + [f"{item.recall_at_k[k]:.4f}" for k in k_values]
            + [f"{item.mrr:.4f}", f"{item.avg_latency_ms:.1f}"]
        )
    right_align = set(range(1, len(headers)))
    return _render_ascii_table(headers, rows, right_align)


def format_eval_summary(report: EvalReport, k_values: list[int]) -> str:
    lines = [
        f"Total questions : {report.total_questions}",
        f"MRR             : {report.mrr if report.mrr is not None else 'n/a'}",
        f"Abstention acc  : {report.abstention_accuracy if report.abstention_accuracy is not None else 'n/a'}",
        f"Faithfulness    : {report.faithfulness if report.faithfulness is not None else 'skipped'}",
        f"Avg latency (ms): {report.avg_latency_ms if report.avg_latency_ms is not None else 'n/a'}",
    ]
    for k in k_values:
        hit_val = report.hit_at_k.get(k, 0.0)
        rec_val = report.recall_at_k.get(k, 0.0)
        lines.append(f"k={k:<2}            : Hit@{k}={hit_val:.4f} | Recall@{k}={rec_val:.4f}")

    headers = ["ID", "Status", "RR", "Latency (ms)", "Top Source"]
    rows: list[list[str]] = []
    for res in report.results:
        if res.expect_no_context:
            status = "PASS" if res.abstention_correct else "FAIL"
            rr_str = "n/a"
        else:
            hit_top = res.hit_at_k.get(k_values[-1], 0.0)
            status = "PASS" if hit_top == 1.0 else "MISS"
            rr_str = f"{res.reciprocal_rank:.3f}" if res.reciprocal_rank is not None else "n/a"
        rows.append([res.id, status, rr_str, f"{res.latency_ms:.1f}", res.top_source or "(none)"])
    lines.append("")
    lines.append(_render_ascii_table(headers, rows, right_align={2, 3}))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval and generation metrics.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/golden_questions.jsonl"),
        help="Path to golden questions JSONL file.",
    )
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[1, 5, 10],
        help="Cutoff values for Hit@k and Recall@k.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run retrieval ablation comparing BM25, Dense, Hybrid RRF, and Hybrid+Rerank.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate retrieval metrics without invoking the LLM generator.",
    )
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Skip Ragas faithfulness scoring.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path to save the JSON evaluation report.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()
    questions = load_golden_questions(args.dataset)
    pipeline = build_chat_pipeline(settings)
    k_values = sorted(set(args.k))

    if args.compare:
        benchmarks = run_ablation_comparison(questions, pipeline, k_values=k_values)
        print(format_ablation_table(benchmarks, k_values=k_values))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps([b.model_dump() for b in benchmarks], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return

    report = run_evaluation(
        questions=questions,
        chat_pipeline=pipeline,
        k_values=k_values,
        use_ragas=not args.skip_ragas,
        retrieval_only=args.retrieval_only,
    )
    print(format_eval_summary(report, k_values=k_values))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

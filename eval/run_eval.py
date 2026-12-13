import argparse
import json
import math
import unicodedata
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ecom_rag.api.dependencies import build_chat_pipeline
from ecom_rag.config import get_settings
from ecom_rag.generation.pipeline import RAGChatPipeline
from ecom_rag.ingestion.metadata import EffectiveStatus, PolicyChunk, SourceType
from ecom_rag.retrieval.vector_store import MetadataFilter


class ExpectedSource(BaseModel):
    source_name: str
    article: str | None = None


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


class EvalReport(BaseModel):
    total_questions: int
    recall_at_k: dict[int, float]
    abstention_accuracy: float | None = None
    faithfulness: float | None = None
    results: list[QuestionEvalResult]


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
    if expected.article is None:
        return True
    if chunk.article is None:
        return False
    return normalize_text(chunk.article) == normalize_text(expected.article)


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


def build_ragas_samples(results: list[QuestionEvalResult]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for item in results:
        if item.expect_no_context or not item.contexts:
            continue
        samples.append(
            {
                "user_input": item.question,
                "response": item.answer,
                "retrieved_contexts": item.contexts,
                "reference": item.ground_truth,
            }
        )
    return samples


def _build_ragas_llm():
    """Use the project's configured OpenAI-compatible LLM (e.g. xAI Grok) as the Ragas judge."""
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
        api_key = getattr(settings, "groq_api_key", None) or settings.llm_api_key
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
        return sum(valid) / len(valid) if valid else None
    return float(scores)


def run_evaluation(
    questions: list[GoldenQuestion],
    chat_pipeline: RAGChatPipeline,
    k_values: list[int] | None = None,
    use_ragas: bool = True,
) -> EvalReport:
    resolved_k = sorted(set(k_values or [5, 10, 30]))
    max_k = max(resolved_k)
    per_question: list[QuestionEvalResult] = []

    for item in questions:
        metadata_filter = _build_metadata_filter(item.filters)
        retrieval_candidates = chat_pipeline.retrieval_pipeline.retrieve(
            query=item.question,
            metadata_filter=metadata_filter,
            top_k=max_k,
        )
        retrieved_chunks = [candidate.chunk for candidate in retrieval_candidates]

        chat_result = chat_pipeline.answer(
            query=item.question,
            metadata_filter=metadata_filter,
        )

        recalls = {
            k: compute_recall_at_k(retrieved_chunks, item.expected_sources, k)
            for k in resolved_k
        }
        abstention_correct = (not chat_result.has_context) if item.expect_no_context else None

        per_question.append(
            QuestionEvalResult(
                id=item.id,
                question=item.question,
                ground_truth=item.ground_truth,
                answer=chat_result.answer,
                contexts=[c.chunk.text for c in chat_result.retrieved_chunks],
                has_context=chat_result.has_context,
                expect_no_context=item.expect_no_context,
                abstention_correct=abstention_correct,
                recall_at_k=recalls,
            )
        )

    mean_recalls: dict[int, float] = {}
    for k in resolved_k:
        scores = [
            res.recall_at_k[k]
            for res in per_question
            if res.recall_at_k.get(k) is not None
        ]
        mean_recalls[k] = round(sum(scores) / len(scores), 4) if scores else 0.0

    abstention_checks = [
        res.abstention_correct for res in per_question if res.abstention_correct is not None
    ]
    abstention_accuracy = (
        round(sum(1 for ok in abstention_checks if ok) / len(abstention_checks), 4)
        if abstention_checks
        else None
    )

    faithfulness_score = None
    if use_ragas:
        ragas_samples = build_ragas_samples(per_question)
        faithfulness_score = evaluate_faithfulness_with_ragas(ragas_samples)

    return EvalReport(
        total_questions=len(questions),
        recall_at_k=mean_recalls,
        abstention_accuracy=abstention_accuracy,
        faithfulness=faithfulness_score,
        results=per_question,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate RAG recall@k and faithfulness.")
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
        default=[5, 10, 30],
        help="Cutoff values for Recall@k.",
    )
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Skip Ragas faithfulness scoring and only compute retrieval metrics.",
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

    report = run_evaluation(
        questions=questions,
        chat_pipeline=pipeline,
        k_values=args.k,
        use_ragas=not args.skip_ragas,
    )
    payload = json.dumps(report.model_dump(), ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()

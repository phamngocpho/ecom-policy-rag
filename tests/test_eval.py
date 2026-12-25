from collections.abc import Iterator
from pathlib import Path

from qdrant_client import QdrantClient

from ecom_rag.generation.llm_client import LLMClient
from ecom_rag.generation.pipeline import RAGChatPipeline
from ecom_rag.generation.prompts import load_prompt_config
from ecom_rag.ingestion.metadata import EffectiveStatus, PolicyChunk, SourceType, build_chunk_id
from ecom_rag.retrieval.hybrid import HybridRetriever
from ecom_rag.retrieval.reranker import RetrievalPipeline
from ecom_rag.retrieval.vector_store import QdrantVectorStore
from eval.run_eval import (
    ExpectedSource,
    GoldenQuestion,
    build_ragas_samples,
    compute_hit_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    format_ablation_table,
    load_golden_questions,
    matches_expected_source,
    run_ablation_comparison,
    run_evaluation,
)


class EvalFakeEmbedder:
    @property
    def dimension(self) -> int:
        return 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.2, 0.3, 0.4]


class EvalFakeLLM(LLMClient):
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "Grounded policy answer based on retrieved article."

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        yield self.generate(system_prompt, user_prompt)


def test_golden_dataset_has_20_valid_questions() -> None:
    questions = load_golden_questions(Path("eval/golden_questions.jsonl"))

    assert len(questions) == 20
    ids = [q.id for q in questions]
    assert len(set(ids)) == 20
    assert any(q.expect_no_context for q in questions)
    assert any(
        any(src.section is not None for src in q.expected_sources) for q in questions
    )
    assert any(
        any(src.article is not None for src in q.expected_sources) for q in questions
    )


def test_compute_recall_hit_and_mrr() -> None:
    chunks = [
        PolicyChunk(
            chunk_id="c1",
            doc_id="d1",
            source_name="Decree 52/2013/ND-CP",
            source_type=SourceType.DECREE,
            effective_status=EffectiveStatus.AMENDED,
            file_path="data/raw/decree_52.pdf",
            article="36",
            chunk_index=0,
            text="Seller verification duties.",
        ),
        PolicyChunk(
            chunk_id="c2",
            doc_id="d2",
            source_name="Shopee - Return Policy",
            source_type=SourceType.PLATFORM_POLICY,
            effective_status=EffectiveStatus.ACTIVE,
            file_path="data/raw/return.txt",
            section="3.1",
            chunk_index=0,
            text="Fifteen day return policy.",
        ),
    ]
    expected = [
        ExpectedSource(source_name="Decree 52/2013/ND-CP", article="36"),
        ExpectedSource(source_name="Shopee - Return Policy", section="3"),
    ]

    assert matches_expected_source(chunks[1], ExpectedSource(source_name="Shopee", section="3"))
    assert matches_expected_source(chunks[1], ExpectedSource(source_name="Shopee", section="3.1"))
    assert not matches_expected_source(chunks[1], ExpectedSource(source_name="Shopee", section="4"))

    assert compute_recall_at_k(chunks, expected, k=1) == 0.5
    assert compute_recall_at_k(chunks, expected, k=2) == 1.0
    assert compute_hit_at_k(chunks, [expected[1]], k=1) == 0.0
    assert compute_hit_at_k(chunks, [expected[1]], k=2) == 1.0
    assert compute_reciprocal_rank(chunks, [expected[1]]) == 0.5
    assert compute_recall_at_k(chunks, [], k=5) is None


def test_run_evaluation_and_ragas_samples() -> None:
    chunk = PolicyChunk(
        chunk_id=build_chunk_id("d1", 0),
        doc_id="d1",
        source_name="Decree 52/2013/ND-CP",
        source_type=SourceType.DECREE,
        effective_status=EffectiveStatus.ACTIVE,
        file_path="data/raw/decree_52.pdf",
        article="36",
        chunk_index=0,
        text="Marketplace must verify seller identity and contact information.",
    )
    embedder = EvalFakeEmbedder()
    store = QdrantVectorStore(client=QdrantClient(":memory:"), collection_name="test_eval")
    store.upsert_chunks([chunk], embedder.embed_documents([chunk.text]))

    retrieval = RetrievalPipeline(
        hybrid_retriever=HybridRetriever(embedder=embedder, vector_store=store),
        reranker=None,
        rerank_top_k=5,
    )
    chat_pipeline = RAGChatPipeline(
        retrieval_pipeline=retrieval,
        llm_client=EvalFakeLLM(),
        prompt_config=load_prompt_config(Path("configs/prompts.json")),
    )

    questions = [
        GoldenQuestion(
            id="t1",
            question="What seller information must a marketplace collect?",
            ground_truth="Identity and contact information.",
            expected_sources=[ExpectedSource(source_name="Decree 52/2013/ND-CP", article="36")],
            filters={"effective_status": "active", "source_type": "decree"},
            expect_no_context=False,
        ),
        GoldenQuestion(
            id="t2",
            question="Unrelated expired circular question?",
            ground_truth="No relevant regulation was found.",
            expected_sources=[],
            filters={"effective_status": "expired"},
            expect_no_context=True,
        ),
    ]

    report = run_evaluation(
        questions=questions,
        chat_pipeline=chat_pipeline,
        k_values=[1, 5],
        use_ragas=False,
    )

    assert report.total_questions == 2
    assert report.recall_at_k[1] == 1.0
    assert report.recall_at_k[5] == 1.0
    assert report.hit_at_k[1] == 1.0
    assert report.mrr == 1.0
    assert report.abstention_accuracy == 1.0
    assert report.faithfulness is None

    disclaimer = chat_pipeline.prompt_config.disclaimer
    samples = build_ragas_samples(report.results, disclaimer=disclaimer)
    assert len(samples) == 1
    assert samples[0]["user_input"] == questions[0].question
    assert disclaimer not in samples[0]["response"]
    assert len(samples[0]["retrieved_contexts"]) == 1

    benchmarks = run_ablation_comparison(questions, chat_pipeline, k_values=[1, 5])
    assert [b.method for b in benchmarks] == [
        "bm25_only",
        "dense_only",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
    ]
    assert benchmarks[0].mrr == 1.0
    table = format_ablation_table(benchmarks, [1, 5])
    assert "hybrid_rrf_rerank" in table

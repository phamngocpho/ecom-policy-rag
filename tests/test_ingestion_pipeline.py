import json
from pathlib import Path

from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from ecom_rag.api.dependencies import get_ingestion_pipeline
from ecom_rag.api.main import create_app
from ecom_rag.ingestion.chunker import LegalDocumentChunker, load_chunking_rules
from ecom_rag.ingestion.metadata import EffectiveStatus, SourceType
from ecom_rag.ingestion.pipeline import IngestionPipeline
from ecom_rag.retrieval.vector_store import QdrantVectorStore


class FakeEmbedder:
    def __init__(self, dim: int = 8) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        seed = float((sum(ord(ch) for ch in text) % 97) + 1)
        return [seed / (i + 1) for i in range(self._dim)]


def _build_test_pipeline() -> tuple[IngestionPipeline, QdrantVectorStore]:
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client=client, collection_name="test_policies")
    rules = load_chunking_rules(Path("configs/chunking_rules.json"))
    chunker = LegalDocumentChunker(rules=rules, max_chars=500, overlap_chars=50)
    pipeline = IngestionPipeline(
        chunker=chunker,
        embedder=FakeEmbedder(),
        vector_store=store,
    )
    return pipeline, store


def test_ingestion_pipeline_indexes_into_qdrant_idempotently(tmp_path: Path) -> None:
    docx_path = tmp_path / "platform_policy.docx"
    doc = DocxDocument()
    doc.add_paragraph("Article 1. Return policy")
    doc.add_paragraph("1. Buyers may return damaged items within 7 days.")
    doc.add_paragraph("Article 2. Dispute resolution")
    doc.add_paragraph("1. Disputes are reviewed within 5 business days.")
    doc.save(str(docx_path))

    (tmp_path / "platform_policy.meta.json").write_text(
        json.dumps(
            {
                "source_name": "Platform Return Policy 2026",
                "source_type": "platform_policy",
                "effective_status": "active",
            }
        ),
        encoding="utf-8",
    )

    pipeline, store = _build_test_pipeline()

    first_summary = pipeline.ingest_directory(tmp_path)
    assert first_summary.documents_processed == 1
    assert first_summary.chunks_created == 2
    assert first_summary.chunks_indexed == 2
    assert first_summary.failed_files == []
    assert store.count_points() == 2

    stored_chunks = store.get_all_chunks()
    assert len(stored_chunks) == 2
    assert all(c.source_type == SourceType.PLATFORM_POLICY for c in stored_chunks)
    assert all(c.effective_status == EffectiveStatus.ACTIVE for c in stored_chunks)
    assert {c.article for c in stored_chunks} == {"1", "2"}

    second_summary = pipeline.ingest_directory(tmp_path)
    assert second_summary.chunks_indexed == 2
    assert store.count_points() == 2


def test_replace_drops_chunks_removed_by_a_shorter_edit(tmp_path: Path) -> None:
    policy_path = tmp_path / "return_policy.txt"
    policy_path.write_text(
        "Article 1. Returns\nBuyers may return goods within 15 days.\n"
        "Article 2. Shipping\nSellers ship within 3 days.",
        encoding="utf-8",
    )
    pipeline, store = _build_test_pipeline()
    pipeline.ingest_file(policy_path)
    assert store.count_points() == 2

    policy_path.write_text(
        "Article 1. Returns\nBuyers may return goods within 3 days.",
        encoding="utf-8",
    )
    pipeline.ingest_file(policy_path, replace=True)

    stored = store.get_all_chunks()
    assert len(stored) == 1
    assert "3 days" in stored[0].text
    assert "15 days" not in stored[0].text


def test_ingest_endpoint_with_fake_pipeline(tmp_path: Path) -> None:
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("Article 1. Shipping\nOrders ship within 48 hours.", encoding="utf-8")

    pipeline, _ = _build_test_pipeline()
    app = create_app()
    app.dependency_overrides[get_ingestion_pipeline] = lambda: pipeline
    client = TestClient(app)

    response = client.post(
        "/ingest",
        json={
            "path": str(sample_file),
            "source_name": "Shipping Policy",
            "source_type": "platform_policy",
            "effective_status": "active",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["documents_processed"] == 1
    assert payload["chunks_created"] == 1
    assert payload["chunks_indexed"] == 1

    missing_response = client.post("/ingest", json={"path": str(tmp_path / "missing.txt")})
    assert missing_response.status_code == 404

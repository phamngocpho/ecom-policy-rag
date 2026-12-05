from pathlib import Path

from ecom_rag.ingestion.chunker import LegalDocumentChunker, load_chunking_rules
from ecom_rag.ingestion.metadata import DocumentMetadata, RawDocument


def _make_document(content: str) -> RawDocument:
    return RawDocument(
        content=content,
        metadata=DocumentMetadata(
            doc_id="doc-test-001",
            source_name="E-Commerce Policy",
            file_path="data/raw/policy.txt",
        ),
    )


def test_chunk_by_article_and_clause_with_rules_file() -> None:
    rules = load_chunking_rules(Path("configs/chunking_rules.json"))
    chunker = LegalDocumentChunker(rules=rules, max_chars=180, overlap_chars=20)

    chapter_word = "Ch\u01b0\u01a1ng"
    article_word = "\u0110i\u1ec1u"
    text = "\n".join(
        [
            f"{chapter_word} I. General Provisions",
            f"{article_word} 1. Scope",
            "This policy applies to all marketplace participants.",
            f"{article_word} 2. Refund conditions",
            "1. Buyers may request a refund within 7 days after receiving defective goods.",
            "2. Sellers must process approved refund requests within 3 business days of approval.",
        ]
    )

    chunks = chunker.chunk_document(_make_document(text))

    assert len(chunks) == 3
    assert chunks[0].chapter == f"{chapter_word} I. General Provisions"
    assert chunks[0].article == "1"
    assert chunks[0].clause is None

    assert chunks[1].article == "2"
    assert chunks[1].clause == "1"
    assert f"{article_word} 2. Refund conditions" in chunks[1].text

    assert chunks[2].article == "2"
    assert chunks[2].clause == "2"
    assert f"{article_word} 2. Refund conditions" in chunks[2].text


def test_chunk_fallback_without_articles() -> None:
    chunker = LegalDocumentChunker(max_chars=120, overlap_chars=20)
    text = " ".join(["Marketplace shipping policy applies to domestic orders."] * 6)

    chunks = chunker.chunk_document(_make_document(text))

    assert len(chunks) >= 2
    assert all(chunk.article is None for chunk in chunks)
    assert all(len(chunk.text) <= 120 for chunk in chunks)


def test_chunk_ids_are_deterministic() -> None:
    chunker = LegalDocumentChunker(max_chars=500, overlap_chars=50)
    doc = _make_document("Article 1. Returns\nBuyers can return unopened goods.")

    first_run = chunker.chunk_document(doc)
    second_run = chunker.chunk_document(doc)

    assert [c.chunk_id for c in first_run] == [c.chunk_id for c in second_run]

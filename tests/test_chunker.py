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


def test_platform_outline_uses_section_numbers() -> None:
    rules = load_chunking_rules(Path("configs/chunking_rules.json"))
    chunker = LegalDocumentChunker(rules=rules, max_chars=500, overlap_chars=20)
    text = (
        "I. General rules\n"
        "1. Scope\n"
        "This policy applies to buyers on the marketplace.\n"
        "1.1. Buyers\n"
        "Buyers may request a return when the goods are defective.\n"
        "2. Shipping\n"
        "Sellers ship domestic orders within the stated window."
    )

    chunks = chunker.chunk_document(_make_document(text))

    assert [chunk.section for chunk in chunks] == ["1", "1.1", "2"]
    assert all(chunk.article is None for chunk in chunks)
    assert all(chunk.chapter == "I. General rules" for chunk in chunks)
    assert "1. Scope" in chunks[1].text
    assert chunks[1].section == "1.1"


def test_long_numbered_sentence_is_not_a_section_heading() -> None:
    rules = load_chunking_rules(Path("configs/chunking_rules.json"))
    chunker = LegalDocumentChunker(rules=rules, max_chars=500, overlap_chars=20)
    text = (
        "1. Buyers may request a refund within 7 days. "
        "Sellers must answer the request before the window closes."
    )

    chunks = chunker.chunk_document(_make_document(text))

    assert len(chunks) == 1
    assert chunks[0].section is None


def test_chunk_ids_are_deterministic() -> None:
    chunker = LegalDocumentChunker(max_chars=500, overlap_chars=50)
    doc = _make_document("Article 1. Returns\nBuyers can return unopened goods.")

    first_run = chunker.chunk_document(doc)
    second_run = chunker.chunk_document(doc)

    assert [c.chunk_id for c in first_run] == [c.chunk_id for c in second_run]

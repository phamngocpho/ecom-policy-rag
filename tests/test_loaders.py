import json
from pathlib import Path

import pytest
from docx import Document as DocxDocument

from ecom_rag.ingestion.loaders import load_directory, load_document, load_docx, load_pdf
from ecom_rag.ingestion.metadata import EffectiveStatus, SourceType


def _write_minimal_pdf(file_path: Path, text: str) -> None:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
            + stream
            + b"\nendstream endobj\n"
        ),
    ]
    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray()
    current_offset = len(header)
    for obj in objects:
        offsets.append(current_offset)
        body.extend(obj)
        current_offset += len(obj)

    xref_offset = current_offset
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1")]
    for offset in offsets:
        xref.append(f"{offset:010d} 00000 n \n".encode("latin-1"))
    trailer = (
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("latin-1")
    file_path.write_bytes(header + bytes(body) + b"".join(xref) + trailer)


def test_load_docx_extracts_paragraphs_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "policy.docx"
    doc = DocxDocument()
    doc.add_paragraph("Article 1. General provisions")
    doc.add_paragraph("1. Buyers can return items within 7 days.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Category"
    table.cell(0, 1).text = "Return Window"
    doc.save(str(docx_path))

    content = load_docx(docx_path)

    assert "Article 1. General provisions" in content
    assert "Buyers can return items within 7 days." in content
    assert "Category | Return Window" in content


def test_load_pdf_extracts_text(tmp_path: Path) -> None:
    pdf_path = tmp_path / "decree.pdf"
    _write_minimal_pdf(pdf_path, "Article 5. Seller obligations")

    content = load_pdf(pdf_path)

    assert "Article 5. Seller obligations" in content


def test_load_document_reads_sidecar_metadata(tmp_path: Path) -> None:
    txt_path = tmp_path / "decree_52.txt"
    txt_path.write_text("Article 1. Scope of regulation", encoding="utf-8")
    meta_path = tmp_path / "decree_52.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "source_name": "Decree 52/2013/ND-CP",
                "source_type": "decree",
                "effective_status": "active",
                "effective_date": "2013-07-01",
            }
        ),
        encoding="utf-8",
    )

    document = load_document(txt_path)

    assert document.metadata.source_name == "Decree 52/2013/ND-CP"
    assert document.metadata.source_type == SourceType.DECREE
    assert document.metadata.effective_status == EffectiveStatus.ACTIVE
    assert document.metadata.effective_date == "2013-07-01"


def test_load_document_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.pdf")

    unsupported = tmp_path / "image.png"
    unsupported.write_bytes(b"png")
    with pytest.raises(ValueError):
        load_document(unsupported)


def test_load_directory_filters_supported_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("Article 1. First policy", encoding="utf-8")
    (tmp_path / "a.meta.json").write_text(json.dumps({"source_name": "Policy A"}), encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("col1,col2", encoding="utf-8")

    documents = load_directory(tmp_path)

    assert len(documents) == 1
    assert documents[0].metadata.source_name == "Policy A"

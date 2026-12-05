from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

from ecom_rag.ingestion.metadata import DocumentMetadata, RawDocument, load_sidecar_metadata

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def load_pdf(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    return "\n".join(pages)


def load_docx(file_path: Path) -> str:
    document = DocxDocument(str(file_path))
    blocks = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            blocks.append(text)
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))
    return "\n".join(blocks)


def load_text(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8")


def load_document(file_path: Path, metadata: DocumentMetadata | None = None) -> RawDocument:
    if not file_path.is_file():
        raise FileNotFoundError(f"Document file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        content = load_pdf(file_path)
    elif suffix == ".docx":
        content = load_docx(file_path)
    elif suffix in {".txt", ".md"}:
        content = load_text(file_path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    resolved_metadata = metadata or load_sidecar_metadata(file_path)
    return RawDocument(content=content.strip(), metadata=resolved_metadata)


def load_directory(directory: Path) -> list[RawDocument]:
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    documents: list[RawDocument] = []
    for file_path in sorted(directory.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.name.endswith(".meta.json"):
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        doc = load_document(file_path)
        if doc.content:
            documents.append(doc)
    return documents

import logging
from pathlib import Path

from pydantic import BaseModel

from ecom_rag.ingestion.chunker import LegalDocumentChunker
from ecom_rag.ingestion.loaders import SUPPORTED_EXTENSIONS, load_document
from ecom_rag.ingestion.metadata import DocumentMetadata, RawDocument
from ecom_rag.retrieval.embedder import DenseEmbedder
from ecom_rag.retrieval.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


class IngestionSummary(BaseModel):
    documents_processed: int = 0
    chunks_created: int = 0
    chunks_indexed: int = 0
    failed_files: list[str] = []


class IngestionPipeline:
    def __init__(
        self,
        chunker: LegalDocumentChunker,
        embedder: DenseEmbedder,
        vector_store: QdrantVectorStore,
    ) -> None:
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store

    def ingest_documents(
        self,
        documents: list[RawDocument],
        replace: bool = False,
    ) -> IngestionSummary:
        total_docs = len(documents)
        total_chunks_created = 0
        total_chunks_indexed = 0

        for idx, document in enumerate(documents, start=1):
            if replace:
                self.vector_store.delete_by_file_path(document.metadata.file_path)
            chunks = self.chunker.chunk_document(document)
            if not chunks:
                continue
            logger.info(
                "[%d/%d] Embedding %d chunks from %s",
                idx,
                total_docs,
                len(chunks),
                document.metadata.file_path,
            )
            total_chunks_created += len(chunks)
            texts = [chunk.text for chunk in chunks]
            vectors = self.embedder.embed_documents(texts)
            indexed = self.vector_store.upsert_chunks(chunks, vectors)
            total_chunks_indexed += indexed
            logger.info(
                "[%d/%d] Indexed %d chunks into Qdrant (%s)",
                idx,
                total_docs,
                indexed,
                document.metadata.source_type.value,
            )

        return IngestionSummary(
            documents_processed=total_docs,
            chunks_created=total_chunks_created,
            chunks_indexed=total_chunks_indexed,
        )

    def ingest_file(
        self,
        file_path: Path,
        metadata: DocumentMetadata | None = None,
        replace: bool = False,
    ) -> IngestionSummary:
        document = load_document(file_path, metadata=metadata)
        return self.ingest_documents([document], replace=replace)

    def ingest_directory(self, directory: Path, replace: bool = False) -> IngestionSummary:
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        documents: list[RawDocument] = []
        failed_files: list[str] = []

        for file_path in sorted(directory.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.name.endswith(".meta.json"):
                continue
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                document = load_document(file_path)
                if document.content:
                    documents.append(document)
            except (OSError, ValueError, RuntimeError):
                failed_files.append(file_path.as_posix())

        summary = self.ingest_documents(documents, replace=replace)
        summary.failed_files = failed_files
        return summary

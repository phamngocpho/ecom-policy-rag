import json
import uuid
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class EffectiveStatus(str, Enum):
    ACTIVE = "active"
    EXPIRED = "expired"
    DRAFT = "draft"
    AMENDED = "amended"


class SourceType(str, Enum):
    LAW = "law"
    DECREE = "decree"
    CIRCULAR = "circular"
    PLATFORM_POLICY = "platform_policy"
    GENERAL = "general"


class DocumentMetadata(BaseModel):
    doc_id: str
    source_name: str
    source_type: SourceType = SourceType.GENERAL
    effective_status: EffectiveStatus = EffectiveStatus.ACTIVE
    effective_date: str | None = None
    amended_by: str | None = None
    file_path: str


class RawDocument(BaseModel):
    content: str
    metadata: DocumentMetadata


class PolicyChunk(BaseModel):
    chunk_id: str
    doc_id: str
    source_name: str
    source_type: SourceType
    effective_status: EffectiveStatus
    effective_date: str | None = None
    amended_by: str | None = None
    file_path: str
    chapter: str | None = None
    article: str | None = None
    article_title: str | None = None
    clause: str | None = None
    section: str | None = None
    chunk_index: int
    text: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source_name": self.source_name,
            "source_type": self.source_type.value,
            "effective_status": self.effective_status.value,
            "effective_date": self.effective_date,
            "amended_by": self.amended_by,
            "file_path": self.file_path,
            "chapter": self.chapter,
            "article": self.article,
            "article_title": self.article_title,
            "clause": self.clause,
            "section": self.section,
            "chunk_index": self.chunk_index,
            "text": self.text,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "PolicyChunk":
        return cls.model_validate(payload)


def build_doc_id(file_path: Path) -> str:
    normalized = file_path.as_posix().lower()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"doc:{normalized}"))


def build_chunk_id(doc_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chunk:{doc_id}:{chunk_index}"))


def load_sidecar_metadata(file_path: Path) -> DocumentMetadata:
    candidates = [
        file_path.with_name(f"{file_path.name}.meta.json"),
        file_path.with_suffix(".meta.json"),
    ]
    raw_meta: dict[str, Any] = {}
    for candidate in candidates:
        if candidate.is_file():
            raw_meta = json.loads(candidate.read_text(encoding="utf-8"))
            break

    return DocumentMetadata(
        doc_id=raw_meta.get("doc_id") or build_doc_id(file_path),
        source_name=raw_meta.get("source_name") or file_path.stem,
        source_type=SourceType(raw_meta.get("source_type", SourceType.GENERAL.value)),
        effective_status=EffectiveStatus(
            raw_meta.get("effective_status", EffectiveStatus.ACTIVE.value)
        ),
        effective_date=raw_meta.get("effective_date"),
        amended_by=raw_meta.get("amended_by"),
        file_path=file_path.as_posix(),
    )

from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from ecom_rag.ingestion.metadata import EffectiveStatus, PolicyChunk, SourceType


def _status_matches(requested: EffectiveStatus, actual: EffectiveStatus) -> bool:
    if actual == requested:
        return True
    return requested == EffectiveStatus.ACTIVE and actual == EffectiveStatus.AMENDED


def _status_condition(status: EffectiveStatus) -> qdrant_models.Condition:
    values = [status.value]
    if status == EffectiveStatus.ACTIVE:
        values.append(EffectiveStatus.AMENDED.value)
    return qdrant_models.FieldCondition(
        key="effective_status",
        match=qdrant_models.MatchAny(any=values),
    )


class MetadataFilter(BaseModel):
    effective_status: EffectiveStatus | None = None
    source_type: SourceType | None = None

    def matches(self, chunk: PolicyChunk) -> bool:
        if self.effective_status is not None and not _status_matches(
            self.effective_status, chunk.effective_status
        ):
            return False
        return self.source_type is None or chunk.source_type == self.source_type

    def to_qdrant_filter(self) -> qdrant_models.Filter | None:
        conditions: list[qdrant_models.Condition] = []
        if self.effective_status is not None:
            conditions.append(_status_condition(self.effective_status))
        if self.source_type is not None:
            conditions.append(
                qdrant_models.FieldCondition(
                    key="source_type",
                    match=qdrant_models.MatchValue(value=self.source_type.value),
                )
            )
        if not conditions:
            return None
        return qdrant_models.Filter(must=conditions)


class RetrievedChunk(BaseModel):
    chunk: PolicyChunk
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class QdrantVectorStore:
    def __init__(self, client: QdrantClient, collection_name: str) -> None:
        self.client = client
        self.collection_name = collection_name

    def ensure_collection(self, vector_size: int) -> None:
        if self.client.collection_exists(self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=qdrant_models.VectorParams(
                size=vector_size,
                distance=qdrant_models.Distance.COSINE,
            ),
        )
        for field_name in ("effective_status", "source_type", "doc_id"):
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=qdrant_models.PayloadSchemaType.KEYWORD,
            )

    def upsert_chunks(
        self,
        chunks: list[PolicyChunk],
        vectors: list[list[float]],
        batch_size: int = 64,
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("Chunks and vectors must have the same length")
        if not chunks:
            return 0

        self.ensure_collection(len(vectors[0]))

        total_upserted = 0
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_vectors = vectors[start : start + batch_size]
            points = [
                qdrant_models.PointStruct(
                    id=chunk.chunk_id,
                    vector=vector,
                    payload=chunk.to_payload(),
                )
                for chunk, vector in zip(batch_chunks, batch_vectors, strict=True)
            ]
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            total_upserted += len(points)

        return total_upserted

    def delete_by_file_path(self, file_path: str) -> None:
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=qdrant_models.FilterSelector(
                filter=qdrant_models.Filter(
                    must=[
                        qdrant_models.FieldCondition(
                            key="file_path",
                            match=qdrant_models.MatchValue(value=file_path),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def search_dense(
        self,
        query_vector: list[float],
        top_k: int = 30,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        if not self.client.collection_exists(self.collection_name):
            return []

        qdrant_filter = metadata_filter.to_qdrant_filter() if metadata_filter else None
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for rank, point in enumerate(response.points, start=1):
            if not point.payload:
                continue
            results.append(
                RetrievedChunk(
                    chunk=PolicyChunk.from_payload(point.payload),
                    score=float(point.score),
                    dense_rank=rank,
                )
            )
        return results

    def get_point(self, point_id: str) -> tuple[str, list[float], dict] | None:
        if not self.client.collection_exists(self.collection_name):
            return None
        records = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[point_id],
            with_vectors=True,
            with_payload=True,
        )
        if not records:
            return None
        record = records[0]
        vector = record.vector
        if not isinstance(vector, list):
            return None
        return str(record.id), [float(value) for value in vector], dict(record.payload or {})

    def count_points(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        result = self.client.count(collection_name=self.collection_name, exact=True)
        return int(result.count)

    def get_all_chunks(self, batch_size: int = 256) -> list[PolicyChunk]:
        if not self.client.collection_exists(self.collection_name):
            return []

        chunks: list[PolicyChunk] = []
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                if record.payload:
                    chunks.append(PolicyChunk.from_payload(record.payload))
            if offset is None:
                break
        return chunks

import math
import re
from collections import Counter

from ecom_rag.ingestion.metadata import PolicyChunk
from ecom_rag.retrieval.embedder import DenseEmbedder
from ecom_rag.retrieval.vector_store import MetadataFilter, QdrantVectorStore, RetrievedChunk

TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[PolicyChunk] = []
        self._term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avg_doc_len: float = 0.0
        self._idf: dict[str, float] = {}
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def size(self) -> int:
        return len(self._chunks)

    def fit(self, chunks: list[PolicyChunk]) -> None:
        self._chunks = list(chunks)
        self._term_freqs = []
        self._doc_lens = []
        doc_freqs: Counter[str] = Counter()

        for chunk in self._chunks:
            tokens = tokenize(chunk.text)
            tf = Counter(tokens)
            self._term_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            for token in tf:
                doc_freqs[token] += 1

        total_docs = len(self._chunks)
        self._avg_doc_len = sum(self._doc_lens) / total_docs if total_docs else 0.0
        self._idf = {
            term: math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
            for term, df in doc_freqs.items()
        }
        self._is_fitted = True

    def search(
        self,
        query: str,
        top_k: int = 30,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        if not self._chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scored: list[tuple[float, PolicyChunk]] = []
        for idx, chunk in enumerate(self._chunks):
            if metadata_filter and not metadata_filter.matches(chunk):
                continue

            tf = self._term_freqs[idx]
            doc_len = self._doc_lens[idx]
            score = 0.0
            for token in query_tokens:
                freq = tf.get(token, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(token, 0.0)
                denom = freq + self.k1 * (
                    1.0 - self.b + self.b * (doc_len / (self._avg_doc_len or 1.0))
                )
                score += idf * (freq * (self.k1 + 1.0)) / denom

            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(chunk=chunk, score=score, sparse_rank=rank)
            for rank, (score, chunk) in enumerate(scored[:top_k], start=1)
        ]


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    sparse_results: list[RetrievedChunk],
    rrf_k: int = 60,
    top_k: int = 30,
) -> list[RetrievedChunk]:
    combined: dict[str, RetrievedChunk] = {}

    for rank, item in enumerate(dense_results, start=1):
        chunk_id = item.chunk.chunk_id
        rrf_part = 1.0 / (rrf_k + rank)
        combined[chunk_id] = RetrievedChunk(
            chunk=item.chunk,
            score=rrf_part,
            dense_rank=rank,
            rrf_score=rrf_part,
        )

    for rank, item in enumerate(sparse_results, start=1):
        chunk_id = item.chunk.chunk_id
        rrf_part = 1.0 / (rrf_k + rank)
        if chunk_id in combined:
            existing = combined[chunk_id]
            new_score = (existing.rrf_score or 0.0) + rrf_part
            existing.sparse_rank = rank
            existing.rrf_score = new_score
            existing.score = new_score
        else:
            combined[chunk_id] = RetrievedChunk(
                chunk=item.chunk,
                score=rrf_part,
                sparse_rank=rank,
                rrf_score=rrf_part,
            )

    ranked = sorted(combined.values(), key=lambda item: item.score, reverse=True)
    return ranked[:top_k]


class HybridRetriever:
    def __init__(
        self,
        embedder: DenseEmbedder,
        vector_store: QdrantVectorStore,
        bm25_index: BM25Index | None = None,
        dense_top_k: int = 30,
        sparse_top_k: int = 30,
        fusion_top_k: int = 30,
        rrf_k: int = 60,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_index = bm25_index or BM25Index()
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.fusion_top_k = fusion_top_k
        self.rrf_k = rrf_k

    def refresh_sparse_index(self) -> int:
        chunks = self.vector_store.get_all_chunks()
        self.bm25_index.fit(chunks)
        return len(chunks)

    def retrieve(
        self,
        query: str,
        metadata_filter: MetadataFilter | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if not self.bm25_index.is_fitted:
            self.refresh_sparse_index()

        query_vector = self.embedder.embed_query(query)
        dense_results = self.vector_store.search_dense(
            query_vector=query_vector,
            top_k=self.dense_top_k,
            metadata_filter=metadata_filter,
        )
        sparse_results = self.bm25_index.search(
            query=query,
            top_k=self.sparse_top_k,
            metadata_filter=metadata_filter,
        )
        return reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
            rrf_k=self.rrf_k,
            top_k=top_k or self.fusion_top_k,
        )

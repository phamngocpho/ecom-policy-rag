import argparse
import json

from ecom_rag.api.dependencies import build_retrieval_pipeline
from ecom_rag.config import get_settings
from ecom_rag.ingestion.metadata import EffectiveStatus, SourceType
from ecom_rag.retrieval.vector_store import MetadataFilter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query indexed e-commerce policies.")
    parser.add_argument("--query", type=str, required=True, help="Search query text.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of final chunks to return.",
    )
    parser.add_argument(
        "--status",
        type=str,
        choices=[item.value for item in EffectiveStatus],
        default=None,
        help="Filter by effective status.",
    )
    parser.add_argument(
        "--source-type",
        type=str,
        choices=[item.value for item in SourceType],
        default=None,
        help="Filter by source document type.",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Return hybrid RRF results without reranking.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()
    pipeline = build_retrieval_pipeline(settings)

    metadata_filter = None
    if args.status or args.source_type:
        metadata_filter = MetadataFilter(
            effective_status=EffectiveStatus(args.status) if args.status else None,
            source_type=SourceType(args.source_type) if args.source_type else None,
        )

    results = pipeline.retrieve(
        query=args.query,
        metadata_filter=metadata_filter,
        top_k=args.top_k,
        use_reranker=not args.no_rerank,
    )

    output = [
        {
            "rank": idx,
            "score": round(item.score, 6),
            "rrf_score": round(item.rrf_score, 6) if item.rrf_score is not None else None,
            "rerank_score": (
                round(item.rerank_score, 6) if item.rerank_score is not None else None
            ),
            "dense_rank": item.dense_rank,
            "sparse_rank": item.sparse_rank,
            "source_name": item.chunk.source_name,
            "source_type": item.chunk.source_type.value,
            "effective_status": item.chunk.effective_status.value,
            "article": item.chunk.article,
            "clause": item.chunk.clause,
            "text": item.chunk.text,
        }
        for idx, item in enumerate(results, start=1)
    ]
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

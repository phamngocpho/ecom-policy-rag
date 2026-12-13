import argparse
import json
import sys

from ecom_rag.api.dependencies import build_retrieval_pipeline, get_vector_store
from ecom_rag.config import get_settings
from ecom_rag.ingestion.metadata import EffectiveStatus, SourceType
from ecom_rag.retrieval.vector_store import MetadataFilter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query indexed e-commerce policies.")
    parser.add_argument("--query", type=str, default=None, help="Search query text.")
    parser.add_argument(
        "--point",
        type=str,
        default=None,
        help="Print one stored Qdrant point by chunk id instead of searching.",
    )
    parser.add_argument(
        "--full-vector",
        action="store_true",
        help="With --point, include all vector values. The default prints only the first 4.",
    )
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


def format_stored_point(
    point_id: str,
    vector: list[float],
    payload: dict,
    full_vector: bool,
) -> dict:
    stored = {
        "id": point_id,
        "vector_dim": len(vector),
        "vector_head": [round(value, 4) for value in vector[:4]],
        "payload": payload,
    }
    if full_vector:
        stored["vector"] = vector
    return stored


def main() -> None:
    args = build_parser().parse_args()
    if args.point:
        found = get_vector_store().get_point(args.point)
        if found is None:
            print(f"Point not found: {args.point}", file=sys.stderr)
            raise SystemExit(1)
        point_id, vector, payload = found
        print(
            json.dumps(
                format_stored_point(point_id, vector, payload, args.full_vector),
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if not args.query:
        build_parser().error("provide --query to search, or --point to print one stored chunk")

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

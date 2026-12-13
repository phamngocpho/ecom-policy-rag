import argparse
import json
import logging
from pathlib import Path

from ecom_rag.api.dependencies import build_ingestion_pipeline
from ecom_rag.config import get_settings
from ecom_rag.ingestion.pipeline import IngestionPipeline, IngestionSummary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest policy documents into Qdrant.")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Files or directories to ingest. Repeat for several files.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Single file or directory. Used when no paths are given.",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete existing chunks of each input file before embedding it again.",
    )
    return parser


def ingest_targets(
    pipeline: IngestionPipeline,
    targets: list[Path],
    replace: bool,
) -> IngestionSummary:
    summary = IngestionSummary()
    for target in targets:
        if target.is_file():
            current = pipeline.ingest_file(target, replace=replace)
        else:
            current = pipeline.ingest_directory(target, replace=replace)
        summary.documents_processed += current.documents_processed
        summary.chunks_created += current.chunks_created
        summary.chunks_indexed += current.chunks_indexed
        summary.failed_files.extend(current.failed_files)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    settings = get_settings()
    targets = args.paths or [args.input or settings.data_raw_dir]
    summary = ingest_targets(
        pipeline=build_ingestion_pipeline(settings),
        targets=targets,
        replace=args.replace,
    )
    print(json.dumps(summary.model_dump(), indent=2))


if __name__ == "__main__":
    main()

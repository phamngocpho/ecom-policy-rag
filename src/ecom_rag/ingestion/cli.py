import argparse
import json
import logging
from pathlib import Path

from ecom_rag.api.dependencies import build_ingestion_pipeline
from ecom_rag.config import get_settings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Ingest policy documents into Qdrant.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="File or directory path to ingest. Defaults to DATA_RAW_DIR.",
    )
    args = parser.parse_args()

    settings = get_settings()
    target = args.input or settings.data_raw_dir
    pipeline = build_ingestion_pipeline(settings)

    if target.is_file():
        summary = pipeline.ingest_file(target)
    else:
        summary = pipeline.ingest_directory(target)

    print(json.dumps(summary.model_dump(), indent=2))


if __name__ == "__main__":
    main()

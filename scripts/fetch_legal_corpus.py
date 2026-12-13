import argparse
import json
import logging
import re
import time
from pathlib import Path

import httpx
from lxml import html as lxml_html
from pydantic import BaseModel

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
logger = logging.getLogger(__name__)


class LegalSource(BaseModel):
    filename: str
    format: str
    url: str
    source_name: str
    source_type: str
    effective_status: str
    effective_date: str | None = None
    amended_by: str | None = None
    content_xpath: str | None = None


def extract_clean_legal_text(html_content: str, content_xpath: str | None = None) -> str:
    tree = lxml_html.fromstring(html_content)
    xpaths = [content_xpath] if content_xpath else [
        '//*[@id="tab_noi_dung_vb"]',
        '//*[contains(@class, "ssr-key-content")]',
    ]
    root = tree
    for expr in xpaths:
        if not expr:
            continue
        matched = tree.xpath(expr)
        if matched:
            root = matched[0]
            break

    for tag in root.xpath(".//script | .//style | .//noscript"):
        parent = tag.getparent()
        if parent is not None:
            parent.remove(tag)

    lines: list[str] = []
    for block in root.xpath(".//p | .//h1 | .//h2 | .//h3 | .//h4 | .//li | .//tr"):
        text = " ".join(block.text_content().split())
        if text:
            lines.append(text)

    if not lines:
        raw = root.text_content()
        lines = [" ".join(line.split()) for line in raw.splitlines() if line.strip()]

    deduped: list[str] = []
    for line in lines:
        if not deduped or deduped[-1] != line:
            deduped.append(line)

    cleaned = "\n".join(deduped)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def fetch_corpus(
    sources_path: Path,
    output_dir: Path,
    clean_output_dir: bool = False,
) -> list[dict[str, object]]:
    raw_sources = json.loads(sources_path.read_text(encoding="utf-8"))
    sources = [LegalSource.model_validate(item) for item in raw_sources]
    output_dir.mkdir(parents=True, exist_ok=True)

    if clean_output_dir:
        for existing in output_dir.iterdir():
            if existing.is_file() and existing.name != ".gitkeep":
                existing.unlink()

    summary: list[dict[str, object]] = []
    with httpx.Client(
        timeout=30.0,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        total = len(sources)
        for idx, source in enumerate(sources, start=1):
            if idx > 1:
                time.sleep(0.8)
            logger.info("[%d/%d] Fetching %s (%s)", idx, total, source.filename, source.format)
            response = client.get(source.url)
            response.raise_for_status()
            target_path = output_dir / source.filename

            if source.format == "pdf":
                if not response.content:
                    summary.append({"filename": source.filename, "error": "empty_pdf"})
                    continue
                target_path.write_bytes(response.content)
                size_info = len(response.content)
            else:
                if not response.text.strip():
                    summary.append({"filename": source.filename, "error": "empty_html"})
                    continue
                text = extract_clean_legal_text(response.text, content_xpath=source.content_xpath)
                if not text:
                    summary.append({"filename": source.filename, "error": "empty_extracted_text"})
                    continue
                target_path.write_text(text, encoding="utf-8")
                size_info = len(text)

            meta_path = target_path.with_suffix(".meta.json")
            meta_payload = {
                "source_name": source.source_name,
                "source_type": source.source_type,
                "effective_status": source.effective_status,
                "effective_date": source.effective_date,
                "amended_by": source.amended_by,
            }
            meta_path.write_text(
                json.dumps(meta_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info("[%d/%d] Saved %s (size=%d)", idx, total, source.filename, size_info)
            summary.append(
                {
                    "filename": source.filename,
                    "source_name": source.source_name,
                    "format": source.format,
                    "size": size_info,
                    "status": source.effective_status,
                }
            )
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Fetch real Vietnamese e-commerce legal documents.")
    parser.add_argument(
        "--sources",
        type=Path,
        default=Path("configs/legal_sources.json"),
        help="Path to legal sources manifest JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw"),
        help="Target directory for downloaded documents and metadata.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing files in output directory before fetching.",
    )
    args = parser.parse_args()

    result = fetch_corpus(args.sources, args.output, clean_output_dir=args.clean)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

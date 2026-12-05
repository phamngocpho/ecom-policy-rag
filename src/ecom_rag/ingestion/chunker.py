import json
import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from ecom_rag.ingestion.metadata import PolicyChunk, RawDocument, build_chunk_id


class ChunkingRules(BaseModel):
    chapter_pattern: str = r"^(?:CHAPTER|Chapter)\s+([IVXLCDM\d]+)(?:[.:\-\s]+(.*))?$"
    article_pattern: str = r"^(?:ARTICLE|Article)\s+(\d+[a-zA-Z]?)(?:[.:\-\s]+(.*))?$"
    clause_pattern: str = r"^(?:(?:CLAUSE|Clause)\s+)?(\d+)\.\s+(.+)$"


def load_chunking_rules(rules_path: Path | None) -> ChunkingRules:
    if rules_path and rules_path.is_file():
        data = json.loads(rules_path.read_text(encoding="utf-8"))
        return ChunkingRules.model_validate(data)
    return ChunkingRules()


@dataclass
class _ArticleSection:
    chapter: str | None
    article: str
    article_title: str | None
    header_line: str
    body_lines: list[str]


class LegalDocumentChunker:
    def __init__(
        self,
        rules: ChunkingRules | None = None,
        max_chars: int = 1500,
        overlap_chars: int = 150,
    ) -> None:
        self.rules = rules or ChunkingRules()
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self._chapter_re = re.compile(self.rules.chapter_pattern)
        self._article_re = re.compile(self.rules.article_pattern)
        self._clause_re = re.compile(self.rules.clause_pattern)

    def chunk_document(self, document: RawDocument) -> list[PolicyChunk]:
        normalized = self._normalize_text(document.content)
        if not normalized:
            return []

        preamble_lines, articles = self._parse_articles(normalized)
        draft_chunks: list[tuple[str | None, str | None, str | None, str | None, str]] = []

        if not articles:
            for piece in self._split_long_text(normalized, self.max_chars):
                draft_chunks.append((None, None, None, None, piece))
        else:
            preamble_text = "\n".join(preamble_lines).strip()
            if preamble_text:
                for piece in self._split_long_text(preamble_text, self.max_chars):
                    draft_chunks.append((None, None, None, None, piece))

            for section in articles:
                draft_chunks.extend(self._chunk_article(section))

        meta = document.metadata
        chunks: list[PolicyChunk] = []
        for idx, (chapter, article, article_title, clause, text) in enumerate(draft_chunks):
            cleaned = text.strip()
            if not cleaned:
                continue
            chunks.append(
                PolicyChunk(
                    chunk_id=build_chunk_id(meta.doc_id, idx),
                    doc_id=meta.doc_id,
                    source_name=meta.source_name,
                    source_type=meta.source_type,
                    effective_status=meta.effective_status,
                    effective_date=meta.effective_date,
                    file_path=meta.file_path,
                    chapter=chapter,
                    article=article,
                    article_title=article_title,
                    clause=clause,
                    chunk_index=idx,
                    text=cleaned,
                )
            )
        return chunks

    def _normalize_text(self, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [line.strip() for line in text.split("\n")]
        cleaned = "\n".join(lines)
        return re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    def _parse_articles(self, text: str) -> tuple[list[str], list[_ArticleSection]]:
        preamble_lines: list[str] = []
        articles: list[_ArticleSection] = []
        current_chapter: str | None = None
        current_article: _ArticleSection | None = None

        for line in text.split("\n"):
            if not line:
                if current_article is not None:
                    current_article.body_lines.append("")
                elif preamble_lines:
                    preamble_lines.append("")
                continue

            chapter_match = self._chapter_re.match(line)
            if chapter_match:
                current_chapter = line
                continue

            article_match = self._article_re.match(line)
            if article_match:
                if current_article is not None:
                    articles.append(current_article)
                article_num = article_match.group(1).strip()
                article_title = (article_match.group(2) or "").strip() or None
                current_article = _ArticleSection(
                    chapter=current_chapter,
                    article=article_num,
                    article_title=article_title,
                    header_line=line,
                    body_lines=[],
                )
                continue

            if current_article is not None:
                current_article.body_lines.append(line)
            else:
                preamble_lines.append(line)

        if current_article is not None:
            articles.append(current_article)

        return preamble_lines, articles

    def _chunk_article(
        self, section: _ArticleSection
    ) -> list[tuple[str | None, str | None, str | None, str | None, str]]:
        body = "\n".join(section.body_lines).strip()
        full_text = f"{section.header_line}\n{body}".strip() if body else section.header_line

        if len(full_text) <= self.max_chars:
            return [
                (
                    section.chapter,
                    section.article,
                    section.article_title,
                    None,
                    full_text,
                )
            ]

        clauses = self._split_into_clauses(section.body_lines)
        results: list[tuple[str | None, str | None, str | None, str | None, str]] = []
        header_prefix = f"{section.header_line}\n"
        body_budget = max(self.max_chars - len(header_prefix), 100)

        if not clauses:
            for piece in self._split_long_text(body, body_budget):
                results.append(
                    (
                        section.chapter,
                        section.article,
                        section.article_title,
                        None,
                        f"{header_prefix}{piece}".strip(),
                    )
                )
            return results

        for clause_num, clause_text in clauses:
            for piece in self._split_long_text(clause_text, body_budget):
                results.append(
                    (
                        section.chapter,
                        section.article,
                        section.article_title,
                        clause_num,
                        f"{header_prefix}{piece}".strip(),
                    )
                )
        return results

    def _split_into_clauses(self, lines: list[str]) -> list[tuple[str | None, str]]:
        clauses: list[tuple[str | None, list[str]]] = []
        current_num: str | None = None
        current_lines: list[str] = []

        for line in lines:
            if not line:
                if current_lines:
                    current_lines.append("")
                continue

            clause_match = self._clause_re.match(line)
            if clause_match:
                if current_lines:
                    clauses.append((current_num, current_lines))
                current_num = clause_match.group(1).strip()
                current_lines = [line]
            else:
                current_lines.append(line)

        if current_lines:
            clauses.append((current_num, current_lines))

        has_numbered_clause = any(num is not None for num, _ in clauses)
        if not has_numbered_clause:
            return []

        return [(num, "\n".join(c_lines).strip()) for num, c_lines in clauses if any(c_lines)]

    def _split_long_text(self, text: str, max_len: int) -> list[str]:
        text = text.strip()
        if not text:
            return []
        if len(text) <= max_len:
            return [text]

        chunks: list[str] = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + max_len, text_len)
            if end < text_len:
                split_at = self._find_split_point(text, start, end)
                if split_at > start:
                    end = split_at

            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)

            if end >= text_len:
                break

            next_start = max(end - self.overlap_chars, start + 1)
            start = next_start

        return chunks

    def _find_split_point(self, text: str, start: int, end: int) -> int:
        window = text[start:end]
        for delimiter in ("\n\n", "\n", ". ", "; ", " "):
            pos = window.rfind(delimiter)
            if pos > len(window) // 3:
                return start + pos + len(delimiter)
        return end

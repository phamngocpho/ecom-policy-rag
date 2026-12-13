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
    part_pattern: str = r"^(?P<number>[IVXLCDM]+|[A-Z])\.\s+(?P<title>.+)$"
    section_pattern: str = r"^(?P<number>\d+)\.\s+(?P<title>.+)$"
    subsection_pattern: str = r"^(?P<number>\d+(?:\.\d+)+)\.?\s+(?P<title>.+)$"
    heading_max_chars: int = 120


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


@dataclass
class _OutlineBlock:
    chapter: str | None
    section: str
    title: str | None
    header_line: str
    parent_header: str | None
    body_lines: list[str]


@dataclass
class _DraftChunk:
    text: str
    chapter: str | None = None
    article: str | None = None
    article_title: str | None = None
    clause: str | None = None
    section: str | None = None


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
        self._part_re = re.compile(self.rules.part_pattern)
        self._section_re = re.compile(self.rules.section_pattern)
        self._subsection_re = re.compile(self.rules.subsection_pattern)

    def chunk_document(self, document: RawDocument) -> list[PolicyChunk]:
        normalized = self._normalize_text(document.content)
        if not normalized:
            return []

        preamble_lines, articles = self._parse_articles(normalized)
        draft_chunks: list[_DraftChunk] = []

        if articles:
            draft_chunks.extend(self._drafts_from_preamble(preamble_lines))
            for section in articles:
                draft_chunks.extend(self._chunk_article(section))
        else:
            outline_preamble, blocks = self._parse_outline(normalized)
            if not blocks:
                for piece in self._split_long_text(normalized, self.max_chars):
                    draft_chunks.append(_DraftChunk(text=piece))
            else:
                draft_chunks.extend(self._drafts_from_preamble(outline_preamble))
                for block in blocks:
                    draft_chunks.extend(self._chunk_outline_block(block))

        meta = document.metadata
        chunks: list[PolicyChunk] = []
        for idx, draft in enumerate(draft_chunks):
            cleaned = draft.text.strip()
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
                    amended_by=meta.amended_by,
                    file_path=meta.file_path,
                    chapter=draft.chapter,
                    article=draft.article,
                    article_title=draft.article_title,
                    clause=draft.clause,
                    section=draft.section,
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

    def _drafts_from_preamble(self, lines: list[str]) -> list[_DraftChunk]:
        preamble_text = "\n".join(lines).strip()
        if not preamble_text:
            return []
        return [_DraftChunk(text=piece) for piece in self._split_long_text(preamble_text, self.max_chars)]

    def _chunk_article(self, section: _ArticleSection) -> list[_DraftChunk]:
        body = "\n".join(section.body_lines).strip()
        full_text = f"{section.header_line}\n{body}".strip() if body else section.header_line

        if len(full_text) <= self.max_chars:
            return [
                _DraftChunk(
                    text=full_text,
                    chapter=section.chapter,
                    article=section.article,
                    article_title=section.article_title,
                )
            ]

        clauses = self._split_into_clauses(section.body_lines)
        header_prefix = f"{section.header_line}\n"
        body_budget = max(self.max_chars - len(header_prefix), 100)
        pieces = clauses or [(None, body)]
        results: list[_DraftChunk] = []
        for clause_num, clause_text in pieces:
            for piece in self._split_long_text(clause_text, body_budget):
                results.append(
                    _DraftChunk(
                        text=f"{header_prefix}{piece}".strip(),
                        chapter=section.chapter,
                        article=section.article,
                        article_title=section.article_title,
                        clause=clause_num,
                    )
                )
        return results

    def _parse_outline(self, text: str) -> tuple[list[str], list[_OutlineBlock]]:
        preamble_lines: list[str] = []
        blocks: list[_OutlineBlock] = []
        current_part: str | None = None
        current_block: _OutlineBlock | None = None
        last_top_header: str | None = None

        for line in text.split("\n"):
            if not line:
                if current_block is not None:
                    current_block.body_lines.append("")
                elif preamble_lines:
                    preamble_lines.append("")
                continue

            part_match = self._part_re.match(line)
            if part_match and self._is_heading_title(part_match.group("title")):
                if current_block is not None:
                    blocks.append(current_block)
                    current_block = None
                current_part = line
                last_top_header = None
                continue

            numbered = self._match_numbered_heading(line)
            if numbered is not None:
                number, title = numbered
                if current_block is not None:
                    blocks.append(current_block)
                parent_header = None
                if "." in number and last_top_header is not None:
                    parent_header = last_top_header
                else:
                    last_top_header = line
                current_block = _OutlineBlock(
                    chapter=current_part,
                    section=number,
                    title=title,
                    header_line=line,
                    parent_header=parent_header,
                    body_lines=[],
                )
                continue

            if current_block is not None:
                current_block.body_lines.append(line)
            else:
                preamble_lines.append(line)

        if current_block is not None:
            blocks.append(current_block)
        return preamble_lines, blocks

    def _match_numbered_heading(self, line: str) -> tuple[str, str] | None:
        match = self._subsection_re.match(line) or self._section_re.match(line)
        if match is None or not self._is_heading_title(match.group("title")):
            return None
        return match.group("number"), match.group("title").strip()

    def _is_heading_title(self, title: str) -> bool:
        compact = " ".join(title.split())
        if not compact or len(compact) > self.rules.heading_max_chars:
            return False
        return ". " not in compact

    def _chunk_outline_block(self, block: _OutlineBlock) -> list[_DraftChunk]:
        body = "\n".join(block.body_lines).strip()
        header_lines = [line for line in (block.parent_header, block.header_line) if line]
        header_prefix = "\n".join(header_lines)
        full_text = f"{header_prefix}\n{body}".strip() if body else header_prefix
        if len(full_text) <= self.max_chars:
            return [
                _DraftChunk(
                    text=full_text,
                    chapter=block.chapter,
                    section=block.section,
                    article_title=block.title,
                )
            ]

        body_budget = max(self.max_chars - len(header_prefix) - 1, 100)
        return [
            _DraftChunk(
                text=f"{header_prefix}\n{piece}".strip(),
                chapter=block.chapter,
                section=block.section,
                article_title=block.title,
            )
            for piece in self._split_long_text(body, body_budget)
        ]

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

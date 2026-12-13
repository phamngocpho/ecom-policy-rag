def find_highlighted_span(document: str, excerpt: str) -> tuple[int, int] | None:
    doc_lines = document.splitlines()
    nonempty = [(index, line.strip()) for index, line in enumerate(doc_lines) if line.strip()]
    excerpt_lines = [line.strip() for line in excerpt.splitlines() if line.strip()]
    if not excerpt_lines or not nonempty:
        return None

    texts = [text for _, text in nonempty]
    for length in range(len(excerpt_lines), 0, -1):
        for start in range(len(excerpt_lines) - length + 1):
            needle = excerpt_lines[start : start + length]
            at = _index_of(texts, needle)
            if at is None:
                continue
            first = nonempty[at][0] + 1
            last = nonempty[at + length - 1][0] + 1
            return first, last
    return None


def _index_of(haystack: list[str], needle: list[str]) -> int | None:
    width = len(needle)
    if width == 0 or width > len(haystack):
        return None
    last = len(haystack) - width + 1
    for index in range(last):
        if haystack[index : index + width] == needle:
            return index
    return None

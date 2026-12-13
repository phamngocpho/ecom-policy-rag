from pathlib import Path

from fastapi.testclient import TestClient

from ecom_rag.api.dependencies import get_settings, get_vector_store
from ecom_rag.api.main import create_app
from ecom_rag.config import Settings
from ecom_rag.generation.excerpt import find_highlighted_span


def test_highlight_uses_the_longest_contiguous_passage() -> None:
    document = (
        "1. Parent heading\n"
        "something else\n"
        "1.2. Duties\n"
        "ii. Remove illegal listings within 7 days\n"
        "iii. Other duty"
    )
    excerpt = (
        "1. Parent heading\n"
        "1.2. Duties\n"
        "ii. Remove illegal listings within 7 days"
    )

    assert find_highlighted_span(document, excerpt) == (3, 4)


def test_shopee_takedown_line_is_located() -> None:
    document = Path("data/raw/shopee_quy_che_hoat_dong.txt").read_text(encoding="utf-8")
    lines = document.splitlines()
    target = next(
        number
        for number, line in enumerate(lines, start=1)
        if line.startswith("ii. Gỡ bỏ thông tin về hàng hóa")
    )
    excerpt = "1. Dòng tiêu đề không đứng cạnh\n" + lines[target - 1]

    assert find_highlighted_span(document, excerpt) == (target, target)


def test_chunk_source_returns_highlighted_lines(tmp_path: Path) -> None:
    source = tmp_path / "policy.txt"
    source.write_text(
        "Mở đầu\n\nii. Gỡ bỏ thông tin trong vòng 7 ngày\niii. Việc khác\n",
        encoding="utf-8",
    )

    class Store:
        def get_payload(self, point_id: str) -> dict | None:
            if point_id != "chunk-1":
                return None
            return {
                "source_name": "Shopee",
                "file_path": source.as_posix(),
                "text": "1. Tiêu đề ở chỗ khác\nii. Gỡ bỏ thông tin trong vòng 7 ngày",
                "article": None,
                "section": "1.2",
            }

    app = create_app()
    app.dependency_overrides[get_vector_store] = lambda: Store()
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        data_raw_dir=tmp_path,
    )
    client = TestClient(app)

    response = client.get("/chunks/chunk-1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["start_line"] == 3
    assert payload["end_line"] == 3
    highlighted = [line["number"] for line in payload["lines"] if line["highlighted"]]
    assert highlighted == [3]

    missing = client.get("/chunks/missing")
    assert missing.status_code == 404

    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    class OutsideStore:
        def get_payload(self, point_id: str) -> dict | None:
            return {
                "source_name": "Secret",
                "file_path": str(Path.cwd() / ".env"),
                "text": "secret",
            }

    app.dependency_overrides[get_vector_store] = lambda: OutsideStore()
    blocked = client.get("/chunks/chunk-1")
    assert blocked.status_code == 404

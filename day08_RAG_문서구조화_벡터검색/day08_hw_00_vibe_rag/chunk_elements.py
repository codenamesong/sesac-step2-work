"""파싱된 요소를 요소 단위 청크로 저장합니다."""

import json
from pathlib import Path

from langchain_core.documents import Document


def make_element_chunks(parsed_items):
    """파싱된 요소 하나를 metadata를 유지한 Document 청크 하나로 만듭니다."""
    return [
        Document(page_content=item["page_content"], metadata=item["metadata"])
        for item in parsed_items
    ]


def main():
    task_dir = Path(__file__).resolve().parent
    input_path = task_dir / "outputs" / "parsed_elements.json"
    output_path = task_dir / "outputs" / "chunks.json"

    parsed_items = json.loads(input_path.read_text(encoding="utf-8"))
    chunks = make_element_chunks(parsed_items)
    saved_chunks = [
        {"page_content": chunk.page_content, "metadata": chunk.metadata}
        for chunk in chunks
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(saved_chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"청크 수: {len(chunks)}개")
    print(f"저장한 파일: {output_path}")


if __name__ == "__main__":
    main()

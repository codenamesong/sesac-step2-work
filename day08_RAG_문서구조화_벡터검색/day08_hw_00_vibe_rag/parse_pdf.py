"""안내서를 요소별로 파싱해 원본 쪽과 절 이름을 붙여 저장합니다."""

import json
import os
import re
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

from dotenv import load_dotenv
from langchain_upstage import UpstageDocumentParseLoader


class _TextExtractor(HTMLParser):
    """파싱 요소의 HTML에서 표시 텍스트를 꺼냅니다."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(value):
    parser = _TextExtractor()
    parser.feed(value)
    return " ".join(" ".join(parser.parts).split())


def original_page_for(page_elements, pdf_page):
    # 쪽 표기는 paragraph 요소에 숫자만 있거나 '청년층 21'처럼 들어 있습니다.
    numbers = {
        int(match.group(1))
        for element in page_elements
        if element.metadata.get("category") in {"paragraph", "footer"}
        for match in [
            re.fullmatch(
                r"\s*(?:청년층\s*)?(\d{1,3})\s*",
                html_to_text(element.page_content),
            )
        ]
        if match
    }
    if len(numbers) != 1:
        page_texts = [
            html_to_text(element.page_content)
            for element in page_elements
            if html_to_text(element.page_content)
        ]
        raise ValueError(
            f"PDF 쪽 {pdf_page}에서 '청년층 + 쪽 번호'를 하나 찾지 못했습니다: "
            f"{page_texts[-5:]}"
        )
    return numbers.pop()


def section_from_header(elements, pdf_page):
    page_elements = [
        element
        for element in elements
        if element.metadata.get("page") == pdf_page
    ]
    for index, element in enumerate(page_elements):
        if element.metadata.get("category") != "header":
            continue
        header = html_to_text(element.page_content)
        # 머리글에 항목 번호가 함께 있으면 번호를 떼고 절 이름만 남깁니다.
        section = re.sub(r"^\s*\d+\s*", "", header).strip()
        if section:
            return section
        # PDF에서는 항목 번호와 절 이름이 별도 요소로 나뉘기도 합니다.
        if index + 1 < len(page_elements):
            following = page_elements[index + 1]
            if following.metadata.get("category") == "paragraph":
                section = html_to_text(following.page_content)
                if section and len(section) <= 20 and " " not in section:
                    return section
    return None


def main():
    load_dotenv()
    api_key = os.getenv("UPSTAGE_API_KEY")
    if not api_key:
        raise RuntimeError("8일차 폴더의 .env에서 UPSTAGE_API_KEY를 찾지 못했습니다.")

    task_dir = Path(__file__).resolve().parent
    pdf_path = task_dir / "data" / "youth_welfare_2026.pdf"
    output_path = task_dir / "outputs" / "parsed_elements.json"

    loader = UpstageDocumentParseLoader(
        file_path=str(pdf_path),
        split="element",
        coordinates=False,
        api_key=api_key,
    )
    elements = loader.load()

    elements_by_page = defaultdict(list)
    for element in elements:
        elements_by_page[element.metadata["page"]].append(element)

    saved_elements = []
    active_section = None
    for pdf_page in sorted(elements_by_page):
        page_elements = elements_by_page[pdf_page]
        detected_section = section_from_header(page_elements, pdf_page)
        if detected_section:
            active_section = detected_section
        if not active_section:
            details = [
                (element.metadata.get("category"), html_to_text(element.page_content)[:100])
                for element in page_elements[:12]
            ]
            raise ValueError(
                f"PDF 쪽 {pdf_page}에서 절 이름을 찾지 못했습니다. "
                f"앞쪽 파싱 요소: {details}"
            )

        original_page = original_page_for(page_elements, pdf_page)
        for element in page_elements:
            metadata = dict(element.metadata)
            metadata["pdf_page"] = pdf_page
            metadata["page"] = original_page
            metadata["section"] = active_section
            saved_elements.append(
                {"page_content": element.page_content, "metadata": metadata}
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(saved_elements, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"저장한 요소: {len(saved_elements)}개")
    print(f"저장한 파일: {output_path}")


if __name__ == "__main__":
    main()

import tempfile
import unittest
from pathlib import Path

from docx import Document

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.document_ingestion import parse_document
from services.knowledge_base import split_text


class DocumentIngestionTests(unittest.TestCase):
    def test_docx_parser_preserves_heading_and_table_content(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recipe.docx"
            document = Document()
            document.add_heading("番茄炒蛋", level=1)
            document.add_paragraph("鸡蛋先炒后盛出。")
            table = document.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "食材"
            table.cell(0, 1).text = "用量"
            table.cell(1, 0).text = "鸡蛋"
            table.cell(1, 1).text = "3 个"
            document.save(path)

            content = parse_document(path)

        self.assertIn("# 番茄炒蛋", content)
        self.assertIn("鸡蛋先炒后盛出", content)
        self.assertIn("| 鸡蛋 | 3 个 |", content)

    def test_heading_based_chunks_keep_their_section_title(self) -> None:
        chunks = split_text(
            "# 红烧肉\n五花肉。" * 10,
            chunk_size=20,
            overlap=3,
        )

        self.assertTrue(chunks)
        self.assertTrue(all(chunk.startswith("# 红烧肉") for chunk in chunks))

    def test_parser_rejects_unsupported_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recipe.doc"
            path.write_text("not supported", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Only PDF"):
                parse_document(path)


if __name__ == "__main__":
    unittest.main()

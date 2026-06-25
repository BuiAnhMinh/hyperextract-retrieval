from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.tantivy_index import (
    SCHEMA_VERSION,
    TantivyLexicalIndex,
    build_query_text,
    build_tantivy_index_from_rows,
)
from app.text import tokenize


class TantivyIndexTests(unittest.TestCase):
    def test_build_query_text_includes_metadata_filters(self) -> None:
        query = build_query_text(
            ["to", "chuc"],
            document_numbers=["31/2026/QĐ-UBND"],
            law_ids=["697279"],
            levels=["article"],
        )
        self.assertIn("document_number_norm", query)
        self.assertIn("document_law_id", query)
        self.assertIn("part_level", query)

    def test_tantivy_search_prefers_matching_document_number(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            rows = [
                {
                    "id": 1,
                    "retrieval_key": "697279:dieu_9",
                    "document_law_id": "697279",
                    "document_number": "31/2026/QĐ-UBND",
                    "document_title": "Quyết định 31/2026/QĐ-UBND",
                    "part_level": "article",
                    "part_title": "Điều 9. Tổ chức thực hiện",
                    "article_title": "Điều 9. Tổ chức thực hiện",
                    "ancestor_titles": [],
                    "content": "Điều 9. Tổ chức thực hiện",
                    "search_text": "Tổ chức thực hiện",
                    "token": tokenize("Tổ chức thực hiện"),
                },
                {
                    "id": 2,
                    "retrieval_key": "697050:dieu_2",
                    "document_law_id": "697050",
                    "document_number": "81/KH-UBND",
                    "document_title": "Kế hoạch 81/KH-UBND",
                    "part_level": "article",
                    "part_title": "Điều 2. Tổ chức thực hiện",
                    "article_title": "Điều 2. Tổ chức thực hiện",
                    "ancestor_titles": [],
                    "content": "Điều 2. Tổ chức thực hiện",
                    "search_text": "Tổ chức thực hiện",
                    "token": tokenize("Tổ chức thực hiện"),
                },
            ]
            build_tantivy_index_from_rows(
                rows,
                Path(directory),
                heap_size=16_000_000,
                replace=True,
            )
            index = TantivyLexicalIndex.open(
                type("Settings", (), {"tantivy_index_path": directory, "tantivy_search_limit": 20})()
            )
            self.assertIsNotNone(index)
            results = index.search(
                query_tokens=tokenize("31/2026/QD-UBND tổ chức thực hiện"),
                document_numbers=["31/2026/QD-UBND"],
                law_ids=[],
                levels=[],
                top_k=5,
            )
            self.assertEqual(results[0][0], "697279:dieu_9")
            self.assertEqual(
                index.law_ids_for_document_numbers(["31/2026/QD-UBND"]),
                ["697279"],
            )

    def test_open_rejects_stale_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            build_tantivy_index_from_rows(
                [
                    {
                        "id": 1,
                        "retrieval_key": "697279:dieu_9",
                        "document_law_id": "697279",
                        "document_number": "31/2026/QĐ-UBND",
                        "document_title": "Quyết định 31/2026/QĐ-UBND",
                        "part_level": "article",
                        "part_title": "Điều 9. Tổ chức thực hiện",
                        "article_title": "Điều 9. Tổ chức thực hiện",
                        "ancestor_titles": [],
                        "search_text": "Tổ chức thực hiện",
                        "token": ["tổ_chức", "thực_hiện"],
                    }
                ],
                Path(directory),
                heap_size=16_000_000,
                replace=True,
            )
            Path(directory, "manifest.json").write_text(
                f'{{"schema_version": {SCHEMA_VERSION - 1}}}',
                encoding="utf-8",
            )

            self.assertIsNone(
                TantivyLexicalIndex.open(
                    type("Settings", (), {"tantivy_index_path": directory, "tantivy_search_limit": 20})()
                )
            )


if __name__ == "__main__":
    unittest.main()

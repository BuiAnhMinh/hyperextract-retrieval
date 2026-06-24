from __future__ import annotations

import unittest
from dataclasses import replace
from collections import Counter, defaultdict
import math

from app.config import Settings
from app.index import build_chunks


def bm25_first(tokens_by_doc: list[list[str]], query_tokens: list[str]) -> int:
    doc_lengths = [len(tokens) for tokens in tokens_by_doc]
    avg_doc_len = sum(doc_lengths) / len(doc_lengths)
    postings = defaultdict(list)
    for index, tokens in enumerate(tokens_by_doc):
        for token, frequency in Counter(tokens).items():
            postings[token].append((index, frequency))
    scores = defaultdict(float)
    for token in query_tokens:
        rows = postings[token]
        idf = math.log((len(tokens_by_doc) - len(rows) + 0.5) / (len(rows) + 0.5) + 1)
        for index, frequency in rows:
            denominator = frequency + 1.2 * (1 - 0.75 + 0.75 * doc_lengths[index] / avg_doc_len)
            scores[index] += idf * (frequency * 2.2 / denominator)
    return max(scores.items(), key=lambda item: item[1])[0]


def source_row(**overrides):
    row = {
        "legal_document_fk": 1, "document_law_id": "238640", "document_id": "doc-1",
        "document_title": "Luật Hôn nhân và gia đình", "document_number": "52/2014/QH13",
        "document_type": "Luật", "document_field": "Hôn nhân", "issuer": "Quốc hội",
        "signer": "", "issued_at": None, "effective_at": None, "document_status": "Còn hiệu lực",
        "document_updated_at": None, "legal_document_part_fk": 1, "part_id": "dieu_8",
        "parent_part_id": "", "part_level": "article", "part_title": "Điều 8. Điều kiện kết hôn",
        "content": "Điều 8. Điều kiện kết hôn", "part_ordinal": 1, "source_citations": [],
        "source_table": None, "source_part_updated_at": None,
    }
    row.update(overrides)
    return row


class IndexTests(unittest.TestCase):
    def test_build_chunks_attaches_article_context(self) -> None:
        rows = [
            source_row(),
            source_row(
                legal_document_part_fk=2, part_id="khoan_1_dieu_8", parent_part_id="dieu_8",
                part_level="clause", part_title="1. Nam từ đủ hai mươi tuổi",
                content="Nam từ đủ hai mươi tuổi trở lên.", part_ordinal=2,
            ),
        ]
        chunks = build_chunks(rows, [], replace(Settings(), chunk_max_chars=500))
        clause = next(row for row in chunks if row["part_id"] == "khoan_1_dieu_8")
        self.assertEqual(clause["article_part_id"], "dieu_8")
        self.assertIn("Điều 8. Điều kiện kết hôn", clause["ancestor_titles"])

    def test_bm25_prefers_matching_legal_part(self) -> None:
        self.assertEqual(
            bm25_first(
                [["ket", "hon", "hon", "nhan"], ["dau", "tu", "doanh", "nghiep"]],
                ["ket", "hon"],
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main()

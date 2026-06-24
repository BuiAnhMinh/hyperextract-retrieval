from __future__ import annotations

import unittest

from app.benchmark import document_label, generate_questions, gold_item


def sample_row(**overrides):
    row = {
        "legal_document_part_fk": 310,
        "document_law_id": "238640",
        "document_id": "doc-1",
        "document_title": "Luật Hôn nhân và gia đình 2014",
        "document_number": "52/2014/QH13",
        "document_type": "Luật",
        "document_field": "Quyền dân sự",
        "issuer": "Quốc hội",
        "part_id": "khoan_1_dieu_8",
        "part_level": "clause",
        "part_title": "1. Nam từ đủ hai mươi tuổi trở lên, nữ từ đủ mười tám tuổi trở lên",
        "article_part_id": "dieu_8",
        "article_title": "Điều 8. Điều kiện kết hôn",
        "retrieval_key": "238640:dieu_8",
        "content": "Nam từ đủ hai mươi tuổi trở lên, nữ từ đủ mười tám tuổi trở lên.",
    }
    row.update(overrides)
    return row


class BenchmarkTests(unittest.TestCase):
    def test_document_label_keeps_short_title_and_number(self) -> None:
        self.assertEqual(
            document_label(sample_row()),
            "Luật Hôn nhân và gia đình 2014 (52/2014/QH13)",
        )

    def test_generate_questions_prefers_article_and_part_topics(self) -> None:
        questions = generate_questions(sample_row(), max_variants=2)
        self.assertEqual(len(questions), 2)
        self.assertTrue(all(item.question.endswith("?") for item in questions))
        self.assertIn("Điều kiện kết hôn", questions[0].question)
        self.assertEqual(questions[0].question_type, "article_topic")
        self.assertEqual(questions[1].question_type, "part_specific")

    def test_gold_item_matches_evaluator_fields(self) -> None:
        question = generate_questions(sample_row(), max_variants=1)[0]
        item = gold_item(sample_row(), question, snippet_chars=80)
        self.assertEqual(item["expected_retrieval_keys"], ["238640:dieu_8"])
        self.assertEqual(item["expected_part_refs"], ["238640:khoan_1_dieu_8"])
        self.assertEqual(item["expected_legal_document_part_ids"], [310])
        self.assertEqual(item["gold_article_part_id"], "dieu_8")
        self.assertIn("gold_snippet", item)

    def test_generate_questions_skips_unwieldy_topics(self) -> None:
        row = sample_row(
            article_title="Điều 2. " + " ".join(["quy trình nội bộ"] * 20),
            part_title="1. " + " ".join(["quy trình nội bộ"] * 20),
        )
        self.assertEqual(generate_questions(row, max_variants=3), [])


if __name__ == "__main__":
    unittest.main()

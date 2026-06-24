from __future__ import annotations

import unittest

from app.retrieval import (
    extract_document_numbers,
    fuse_scores,
    normalize_document_number,
    specific_requested_articles,
)


class RetrievalTests(unittest.TestCase):
    def test_fusion_rewards_presence_in_both_channels(self) -> None:
        rows = fuse_scores(
            {"both": 2.0, "lexical": 1.0},
            {"both": 0.9, "dense": 0.8},
            alpha=0.2,
            both_seen_bonus=0.15,
        )
        self.assertEqual(rows[0][0], "both")

    def test_extract_document_numbers_dedupes_and_keeps_suffix(self) -> None:
        numbers = extract_document_numbers(
            "31/2026/QĐ-UBND quy định gì? So sánh với 31/2026/QD-UBND và 438/QĐ-BTC."
        )
        self.assertEqual(numbers, ["31/2026/QĐ-UBND", "438/QĐ-BTC"])

    def test_document_number_normalization_handles_accentless_queries(self) -> None:
        self.assertEqual(
            normalize_document_number(" 31/2026/QĐ-UBND "),
            normalize_document_number("31/2026/QD-UBND"),
        )

    def test_specific_requested_articles_ignores_plural_reference_lists(self) -> None:
        self.assertEqual(specific_requested_articles("quy định tại các điều 81 82 83"), set())
        self.assertEqual(specific_requested_articles("điều 8 quy định gì"), {"8"})

if __name__ == "__main__":
    unittest.main()

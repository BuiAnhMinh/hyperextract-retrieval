from __future__ import annotations

import unittest

from app.evaluate import first_hit_rank, precision_recall_fbeta


class EvaluateTests(unittest.TestCase):
    def test_first_hit_rank_returns_earliest_gold_match(self) -> None:
        self.assertEqual(first_hit_rank({"b", "c"}, ["a", "b", "c"]), 2)
        self.assertIsNone(first_hit_rank({"z"}, ["a", "b", "c"]))
        self.assertIsNone(first_hit_rank(set(), ["a"]))

    def test_precision_recall_fbeta_single_gold_top_twenty_shape(self) -> None:
        pred = ["gold", *[f"miss-{index}" for index in range(19)]]
        metrics = precision_recall_fbeta({"gold"}, pred, beta=2)
        self.assertEqual(metrics["precision"], 0.05)
        self.assertEqual(metrics["recall"], 1.0)


if __name__ == "__main__":
    unittest.main()

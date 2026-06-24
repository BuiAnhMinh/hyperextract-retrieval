from __future__ import annotations

import unittest

from app.text import iter_chunk_windows, tokenize


class TextTests(unittest.TestCase):
    def test_tokenize_adds_unaccented_vietnamese_forms(self) -> None:
        tokens = tokenize("Quyền kết hôn của công dân")
        self.assertIn("quyền", tokens)
        self.assertIn("quyen", tokens)
        self.assertIn("kết_hôn", tokens)
        self.assertIn("ket_hon", tokens)

    def test_chunk_windows_terminate_and_overlap(self) -> None:
        text = ("Một đoạn nội dung pháp luật khá dài. " * 80).strip()
        windows = list(iter_chunk_windows(text, max_chars=300, overlap=40))
        self.assertGreater(len(windows), 2)
        self.assertEqual(windows[0][0], 0)
        self.assertEqual(windows[-1][1], len(text))
        self.assertTrue(all(start < end for start, end in windows))
        self.assertTrue(all(windows[i + 1][0] < windows[i][1] for i in range(len(windows) - 1)))


if __name__ == "__main__":
    unittest.main()

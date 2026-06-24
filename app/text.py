from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from functools import lru_cache

from app.config import get_settings


STOPWORDS = {
    "bị", "bởi", "các", "cái", "cần", "cho", "có", "của", "đã", "để",
    "đến", "được", "gì", "hay", "khi", "là", "làm", "mà", "một", "nào",
    "này", "như", "những", "ở", "phải", "qua", "ra", "sau", "sẽ", "thì",
    "theo", "trong", "từ", "và", "về", "việc", "với",
}
WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def strip_accents(value: str) -> str:
    value = value.replace("đ", "d").replace("Đ", "D")
    return "".join(
        char for char in unicodedata.normalize("NFD", value)
        if unicodedata.category(char) != "Mn"
    )


def normalize_text(value: str) -> str:
    words = WORD_RE.findall(unicodedata.normalize("NFC", value or "").casefold())
    return " ".join(words)


@lru_cache(maxsize=1)
def _underthesea_word_tokenize():
    try:
        from underthesea import word_tokenize
    except ImportError:
        return None
    return word_tokenize


def _raw_tokens(value: str) -> list[str]:
    settings = get_settings()
    text = unicodedata.normalize("NFC", value or "")
    if settings.tokenizer == "underthesea":
        word_tokenize = _underthesea_word_tokenize()
        if word_tokenize is not None:
            return str(word_tokenize(text, format="text")).split()
        # Keep tests and minimal installs usable, but make production guidance
        # explicit via pyproject/README. Query/index tokenization still remains
        # symmetric when this fallback is used.
    return WORD_RE.findall(text.casefold())


def tokenize(value: str) -> list[str]:
    settings = get_settings()
    words = [token.casefold() for token in _raw_tokens(value)]
    tokens: list[str] = []
    for word in words:
        if len(word) < 2:
            continue
        if settings.tokenize_remove_stopwords and word in STOPWORDS:
            continue
        tokens.append(word)
        plain = strip_accents(word)
        if settings.tokenize_add_unaccented and plain != word:
            tokens.append(plain)
    return tokens


def _trim_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _find_split_end(text: str, hard_end: int, min_end: int) -> int:
    if hard_end >= len(text):
        return len(text)

    newline_cut = text.rfind("\n", min_end, hard_end + 1)
    if newline_cut != -1:
        return newline_cut + 1

    for marker in (" ", "\t"):
        cut = text.rfind(marker, min_end, hard_end + 1)
        if cut != -1:
            return cut + 1

    return hard_end


def iter_chunk_windows(
    text: str,
    max_chars: int,
    overlap: int,
    min_chars: int = 200,
) -> Iterator[tuple[int, int]]:
    raw_text = text or ""
    if not raw_text:
        return

    max_chars = max(1, int(max_chars))
    min_chars = max(1, min(int(min_chars), max_chars))
    overlap = max(0, min(int(overlap), max_chars - 1))

    n_chars = len(raw_text)
    start = 0
    while start < n_chars:
        hard_end = min(start + max_chars, n_chars)
        min_end = min(n_chars, start + min_chars)
        split_end = _find_split_end(raw_text, hard_end, min_end)
        if split_end <= start:
            split_end = hard_end

        if n_chars - split_end < min_chars and split_end < n_chars:
            split_end = n_chars

        chunk_start, chunk_end = _trim_bounds(raw_text, start, split_end)
        if chunk_start < chunk_end:
            yield chunk_start, chunk_end

        if split_end >= n_chars:
            break

        start = max(start + 1, split_end - overlap)

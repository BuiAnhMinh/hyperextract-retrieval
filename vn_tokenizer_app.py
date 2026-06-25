"""Minimal Vietnamese tokenizer service for exact lexical-retrieval parity.

This is the ONLY Python the retrieval pipeline needs, and it does ONE thing:
turn a query string into the same tokens the BM25 index was built with. It is a
faithful copy of the reference pipeline's `app/text.py::tokenize` (underthesea
word_tokenize, format="text"), including the casefold, the len>=2 filter, and the
appended unaccented variants. Index and query therefore tokenize identically, so
the BM25 scores match the reference exactly.

Run:
    uv run uvicorn app:app --host 0.0.0.0 --port 8100
    # or: pip install fastapi uvicorn underthesea && uvicorn app:app --port 8100

Then point the API at it:  UNDERTHESEA_TOKENIZER_URL=http://<host>:8100
"""

from __future__ import annotations

import unicodedata

from fastapi import FastAPI
from pydantic import BaseModel
from underthesea import word_tokenize

app = FastAPI(title="VN Tokenizer", version="1.0.0")

STOPWORDS = {
    "bị", "bởi", "các", "cái", "cần", "cho", "có", "của", "đã", "để", "đến",
    "được", "gì", "hay", "khi", "là", "làm", "mà", "một", "nào", "này", "như",
    "những", "ở", "phải", "qua", "ra", "sau", "sẽ", "thì", "theo", "trong",
    "từ", "và", "về", "việc", "với",
}


def strip_accents(value: str) -> str:
    value = value.replace("đ", "d").replace("Đ", "D")
    return "".join(
        ch for ch in unicodedata.normalize("NFD", value)
        if unicodedata.category(ch) != "Mn"
    )


class TokenizeRequest(BaseModel):
    text: str
    add_unaccented: bool = True
    remove_stopwords: bool = False


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/tokenize")
def tokenize(req: TokenizeRequest) -> dict:
    text = unicodedata.normalize("NFC", req.text or "")
    raw = str(word_tokenize(text, format="text")).split()
    tokens: list[str] = []
    for word in (w.casefold() for w in raw):
        if len(word) < 2:
            continue
        if req.remove_stopwords and word in STOPWORDS:
            continue
        tokens.append(word)
        plain = strip_accents(word)
        if req.add_unaccented and plain != word:
            tokens.append(plain)
    return {"tokens": tokens}

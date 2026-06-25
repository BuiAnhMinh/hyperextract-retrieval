from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
from pathlib import Path
from typing import Any

import asyncpg
import tantivy

from app.config import Settings, get_settings, require_database_url
from app.text import normalize_text, strip_accents, tokenize


SCHEMA_VERSION = 3
TOKEN_RE = re.compile(r"^[^\s:\"()]+$", re.UNICODE)
SEARCH_FIELDS = [
    "document_number_tokens",
    "document_title_tokens",
    "article_title_tokens",
    "part_title_tokens",
    "ancestor_tokens",
    "search_tokens",
]
FIELD_BOOSTS = {
    "document_number_tokens": 8.0,
    "document_title_tokens": 1.5,
    "article_title_tokens": 2.0,
    "part_title_tokens": 2.0,
    "ancestor_tokens": 1.25,
    "search_tokens": 1.0,
    "document_law_id": 10.0,
    "document_number_norm": 20.0,
    "part_level": 1.0,
}


BUILD_SQL = """
SELECT
    id, retrieval_key, document_law_id, document_number, document_title,
    part_level, part_title, article_title, ancestor_titles, search_text, token
FROM retrieval_chunks
ORDER BY id
"""


def _schema() -> tantivy.Schema:
    builder = tantivy.SchemaBuilder()
    builder.add_unsigned_field("chunk_id", stored=True, indexed=True, fast=True)
    builder.add_text_field("retrieval_key", stored=True, tokenizer_name="raw")
    builder.add_text_field("document_law_id", stored=True, tokenizer_name="raw")
    builder.add_text_field("document_number_norm", stored=True, tokenizer_name="raw")
    builder.add_text_field("part_level", stored=True, tokenizer_name="raw")
    for field in SEARCH_FIELDS:
        builder.add_text_field(field, stored=False, tokenizer_name="whitespace", index_option="freq")
    return builder.build()


def _first(value: Any, default: str = "") -> str:
    if isinstance(value, list):
        return str(value[0]) if value else default
    return str(value) if value is not None else default


def _quote_raw(value: str) -> str:
    escaped = (value or "").replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _safe_terms(tokens: list[str]) -> list[str]:
    return [token for token in tokens if TOKEN_RE.match(token)]


def _fast_tokens(value: Any) -> list[str]:
    tokens: list[str] = []
    for token in normalize_text(str(value or "")).split():
        if len(token) < 2:
            continue
        tokens.append(token)
        plain = strip_accents(token)
        if plain != token:
            tokens.append(plain)
    return tokens


def _token_text(value: Any) -> str:
    return " ".join(_safe_terms(_fast_tokens(value)))


def _stored_tokens(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return value.split()
    return [str(token) for token in value if token]


def _combined_token_text(stored_tokens: Any, source_text: Any) -> str:
    tokens = [*_safe_terms(_stored_tokens(stored_tokens)), *_fast_tokens(source_text)]
    return " ".join(dict.fromkeys(_safe_terms(tokens)))


def normalize_document_number(value: str) -> str:
    return re.sub(r"\s+", "", strip_accents(value or "").casefold())


def build_query_text(
    query_tokens: list[str],
    *,
    document_numbers: list[str],
    law_ids: list[str],
    levels: list[str],
) -> str:
    clauses: list[str] = []
    terms = " ".join(_safe_terms(query_tokens))
    if terms:
        clauses.append(f"({terms})")

    metadata_clauses: list[str] = []
    if document_numbers:
        metadata_clauses.append(
            "(" + " OR ".join(
                f"document_number_norm:{_quote_raw(normalize_document_number(number))}"
                for number in document_numbers
            ) + ")"
        )
    if law_ids:
        metadata_clauses.append(
            "(" + " OR ".join(f"document_law_id:{_quote_raw(law_id)}" for law_id in law_ids) + ")"
        )
    if levels:
        metadata_clauses.append(
            "(" + " OR ".join(f"part_level:{_quote_raw(level)}" for level in levels) + ")"
        )

    clauses.extend(metadata_clauses)
    return " AND ".join(clauses)


def row_to_document(row: dict[str, Any]) -> tantivy.Document:
    document = tantivy.Document()
    document.add_unsigned("chunk_id", int(row["id"]))
    document.add_text("retrieval_key", str(row["retrieval_key"]))
    document.add_text("document_law_id", str(row["document_law_id"]))
    document.add_text("document_number_norm", normalize_document_number(str(row.get("document_number") or "")))
    document.add_text("part_level", str(row.get("part_level") or ""))
    document.add_text("document_number_tokens", _token_text(row.get("document_number")))
    document.add_text("document_title_tokens", _token_text(row.get("document_title")))
    document.add_text("article_title_tokens", _token_text(row.get("article_title")))
    document.add_text("part_title_tokens", _token_text(row.get("part_title")))
    document.add_text("ancestor_tokens", _token_text(" ".join(row.get("ancestor_titles") or [])))
    document.add_text("search_tokens", _combined_token_text(row.get("token"), row.get("search_text")))
    return document


def build_tantivy_index_from_rows(
    rows: list[dict[str, Any]],
    index_path: Path,
    *,
    heap_size: int,
    replace: bool,
) -> dict[str, Any]:
    if replace and index_path.exists():
        shutil.rmtree(index_path)
    index_path.mkdir(parents=True, exist_ok=True)
    index = tantivy.Index(_schema(), path=str(index_path), reuse=not replace)
    writer = index.writer(heap_size=heap_size)
    writer.delete_all_documents()
    for row in rows:
        writer.add_document(row_to_document(row))
    writer.commit()
    writer.wait_merging_threads()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "chunk_count": len(rows),
        "fields": SEARCH_FIELDS,
    }
    (index_path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


async def fetch_rows(settings: Settings) -> list[dict[str, Any]]:
    connection = await asyncpg.connect(
        require_database_url(settings.database_url),
        timeout=30,
        command_timeout=180,
    )
    try:
        return [dict(row) for row in await connection.fetch(BUILD_SQL)]
    finally:
        await connection.close()


async def build_tantivy_index(settings: Settings, *, replace: bool = True) -> dict[str, Any]:
    rows = await fetch_rows(settings)
    return await asyncio.to_thread(
        build_tantivy_index_from_rows,
        rows,
        Path(settings.tantivy_index_path),
        heap_size=settings.tantivy_heap_size,
        replace=replace,
    )


class TantivyLexicalIndex:
    def __init__(self, index: tantivy.Index, search_limit: int, path: Path) -> None:
        self.index = index
        self.search_limit = search_limit
        self.path = path
        self.index.reload()

    @classmethod
    def open(cls, settings: Settings) -> "TantivyLexicalIndex | None":
        path = Path(settings.tantivy_index_path)
        if not tantivy.Index.exists(str(path)):
            return None
        manifest_path = path / "manifest.json"
        if not manifest_path.exists():
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        if manifest.get("schema_version") != SCHEMA_VERSION:
            return None
        return cls(tantivy.Index.open(str(path)), settings.tantivy_search_limit, path)

    def search(
        self,
        *,
        query_tokens: list[str],
        document_numbers: list[str],
        law_ids: list[str],
        levels: list[str],
        top_k: int,
    ) -> list[tuple[str, float, int]]:
        query_text = build_query_text(
            query_tokens,
            document_numbers=document_numbers,
            law_ids=law_ids,
            levels=levels,
        )
        if not query_text:
            return []
        query = self.index.parse_query_lenient(
            query_text,
            SEARCH_FIELDS + ["document_number_norm", "document_law_id", "part_level"],
            field_boosts=FIELD_BOOSTS,
        )[0]
        searcher = self.index.searcher()
        result = searcher.search(query, limit=max(top_k * 4, self.search_limit), count=False)
        grouped: dict[str, tuple[float, int]] = {}
        for score, address in result.hits:
            doc = searcher.doc(address).to_dict()
            retrieval_key = _first(doc.get("retrieval_key"))
            chunk_id = int(_first(doc.get("chunk_id"), "0"))
            if not retrieval_key or not chunk_id:
                continue
            previous = grouped.get(retrieval_key)
            if previous is None or float(score) > previous[0]:
                grouped[retrieval_key] = (float(score), chunk_id)
        rows = [
            (retrieval_key, score, chunk_id)
            for retrieval_key, (score, chunk_id) in grouped.items()
        ]
        rows.sort(key=lambda item: item[1], reverse=True)
        return rows[:top_k]

    def law_ids_for_document_numbers(self, document_numbers: list[str]) -> list[str]:
        if not document_numbers:
            return []
        query_text = " OR ".join(
            f"document_number_norm:{_quote_raw(normalize_document_number(number))}"
            for number in document_numbers
        )
        query = self.index.parse_query(query_text, ["document_number_norm"])
        searcher = self.index.searcher()
        result = searcher.search(query, limit=max(100, len(document_numbers) * 20), count=False)
        values: set[str] = set()
        for _, address in result.hits:
            law_id = _first(searcher.doc(address).to_dict().get("document_law_id"))
            if law_id:
                values.add(law_id)
        return sorted(values)

    def health(self) -> dict[str, Any]:
        searcher = self.index.searcher()
        return {
            "path": str(self.path),
            "num_docs": int(searcher.num_docs),
            "num_segments": int(searcher.num_segments),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or query the Tantivy lexical BM25 index.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build", help="Build the Tantivy index from retrieval_chunks.")
    build_parser.add_argument("--no-replace", action="store_true", help="Reuse the index directory instead of replacing it.")
    search_parser = subparsers.add_parser("search", help="Search the Tantivy index.")
    search_parser.add_argument("--query", "-q", required=True)
    search_parser.add_argument("--top-k", type=int, default=10)
    search_parser.add_argument("--law-id", action="append", default=[])
    search_parser.add_argument("--level", action="append", default=[])
    args = parser.parse_args()
    settings = get_settings()

    if args.command == "build":
        manifest = asyncio.run(build_tantivy_index(settings, replace=not args.no_replace))
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    index = TantivyLexicalIndex.open(settings)
    if index is None:
        raise RuntimeError(f"Tantivy index not found at {settings.tantivy_index_path}. Run `python -m app.tantivy_index build`.")
    rows = index.search(
        query_tokens=tokenize(args.query),
        document_numbers=[],
        law_ids=args.law_id,
        levels=args.level,
        top_k=args.top_k,
    )
    print(json.dumps([
        {"retrieval_key": key, "score": score, "chunk_id": chunk_id}
        for key, score, chunk_id in rows
    ], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections import defaultdict
from datetime import date, datetime
from typing import Any

from app.config import Settings, get_settings
from app.database import create_pool
from app.schema import ensure_schema
from app.text import iter_chunk_windows, tokenize


SOURCE_SQL = """
SELECT
    d.id AS legal_document_fk,
    d."mongoId" AS mongo_id,
    d."lawId" AS document_law_id,
    d."documentId" AS document_id,
    d.ten AS document_title,
    d."soHieu" AS document_number,
    d."loaiVanBan" AS document_type,
    d."linhVuc" AS document_field,
    d."noiBanHanh" AS issuer,
    d."nguoiKy" AS signer,
    d."ngayBanHanh" AS issued_at,
    d."ngayHieuLuc" AS effective_at,
    d."ngayDang" AS published_at,
    d."soCongBao" AS gazette_number,
    d."tinhTrang" AS document_status,
    d."renderHtmlPath" AS render_html_path,
    d."extractorVersion" AS extractor_version,
    d."updatedAt" AS document_updated_at,
    p.id AS legal_document_part_fk,
    p."partId" AS part_id,
    p."parentId" AS parent_part_id,
    p.level AS part_level,
    p.title AS part_title,
    p.content,
    p.ordinal AS part_ordinal,
    p.citations AS source_citations,
    p."table" AS source_table,
    p."updatedAt" AS source_part_updated_at
FROM "LegalDocument" d
JOIN "LegalDocumentPart" p ON p."documentLawId" = d."lawId"
ORDER BY d.id, p.ordinal, p.id
"""

RELATIONSHIP_SQL = """
SELECT "lawIdFrom" AS law_id_from, "lawIdTo" AS law_id_to, type
FROM "LegalDocumentRelationship"
ORDER BY id
"""

EXCLUDED_LEVELS = {"type", "name", "recipient", "signatureBlock", "chapter", "section"}


def _json(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _iso(value: Any) -> Any:
    return value.isoformat() if isinstance(value, (datetime, date)) else value


def _ancestors(part: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    parent_id = str(part.get("parent_part_id") or "")
    while parent_id and parent_id not in seen:
        seen.add(parent_id)
        parent = by_id.get(parent_id)
        if not parent:
            break
        result.append(parent)
        parent_id = str(parent.get("parent_part_id") or "")
    result.reverse()
    return result


def _search_text(row: dict[str, Any], headings: list[str], content: str) -> str:
    fields = [
        f"Văn bản: {row.get('document_title') or ''}",
        f"Số hiệu: {row.get('document_number') or ''}",
        f"Loại văn bản: {row.get('document_type') or ''}",
        f"Lĩnh vực: {row.get('document_field') or ''}",
        f"Cơ quan ban hành: {row.get('issuer') or ''}",
    ]
    if headings:
        fields.append("Cấu trúc: " + " > ".join(dict.fromkeys(headings)))
    fields.append("Nội dung: " + content)
    return "\n".join(fields)


def build_chunks(
    rows: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    settings: Settings,
) -> list[dict[str, Any]]:
    parts_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    relation_map: dict[str, list[dict[str, str]]] = defaultdict(list)
    for relationship in relationships:
        source = str(relationship["law_id_from"])
        target = str(relationship["law_id_to"])
        relation_type = str(relationship["type"])
        relation_map[source].append({"direction": "outgoing", "law_id": target, "type": relation_type})
        relation_map[target].append({"direction": "incoming", "law_id": source, "type": relation_type})
    for row in rows:
        parts_by_document[str(row["document_law_id"])].append(row)

    chunks: list[dict[str, Any]] = []
    for law_id, parts in parts_by_document.items():
        by_id = {str(part["part_id"]): part for part in parts}
        document_relationships = relation_map.get(law_id, [])
        for part in parts:
            content = str(part.get("content") or "").strip()
            level = str(part.get("part_level") or "")
            if len(content) < 12 or level in EXCLUDED_LEVELS:
                continue
            ancestors = _ancestors(part, by_id)
            structural_ancestors = [
                ancestor for ancestor in ancestors
                if ancestor.get("part_level") in {"chapter", "section", "article", "appendix"}
            ]
            ancestor_part_ids = [str(item["part_id"]) for item in structural_ancestors]
            ancestor_titles = [str(item.get("part_title") or "").strip()[:300] for item in structural_ancestors]
            part_title = str(part.get("part_title") or "").strip()
            headings = list(ancestor_titles)
            if part_title and part_title != content:
                headings.append(part_title[:300])
            article = next(
                (ancestor for ancestor in reversed(ancestors) if ancestor.get("part_level") == "article"),
                None,
            )
            if level == "article":
                article = part
            article_part_id = str(article.get("part_id") or "") if article else ""
            article_title = str(article.get("part_title") or "") if article else ""
            retrieval_key = f"{law_id}:{article_part_id or part['part_id']}"

            metadata = {
                "mongo_id": str(part.get("mongo_id") or ""),
                "published_at": _iso(part.get("published_at")),
                "gazette_number": str(part.get("gazette_number") or ""),
                "render_html_path": str(part.get("render_html_path") or ""),
                "extractor_version": str(part.get("extractor_version") or ""),
                "document_updated_at": _iso(part.get("document_updated_at")),
            }
            for chunk_index, (start, end) in enumerate(iter_chunk_windows(
                content,
                settings.chunk_max_chars,
                settings.chunk_overlap_chars,
                settings.chunk_min_chars,
            )):
                chunk_content = content[start:end]
                search_text = _search_text(part, headings, chunk_content)
                chunk_uid = f"{law_id}:{part['part_id']}:{chunk_index}"
                chunks.append({
                    **part,
                    "chunk_uid": chunk_uid,
                    "document_relationships": document_relationships,
                    "article_part_id": article_part_id,
                    "article_title": article_title,
                    "retrieval_key": retrieval_key,
                    "ancestor_part_ids": ancestor_part_ids,
                    "ancestor_titles": ancestor_titles,
                    "chunk_index": chunk_index,
                    "char_start": start,
                    "char_end": end,
                    "chunk_content": chunk_content,
                    "search_text": search_text,
                    "tokens": tokenize(search_text),
                    "metadata": metadata,
                    "content_hash": hashlib.sha256(search_text.encode("utf-8")).hexdigest(),
                })
    return chunks


UPSERT_SQL = """
INSERT INTO retrieval_chunks (
    chunk_uid, legal_document_fk, legal_document_part_fk,
    document_law_id, document_id, document_title, document_number,
    document_type, document_field, issuer, signer, issued_at, effective_at,
    document_status, part_id, parent_part_id, part_level, part_title,
    part_ordinal, article_part_id, article_title, retrieval_key,
    ancestor_part_ids, ancestor_titles, chunk_index, char_start, char_end,
    content, search_text, token, source_citations, source_table,
    document_relationships, metadata, content_hash, source_part_updated_at
) VALUES (
    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14,
    $15, $16, $17, $18, $19, $20, $21, $22, $23, $24, $25, $26, $27,
    $28, $29, $30, $31::jsonb, $32::jsonb, $33::jsonb, $34::jsonb, $35, $36
)
ON CONFLICT (chunk_uid) DO UPDATE SET
    legal_document_fk = EXCLUDED.legal_document_fk,
    legal_document_part_fk = EXCLUDED.legal_document_part_fk,
    document_law_id = EXCLUDED.document_law_id,
    document_id = EXCLUDED.document_id,
    document_title = EXCLUDED.document_title,
    document_number = EXCLUDED.document_number,
    document_type = EXCLUDED.document_type,
    document_field = EXCLUDED.document_field,
    issuer = EXCLUDED.issuer,
    signer = EXCLUDED.signer,
    issued_at = EXCLUDED.issued_at,
    effective_at = EXCLUDED.effective_at,
    document_status = EXCLUDED.document_status,
    part_id = EXCLUDED.part_id,
    parent_part_id = EXCLUDED.parent_part_id,
    part_level = EXCLUDED.part_level,
    part_title = EXCLUDED.part_title,
    part_ordinal = EXCLUDED.part_ordinal,
    article_part_id = EXCLUDED.article_part_id,
    article_title = EXCLUDED.article_title,
    retrieval_key = EXCLUDED.retrieval_key,
    ancestor_part_ids = EXCLUDED.ancestor_part_ids,
    ancestor_titles = EXCLUDED.ancestor_titles,
    chunk_index = EXCLUDED.chunk_index,
    char_start = EXCLUDED.char_start,
    char_end = EXCLUDED.char_end,
    content = EXCLUDED.content,
    search_text = EXCLUDED.search_text,
    token = EXCLUDED.token,
    source_citations = EXCLUDED.source_citations,
    source_table = EXCLUDED.source_table,
    document_relationships = EXCLUDED.document_relationships,
    metadata = EXCLUDED.metadata,
    embedding_bge_m3 = CASE
        WHEN retrieval_chunks.content_hash = EXCLUDED.content_hash
        THEN retrieval_chunks.embedding_bge_m3 ELSE NULL END,
    embedding_model = CASE
        WHEN retrieval_chunks.content_hash = EXCLUDED.content_hash
        THEN retrieval_chunks.embedding_model ELSE NULL END,
    content_hash = EXCLUDED.content_hash,
    source_part_updated_at = EXCLUDED.source_part_updated_at,
    indexed_at = NOW()
"""

BM25_REBUILD_SQL = """
TRUNCATE TABLE
    retrieval_chunk_stats,
    retrieval_chunk_term_freq,
    retrieval_chunk_term_stats,
    retrieval_chunk_collection_stats;

INSERT INTO retrieval_chunk_stats (chunk_id, retrieval_key, doc_len)
SELECT id, retrieval_key, cardinality(token)
FROM retrieval_chunks;

INSERT INTO retrieval_chunk_collection_stats (id, n_docs, avg_doc_len)
SELECT 1, count(*), COALESCE(avg(doc_len)::float, 0)
FROM retrieval_chunk_stats;

INSERT INTO retrieval_chunk_term_freq (chunk_id, token, tf)
SELECT c.id, term, count(*)
FROM retrieval_chunks c
CROSS JOIN LATERAL unnest(c.token) AS term
GROUP BY c.id, term;

INSERT INTO retrieval_chunk_term_stats (token, df, idf)
SELECT frequencies.token,
       frequencies.df,
       ln((collection.n_docs - frequencies.df + 0.5) /
          (frequencies.df + 0.5) + 1)
FROM (
    SELECT token, count(*) AS df
    FROM retrieval_chunk_term_freq
    GROUP BY token
) frequencies
CROSS JOIN retrieval_chunk_collection_stats collection
WHERE collection.id = 1;
"""


def _record(chunk: dict[str, Any]) -> tuple[Any, ...]:
    return (
        chunk["chunk_uid"], int(chunk["legal_document_fk"]), int(chunk["legal_document_part_fk"]),
        str(chunk["document_law_id"]), str(chunk["document_id"]), str(chunk.get("document_title") or ""),
        str(chunk.get("document_number") or ""), str(chunk.get("document_type") or ""),
        str(chunk.get("document_field") or ""), str(chunk.get("issuer") or ""),
        str(chunk.get("signer") or ""), chunk.get("issued_at"), chunk.get("effective_at"),
        str(chunk.get("document_status") or ""), str(chunk["part_id"]),
        str(chunk.get("parent_part_id") or ""), str(chunk["part_level"]),
        str(chunk.get("part_title") or ""), int(chunk["part_ordinal"]),
        chunk["article_part_id"], chunk["article_title"], chunk["retrieval_key"],
        chunk["ancestor_part_ids"], chunk["ancestor_titles"], int(chunk["chunk_index"]),
        int(chunk["char_start"]), int(chunk["char_end"]), chunk["chunk_content"],
        chunk["search_text"], chunk["tokens"],
        json.dumps(_json(chunk.get("source_citations"), []), ensure_ascii=False),
        json.dumps(_json(chunk.get("source_table"), None), ensure_ascii=False),
        json.dumps(chunk["document_relationships"], ensure_ascii=False),
        json.dumps(chunk["metadata"], ensure_ascii=False), chunk["content_hash"],
        chunk.get("source_part_updated_at"),
    )


async def rebuild_database_index(settings: Settings) -> dict[str, int]:
    await ensure_schema(settings)
    pool = await create_pool(settings)
    try:
        async with pool.acquire() as connection:
            source_rows = [dict(row) for row in await connection.fetch(SOURCE_SQL)]
            relationships = [dict(row) for row in await connection.fetch(RELATIONSHIP_SQL)]
            chunks = build_chunks(source_rows, relationships, settings)
            async with connection.transaction():
                await connection.executemany(UPSERT_SQL, [_record(chunk) for chunk in chunks])
                await connection.execute(
                    "DELETE FROM retrieval_chunks WHERE NOT (chunk_uid = ANY($1::text[]))",
                    [chunk["chunk_uid"] for chunk in chunks],
                )
                await connection.execute(BM25_REBUILD_SQL)
            counts = await connection.fetchrow("""
                SELECT
                    (SELECT count(*) FROM retrieval_chunks) AS chunks,
                    (SELECT count(*) FROM retrieval_chunk_term_freq) AS term_frequencies,
                    (SELECT count(*) FROM retrieval_chunk_term_stats) AS vocabulary
            """)
        result = {key: int(value) for key, value in dict(counts).items()}
        print(f"[index] Database index ready: {result}")
        return result
    finally:
        await pool.close()


def main() -> None:
    argparse.ArgumentParser(description="Build database-backed chunks and BM25 statistics.").parse_args()
    asyncio.run(rebuild_database_index(get_settings()))


if __name__ == "__main__":
    main()

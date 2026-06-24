from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from app.config import get_settings
from app.database import create_pool


AUDIT_SQL = """
SELECT
    (SELECT count(*) FROM retrieval_chunks) AS chunks,
    (SELECT count(*) FROM retrieval_chunks WHERE legal_document_part_fk IS NULL) AS chunks_missing_part_fk,
    (
        SELECT count(*)
        FROM retrieval_chunks rc
        LEFT JOIN "LegalDocumentPart" p ON p.id = rc.legal_document_part_fk
        WHERE p.id IS NULL
    ) AS chunks_with_broken_part_fk,
    (
        SELECT count(*)
        FROM retrieval_chunks rc
        LEFT JOIN "LegalDocument" d ON d.id = rc.legal_document_fk
        WHERE d.id IS NULL
    ) AS chunks_with_broken_document_fk,
    (SELECT count(*) FROM retrieval_chunk_stats) AS bm25_stats_chunks,
    (SELECT count(*) FROM retrieval_chunk_term_freq) AS bm25_tf_rows,
    (SELECT count(*) FROM retrieval_chunk_term_stats) AS bm25_vocab,
    (SELECT count(*) FROM retrieval_chunk_collection_stats WHERE id = 1) AS bm25_collection_rows,
    (SELECT count(*) FROM retrieval_chunks WHERE embedding_bge_m3 IS NOT NULL) AS embedded_chunks,
    (SELECT count(*) FROM retrieval_chunks WHERE source_citations IS NOT NULL) AS chunks_with_source_citation_json,
    (SELECT max(indexed_at) FROM retrieval_chunks) AS latest_indexed_at
"""


SAMPLE_SQL = """
SELECT
    rc.id AS retrieval_chunk_id,
    rc.chunk_uid,
    rc.legal_document_fk,
    rc.legal_document_part_fk,
    rc.document_law_id,
    rc.document_title,
    rc.part_id,
    rc.article_part_id,
    rc.part_level,
    rc.part_title,
    left(rc.content, 260) AS snippet
FROM retrieval_chunks rc
ORDER BY rc.id
LIMIT $1
"""


async def run(sample: int) -> dict[str, Any]:
    pool = await create_pool(get_settings())
    try:
        async with pool.acquire() as connection:
            audit = dict(await connection.fetchrow(AUDIT_SQL))
            samples = [dict(row) for row in await connection.fetch(SAMPLE_SQL, sample)]
    finally:
        await pool.close()

    chunks = int(audit["chunks"])
    bm25_stats_chunks = int(audit["bm25_stats_chunks"])
    ok = (
        chunks > 0
        and int(audit["chunks_missing_part_fk"]) == 0
        and int(audit["chunks_with_broken_part_fk"]) == 0
        and int(audit["chunks_with_broken_document_fk"]) == 0
        and bm25_stats_chunks == chunks
        and int(audit["bm25_collection_rows"]) == 1
    )
    audit["latest_indexed_at"] = (
        audit["latest_indexed_at"].isoformat() if audit["latest_indexed_at"] else None
    )
    return {"ok": ok, "audit": audit, "samples": samples}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit retrieval chunk/BM25 tables and LegalDocumentPart citations."
    )
    parser.add_argument("--sample", type=int, default=3)
    args = parser.parse_args()
    payload = asyncio.run(run(args.sample))
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    if not payload["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


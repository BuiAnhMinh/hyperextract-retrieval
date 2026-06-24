from __future__ import annotations

import argparse
import asyncio
import asyncpg

from app.config import Settings, get_settings, require_database_url
from app.database import create_pool


SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS retrieval_chunks (
    id                          BIGSERIAL PRIMARY KEY,
    chunk_uid                   TEXT NOT NULL UNIQUE,
    legal_document_fk           INTEGER NOT NULL
                                REFERENCES "LegalDocument"(id) ON DELETE CASCADE,
    legal_document_part_fk      INTEGER NOT NULL
                                REFERENCES "LegalDocumentPart"(id) ON DELETE CASCADE,
    document_law_id             TEXT NOT NULL,
    document_id                 TEXT NOT NULL,
    document_title              TEXT NOT NULL DEFAULT '',
    document_number             TEXT NOT NULL DEFAULT '',
    document_type               TEXT NOT NULL DEFAULT '',
    document_field              TEXT NOT NULL DEFAULT '',
    issuer                      TEXT NOT NULL DEFAULT '',
    signer                      TEXT NOT NULL DEFAULT '',
    issued_at                   TIMESTAMP,
    effective_at                TIMESTAMP,
    document_status             TEXT NOT NULL DEFAULT '',
    part_id                     TEXT NOT NULL,
    parent_part_id              TEXT NOT NULL DEFAULT '',
    part_level                  TEXT NOT NULL,
    part_title                  TEXT NOT NULL DEFAULT '',
    part_ordinal                INTEGER NOT NULL,
    article_part_id             TEXT NOT NULL DEFAULT '',
    article_title               TEXT NOT NULL DEFAULT '',
    retrieval_key               TEXT NOT NULL,
    ancestor_part_ids           TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    ancestor_titles             TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    chunk_index                 INTEGER NOT NULL,
    char_start                  INTEGER NOT NULL,
    char_end                    INTEGER NOT NULL,
    content                     TEXT NOT NULL,
    search_text                 TEXT NOT NULL,
    token                       TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    source_citations            JSONB NOT NULL DEFAULT '[]'::JSONB,
    source_table                JSONB,
    document_relationships      JSONB NOT NULL DEFAULT '[]'::JSONB,
    metadata                    JSONB NOT NULL DEFAULT '{}'::JSONB,
    content_hash                TEXT NOT NULL,
    embedding_bge_m3            vector(1024),
    embedding_model             TEXT,
    source_part_updated_at      TIMESTAMP,
    indexed_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT retrieval_chunks_source_chunk_key
        UNIQUE (legal_document_part_fk, chunk_index),
    CONSTRAINT retrieval_chunks_char_bounds_check
        CHECK (char_start >= 0 AND char_end > char_start)
);

CREATE INDEX IF NOT EXISTS retrieval_chunks_document_law_id_idx
    ON retrieval_chunks(document_law_id);
CREATE INDEX IF NOT EXISTS retrieval_chunks_document_number_idx
    ON retrieval_chunks(document_number);
CREATE INDEX IF NOT EXISTS retrieval_chunks_part_fk_idx
    ON retrieval_chunks(legal_document_part_fk);
CREATE INDEX IF NOT EXISTS retrieval_chunks_retrieval_key_idx
    ON retrieval_chunks(retrieval_key);
CREATE INDEX IF NOT EXISTS retrieval_chunks_level_idx
    ON retrieval_chunks(part_level);
CREATE INDEX IF NOT EXISTS retrieval_chunks_missing_embedding_idx
    ON retrieval_chunks(id) WHERE embedding_bge_m3 IS NULL;
CREATE INDEX IF NOT EXISTS retrieval_chunks_embedding_bge_m3_hnsw_idx
    ON retrieval_chunks
    USING hnsw (embedding_bge_m3 vector_cosine_ops)
    WHERE embedding_bge_m3 IS NOT NULL;

CREATE TABLE IF NOT EXISTS retrieval_chunk_stats (
    chunk_id       BIGINT PRIMARY KEY
                   REFERENCES retrieval_chunks(id) ON DELETE CASCADE,
    retrieval_key TEXT NOT NULL,
    doc_len        INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS retrieval_chunk_term_freq (
    chunk_id BIGINT NOT NULL
             REFERENCES retrieval_chunks(id) ON DELETE CASCADE,
    token    TEXT NOT NULL,
    tf       INTEGER NOT NULL,
    PRIMARY KEY (chunk_id, token)
);

CREATE TABLE IF NOT EXISTS retrieval_chunk_term_stats (
    token TEXT PRIMARY KEY,
    df    INTEGER NOT NULL,
    idf   DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS retrieval_chunk_collection_stats (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    n_docs      INTEGER NOT NULL,
    avg_doc_len DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS retrieval_chunk_term_token_idx
    ON retrieval_chunk_term_freq(token, chunk_id);
CREATE INDEX IF NOT EXISTS retrieval_chunk_stats_retrieval_key_idx
    ON retrieval_chunk_stats(retrieval_key);
"""


async def ensure_schema(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    database_url = require_database_url(settings.database_url)
    connection = await asyncpg.connect(database_url, timeout=30, command_timeout=180)
    try:
        try:
            await connection.execute(SCHEMA_SQL)
        except asyncpg.exceptions.FeatureNotSupportedError as exc:
            if 'extension "vector" is not available' in str(exc):
                raise RuntimeError(
                    "Postgres server-side pgvector is not installed on this database host. "
                    "Installing the Python pgvector package is not enough; the database server "
                    "must have the pgvector extension files available, then this command can run "
                    "`CREATE EXTENSION vector`."
                ) from exc
            raise
        print("[schema] Database retrieval schema is ready.")
    finally:
        await connection.close()


def main() -> None:
    argparse.ArgumentParser(description="Create database-backed retrieval tables.").parse_args()
    asyncio.run(ensure_schema())


if __name__ == "__main__":
    main()

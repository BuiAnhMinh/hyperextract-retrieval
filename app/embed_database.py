from __future__ import annotations

import argparse
import asyncio

import numpy as np

from app.config import Settings, get_settings, require_database_url
from app.database import create_pool
from app.embeddings import create_embedder


async def embed_missing(settings: Settings) -> int:
    require_database_url(settings.database_url)
    pool = await create_pool(settings)
    embedder = create_embedder(settings)
    if embedder is None:
        raise RuntimeError("EMBEDDING_BACKEND cannot be 'none' when embedding database chunks.")
    updated = 0
    try:
        while True:
            async with pool.acquire() as connection:
                rows = await connection.fetch("""
                    SELECT id, search_text
                    FROM retrieval_chunks
                    WHERE embedding_bge_m3 IS NULL
                    ORDER BY id
                    LIMIT $1
                """, settings.embedding_batch_size)
            if not rows:
                break
            vectors = await asyncio.to_thread(
                embedder.encode,
                [row["search_text"] for row in rows],
                batch_size=settings.embedding_batch_size,
            )
            records = [
                (np.asarray(vector, dtype=np.float32), embedder.model_name, int(row["id"]))
                for row, vector in zip(rows, vectors, strict=True)
            ]
            async with pool.acquire() as connection:
                await connection.executemany("""
                    UPDATE retrieval_chunks
                    SET embedding_bge_m3 = $1, embedding_model = $2
                    WHERE id = $3
                """, records)
            updated += len(records)
            print(f"[embed] Embedded {updated} missing database chunks", flush=True)
        return updated
    finally:
        await pool.close()


async def run(settings: Settings) -> None:
    updated = await embed_missing(settings)
    print(f"[embed] Complete; newly embedded rows={updated}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Persist BGE-M3 embeddings in retrieval_chunks.")
    parser.parse_args()
    asyncio.run(run(get_settings()))


if __name__ == "__main__":
    main()

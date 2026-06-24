from __future__ import annotations

import asyncpg
from pgvector.asyncpg import register_vector

from app.config import Settings, require_database_url


async def _init_connection(connection: asyncpg.Connection) -> None:
    await register_vector(connection)


async def create_pool(settings: Settings) -> asyncpg.Pool:
    database_url = require_database_url(settings.database_url)
    return await asyncpg.create_pool(
        dsn=database_url,
        min_size=1,
        max_size=max(1, settings.pool_concurrency),
        timeout=30,
        command_timeout=180,
        init=_init_connection,
    )

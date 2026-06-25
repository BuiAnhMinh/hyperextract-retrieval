from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from app.config import Settings, get_settings
from app.database import create_pool
from app.embeddings import Embedder, create_embedder
from app.expansion import expand_question
from app.tantivy_index import TantivyLexicalIndex
from app.text import normalize_text, strip_accents, tokenize


ARTICLE_RE = re.compile(r"\b(?:điều|dieu)\s+([0-9]+[a-z]?)\b", re.IGNORECASE)
PLURAL_ARTICLE_RE = re.compile(r"\b(?:các|những)\s+(?:điều|dieu)\b", re.IGNORECASE)
DOCUMENT_NUMBER_RE = re.compile(
    r"(?<!\w)\d{1,4}(?:/\d{4})?/[0-9A-ZĐ]{1,10}(?:-[0-9A-ZĐ]{1,20})*(?!\w)",
    re.IGNORECASE,
)


def normalize_document_number(value: str) -> str:
    return re.sub(r"\s+", "", strip_accents(value or "").casefold())


def extract_document_numbers(question: str) -> list[str]:
    numbers: list[str] = []
    seen: set[str] = set()
    for match in DOCUMENT_NUMBER_RE.finditer(question or ""):
        value = match.group(0).strip()
        key = normalize_document_number(value)
        if key and key not in seen:
            seen.add(key)
            numbers.append(value)
    return numbers


def specific_requested_articles(normalized_question: str) -> set[str]:
    values = set(ARTICLE_RE.findall(normalized_question))
    if not values:
        return set()
    if len(values) > 1 or PLURAL_ARTICLE_RE.search(normalized_question):
        return set()
    return values


def _fast_term_set(value: str) -> set[str]:
    terms: set[str] = set()
    for term in normalize_text(value).split():
        if len(term) < 2:
            continue
        terms.add(term)
        plain = strip_accents(term)
        if plain != term:
            terms.add(plain)
    return terms


def _min_max(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    if high == low:
        return {key: 1.0 for key in scores}
    return {key: (value - low) / (high - low) for key, value in scores.items()}


def fuse_scores(
    lexical: dict[str, float],
    dense: dict[str, float],
    *,
    alpha: float,
    both_seen_bonus: float,
) -> list[tuple[str, float, float, float]]:
    lexical_norm = _min_max(lexical)
    dense_norm = _min_max(dense)
    if not dense_norm:
        alpha = 1.0
    if not lexical_norm:
        alpha = 0.0
    rows: list[tuple[str, float, float, float]] = []
    for key in lexical_norm.keys() | dense_norm.keys():
        bm25 = lexical_norm.get(key, 0.0)
        dense_score = dense_norm.get(key, 0.0)
        score = alpha * bm25 + (1.0 - alpha) * dense_score
        if key in lexical_norm and key in dense_norm:
            score += both_seen_bonus
        rows.append((key, score, bm25, dense_score))
    rows.sort(key=lambda row: row[1], reverse=True)
    return rows


def _json_value(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


class RetrievalEngine:
    def __init__(
        self,
        settings: Settings,
        pool: Any,
        embedder: Embedder | None,
        lexical_index: TantivyLexicalIndex | None,
    ) -> None:
        self.settings = settings
        self.pool = pool
        self.embedder = embedder
        self.lexical_index = lexical_index

    @classmethod
    async def create(cls, settings: Settings | None = None) -> "RetrievalEngine":
        settings = settings or get_settings()
        pool = await create_pool(settings)
        embedder = None
        if settings.embedding_backend != "none":
            embedder = await asyncio.to_thread(create_embedder, settings)
        lexical_index = None
        if settings.lexical_backend in {"tantivy", "auto"}:
            lexical_index = await asyncio.to_thread(TantivyLexicalIndex.open, settings)
        return cls(settings, pool, embedder, lexical_index)

    async def close(self) -> None:
        await self.pool.close()

    async def health(self) -> dict[str, Any]:
        async with self.pool.acquire() as connection:
            row = await connection.fetchrow("""
                SELECT
                    (SELECT count(*) FROM retrieval_chunks) AS chunk_count,
                    (SELECT count(*) FROM retrieval_chunks WHERE embedding_bge_m3 IS NOT NULL) AS embedded_count,
                    (SELECT count(*) FROM retrieval_chunk_stats) AS bm25_chunk_count,
                    (SELECT count(*) FROM retrieval_chunk_term_stats) AS vocabulary_size,
                    (SELECT max(indexed_at) FROM retrieval_chunks) AS latest_indexed_at
            """)
        payload = dict(row)
        payload = {
            "status": "ok",
            "mode": "hybrid" if payload["embedded_count"] else "lexical",
            "chunk_count": int(payload["chunk_count"]),
            "embedded_count": int(payload["embedded_count"]),
            "bm25_chunk_count": int(payload["bm25_chunk_count"]),
            "vocabulary_size": int(payload["vocabulary_size"]),
            "latest_indexed_at": payload["latest_indexed_at"].isoformat() if payload["latest_indexed_at"] else None,
            "lexical_backend": self.settings.lexical_backend,
            "tantivy_enabled": self.lexical_index is not None,
        }
        if self.lexical_index is not None:
            payload["tantivy"] = self.lexical_index.health()
        return payload

    async def _bm25_query(
        self,
        query_tokens: Sequence[str],
        *,
        top_k: int,
        max_terms: int,
        law_ids: Sequence[str],
        levels: Sequence[str],
    ) -> list[tuple[str, float, int]]:
        tokens = [token for token in query_tokens if token]
        if not tokens:
            return []
        sql = """
        WITH query_tokens AS (
            SELECT DISTINCT unnest($1::text[]) AS token
        ),
        selected_terms AS (
            SELECT qt.token
            FROM query_tokens qt
            JOIN retrieval_chunk_term_stats rcts ON rcts.token = qt.token
            ORDER BY rcts.idf DESC
            LIMIT $3
        ),
        params AS (
            SELECT 1.2::float AS k1, 0.75::float AS b
        ),
        scored AS (
            SELECT
                rc.id AS chunk_id,
                rc.retrieval_key,
                SUM(
                    rcts.idf *
                    (rctf.tf * (p.k1 + 1)) /
                    (rctf.tf + p.k1 * (1 - p.b + p.b * rcs.doc_len / rccs.avg_doc_len))
                ) AS score
            FROM selected_terms st
            JOIN retrieval_chunk_term_freq rctf ON rctf.token = st.token
            JOIN retrieval_chunk_term_stats rcts ON rcts.token = rctf.token
            JOIN retrieval_chunk_stats rcs ON rcs.chunk_id = rctf.chunk_id
            JOIN retrieval_chunks rc ON rc.id = rctf.chunk_id
            JOIN retrieval_chunk_collection_stats rccs ON rccs.id = 1
            JOIN params p ON TRUE
            WHERE ($4::text[] IS NULL OR rc.document_law_id = ANY($4::text[]))
              AND ($5::text[] IS NULL OR rc.part_level = ANY($5::text[]))
            GROUP BY rc.id, rc.retrieval_key
        ),
        ranked AS (
            SELECT
                retrieval_key,
                chunk_id,
                score,
                row_number() OVER (PARTITION BY retrieval_key ORDER BY score DESC, chunk_id ASC) AS rn
            FROM scored
        )
        SELECT retrieval_key, score, chunk_id
        FROM ranked
        WHERE rn = 1
        ORDER BY score DESC
        LIMIT $2;
        """
        params = [
            list(dict.fromkeys(tokens)),
            top_k,
            max(1, max_terms),
            list(law_ids) or None,
            list(levels) or None,
        ]
        async with self.pool.acquire() as connection:
            rows = await connection.fetch(sql, *params)
        return [(row["retrieval_key"], float(row["score"]), int(row["chunk_id"])) for row in rows]

    async def _lexical_query(
        self,
        query_tokens: Sequence[str],
        *,
        query_fast_terms: Sequence[str],
        document_numbers: Sequence[str],
        top_k: int,
        max_terms: int,
        law_ids: Sequence[str],
        levels: Sequence[str],
    ) -> tuple[list[tuple[str, float, int]], str]:
        if self.lexical_index is not None:
            rows = await asyncio.to_thread(
                self.lexical_index.search,
                query_tokens=list(dict.fromkeys([*query_tokens, *query_fast_terms])),
                document_numbers=list(document_numbers),
                law_ids=list(law_ids),
                levels=list(levels),
                top_k=top_k,
            )
            return rows, "tantivy"
        rows = await self._bm25_query(
            query_tokens,
            top_k=top_k,
            max_terms=max_terms,
            law_ids=law_ids,
            levels=levels,
        )
        backend = "sql" if self.settings.lexical_backend == "sql" else "sql_fallback"
        return rows, backend

    async def _document_law_ids_for_numbers(self, document_numbers: Sequence[str]) -> list[str]:
        if not document_numbers:
            return []
        if self.lexical_index is not None:
            ids = await asyncio.to_thread(
                self.lexical_index.law_ids_for_document_numbers,
                list(document_numbers),
            )
            if ids:
                return ids
        exact_sql = """
        SELECT DISTINCT document_law_id, document_number
        FROM retrieval_chunks
        WHERE document_number = ANY($1::text[])
        ORDER BY document_law_id
        """
        normalized = [normalize_document_number(value) for value in document_numbers]
        normalized_sql = """
        SELECT DISTINCT document_law_id
        FROM retrieval_chunks
        WHERE regexp_replace(translate(lower(document_number), 'đ', 'd'), '\\s+', '', 'g') = ANY($1::text[])
        ORDER BY document_law_id
        """
        async with self.pool.acquire() as connection:
            rows = await connection.fetch(exact_sql, list(document_numbers))
            ids = [str(row["document_law_id"]) for row in rows]
            matched_numbers = {normalize_document_number(str(row["document_number"])) for row in rows}
            if set(normalized) - matched_numbers:
                ids.extend(
                    str(row["document_law_id"])
                    for row in await connection.fetch(normalized_sql, normalized)
                )
        return sorted(set(ids))

    async def _dense_query(
        self,
        question: str,
        *,
        top_k: int,
        chunk_limit: int,
        law_ids: Sequence[str],
        levels: Sequence[str],
    ) -> tuple[list[tuple[str, float, int]], dict[str, float]]:
        timings = {"dense_embed": 0.0, "dense_sql": 0.0, "dense": 0.0}
        started = time.perf_counter()
        if self.embedder is None:
            return [], timings
        embed_started = time.perf_counter()
        vector = await asyncio.to_thread(self.embedder.encode, [question], batch_size=1)
        timings["dense_embed"] = (time.perf_counter() - embed_started) * 1000
        query_vector = np.asarray(vector[0], dtype=np.float32)
        query_vector = query_vector / max(float(np.linalg.norm(query_vector)), 1e-12)
        sql = """
        WITH top_chunks AS (
            SELECT
                id AS chunk_id,
                retrieval_key,
                embedding_bge_m3 <=> $1 AS distance
            FROM retrieval_chunks
            WHERE embedding_bge_m3 IS NOT NULL
              AND ($4::text[] IS NULL OR document_law_id = ANY($4::text[]))
              AND ($5::text[] IS NULL OR part_level = ANY($5::text[]))
            ORDER BY embedding_bge_m3 <=> $1
            LIMIT $2
        ),
        ranked AS (
            SELECT
                retrieval_key,
                chunk_id,
                1.0 - distance AS score,
                row_number() OVER (PARTITION BY retrieval_key ORDER BY distance ASC, chunk_id ASC) AS rn
            FROM top_chunks
        )
        SELECT retrieval_key, score, chunk_id
        FROM ranked
        WHERE rn = 1
        ORDER BY score DESC
        LIMIT $3;
        """
        mode = self.settings.dense_search_mode
        if mode not in {"ann", "hnsw", "exact"}:
            mode = "ann"
        sql_started = time.perf_counter()
        async with self.pool.acquire() as connection:
            async with connection.transaction():
                if mode == "exact":
                    await connection.execute("SET LOCAL enable_indexscan = off")
                    await connection.execute("SET LOCAL enable_bitmapscan = off")
                else:
                    ef_search = max(1, int(self.settings.hnsw_ef_search))
                    await connection.execute(f"SET LOCAL hnsw.ef_search = {ef_search}")
                rows = await connection.fetch(
                    sql,
                    query_vector,
                    chunk_limit,
                    top_k,
                    list(law_ids) or None,
                    list(levels) or None,
                )
        timings["dense_sql"] = (time.perf_counter() - sql_started) * 1000
        timings["dense"] = (time.perf_counter() - started) * 1000
        return [(row["retrieval_key"], float(row["score"]), int(row["chunk_id"])) for row in rows], timings

    async def _fetch_chunks(self, chunk_ids: Sequence[int]) -> dict[int, dict[str, Any]]:
        if not chunk_ids:
            return {}
        sql = """
        SELECT
            id, chunk_uid, legal_document_fk, legal_document_part_fk,
            document_law_id, document_id, document_title, document_number,
            document_type, document_field, issuer, signer, issued_at, effective_at,
            document_status, part_id, parent_part_id, part_level, part_title,
            part_ordinal, article_part_id, article_title, retrieval_key,
            ancestor_part_ids, ancestor_titles, chunk_index, char_start, char_end,
            content, search_text, token, source_citations, source_table,
            document_relationships, metadata, source_part_updated_at, indexed_at
        FROM retrieval_chunks
        WHERE id = ANY($1::bigint[])
        """
        async with self.pool.acquire() as connection:
            rows = await connection.fetch(sql, list(chunk_ids))
        return {int(row["id"]): dict(row) for row in rows}

    async def _fetch_rerank_chunks(self, chunk_ids: Sequence[int]) -> dict[int, dict[str, Any]]:
        if not chunk_ids:
            return {}
        sql = """
        SELECT
            id, document_law_id, document_number, part_id, article_part_id,
            part_title, article_title
        FROM retrieval_chunks
        WHERE id = ANY($1::bigint[])
        """
        async with self.pool.acquire() as connection:
            rows = await connection.fetch(sql, list(chunk_ids))
        return {int(row["id"]): dict(row) for row in rows}

    async def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        law_ids: Sequence[str] = (),
        levels: Sequence[str] = (),
    ) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")
        started = time.perf_counter()
        top_k = min(50, max(1, int(top_k or self.settings.top_k)))
        law_ids = [value for value in law_ids if value]
        levels = [value for value in levels if value]
        stage_latency: dict[str, float] = {}

        document_lookup_started = time.perf_counter()
        detected_document_numbers = extract_document_numbers(question)
        detected_document_law_ids: list[str] = []
        if detected_document_numbers and self.settings.document_number_filter_enabled:
            detected_document_law_ids = await self._document_law_ids_for_numbers(detected_document_numbers)
        effective_law_ids = law_ids or detected_document_law_ids
        document_law_id_targets = set(detected_document_law_ids)
        detected_document_number_keys = {
            normalize_document_number(value) for value in detected_document_numbers
        }
        stage_latency["document_lookup"] = (time.perf_counter() - document_lookup_started) * 1000

        expansion_started = time.perf_counter()
        expansion_terms: list[str] = []
        if self.settings.query_expansion_enabled:
            expansion_terms = await asyncio.to_thread(expand_question, question, self.settings)
        stage_latency["query_expansion"] = (time.perf_counter() - expansion_started) * 1000

        tokenize_started = time.perf_counter()
        expanded_text = " ".join([question, *expansion_terms])
        query_tokens = tokenize(expanded_text)
        query_fast_terms = _fast_term_set(question)
        stage_latency["tokenize"] = (time.perf_counter() - tokenize_started) * 1000

        async def run_lexical() -> tuple[list[tuple[str, float, int]], str, float]:
            lexical_started = time.perf_counter()
            rows, backend = await self._lexical_query(
                query_tokens,
                query_fast_terms=sorted(query_fast_terms),
                document_numbers=detected_document_numbers,
                top_k=self.settings.bm25_top,
                max_terms=32,
                law_ids=effective_law_ids,
                levels=levels,
            )
            return rows, backend, (time.perf_counter() - lexical_started) * 1000

        async def run_dense() -> tuple[list[tuple[str, float, int]], dict[str, float]]:
            return await self._dense_query(
                question,
                top_k=max(top_k, self.settings.rerank_candidates),
                chunk_limit=self.settings.dense_top,
                law_ids=effective_law_ids,
                levels=levels,
            )

        (bm25_rows, lexical_backend_used, lexical_ms), (dense_rows, dense_timings) = await asyncio.gather(
            run_lexical(),
            run_dense(),
        )
        stage_latency["lexical"] = lexical_ms
        stage_latency["bm25"] = lexical_ms
        stage_latency.update(dense_timings)
        hybrid_alpha = (
            self.settings.tantivy_hybrid_alpha
            if lexical_backend_used == "tantivy" else self.settings.hybrid_alpha
        )

        bm25_scores = {key: score for key, score, _ in bm25_rows}
        dense_scores = {key: score for key, score, _ in dense_rows}
        bm25_chunk = {key: chunk_id for key, _, chunk_id in bm25_rows}
        dense_chunk = {key: chunk_id for key, _, chunk_id in dense_rows}
        fused = fuse_scores(
            bm25_scores,
            dense_scores,
            alpha=hybrid_alpha,
            both_seen_bonus=self.settings.both_seen_bonus,
        )[: self.settings.rerank_candidates]

        chunk_ids = [
            chunk_id for key, *_ in fused
            for chunk_id in (bm25_chunk.get(key), dense_chunk.get(key))
            if chunk_id is not None
        ]
        chunk_ids = list(dict.fromkeys(chunk_ids))
        fetch_candidates_started = time.perf_counter()
        chunk_map = await self._fetch_rerank_chunks(chunk_ids)
        stage_latency["fetch_candidates"] = (time.perf_counter() - fetch_candidates_started) * 1000

        rerank_started = time.perf_counter()
        normalized_question = normalize_text(question)
        requested_articles = specific_requested_articles(normalized_question)
        reranked: list[tuple[str, float, float, float, float, int, dict[str, float]]] = []
        for key, hybrid_score, bm25_norm, dense_norm in fused:
            candidate_ids = [chunk_id for chunk_id in (bm25_chunk.get(key), dense_chunk.get(key)) if chunk_id in chunk_map]
            if not candidate_ids:
                continue
            chunk_id = candidate_ids[0]
            bm25_candidate = bm25_chunk.get(key)
            dense_candidate = dense_chunk.get(key)
            if len(candidate_ids) > 1:
                if dense_norm > bm25_norm and dense_candidate in chunk_map:
                    chunk_id = dense_candidate
                elif bm25_candidate in chunk_map:
                    chunk_id = bm25_candidate
            row = chunk_map[chunk_id]
            structural_title = " ".join([row["part_title"] or "", row["article_title"] or ""])
            title_terms = _fast_term_set(structural_title)
            title_overlap = len(query_fast_terms & title_terms) / max(1, len(query_fast_terms))
            phrase_hit = float(bool(normalized_question and normalized_question in normalize_text(structural_title)))
            article_concept = re.sub(
                r"^(?:điều|dieu)\s+[0-9]+[a-z]?\s*", "", normalize_text(row["article_title"] or ""),
            ).strip()
            article_title_hit = float(bool(
                article_concept and len(article_concept.split()) >= 2 and article_concept in normalized_question
            ))
            article_values = set(ARTICLE_RE.findall(normalize_text(
                f"{row['article_part_id']} {row['article_title']} {row['part_id']} {row['part_title']}"
            )))
            article_match = float(bool(requested_articles and requested_articles & article_values))
            document_match = float(bool(
                document_law_id_targets and str(row["document_law_id"]) in document_law_id_targets
            ))
            document_number_match = float(bool(
                detected_document_number_keys
                and normalize_document_number(row["document_number"]) in detected_document_number_keys
            ))
            score = (
                hybrid_score + 0.12 * title_overlap + 0.06 * article_title_hit
                + 0.05 * article_match + 0.01 * phrase_hit
                + 0.35 * document_match + 0.20 * document_number_match
            )
            features = {
                "title_overlap": title_overlap,
                "article_title_hit": article_title_hit,
                "article_match": article_match,
                "phrase_hit": phrase_hit,
                "document_match": document_match,
                "document_number_match": document_number_match,
            }
            reranked.append((key, score, hybrid_score, bm25_norm, dense_norm, chunk_id, features))
        reranked.sort(key=lambda row: row[1], reverse=True)
        stage_latency["rerank"] = (time.perf_counter() - rerank_started) * 1000

        top_reranked = reranked[:top_k]
        fetch_results_started = time.perf_counter()
        result_chunk_map = await self._fetch_chunks([
            chunk_id for _, _, _, _, _, chunk_id, _ in top_reranked
        ])
        stage_latency["fetch_results"] = (time.perf_counter() - fetch_results_started) * 1000
        stage_latency["fetch"] = stage_latency["fetch_candidates"] + stage_latency["fetch_results"]

        results: list[dict[str, Any]] = []
        for rank, (_, score, hybrid_score, bm25_norm, dense_norm, chunk_id, features) in enumerate(
            top_reranked, start=1
        ):
            row = result_chunk_map[chunk_id]
            issued_at = row["issued_at"].isoformat() if row["issued_at"] else None
            effective_at = row["effective_at"].isoformat() if row["effective_at"] else None
            source_part_updated_at = row["source_part_updated_at"].isoformat() if row["source_part_updated_at"] else None
            results.append({
                "rank": rank,
                "score": float(score),
                "hybrid_score": float(hybrid_score),
                "bm25_norm": float(bm25_norm),
                "dense_norm": float(dense_norm),
                "retrieval_chunk_id": int(row["id"]),
                "chunk_uid": row["chunk_uid"],
                "citation": {
                    "legal_document_id": int(row["legal_document_fk"]),
                    "legal_document_part_id": int(row["legal_document_part_fk"]),
                    "document_law_id": row["document_law_id"],
                    "part_id": row["part_id"],
                    "article_part_id": row["article_part_id"],
                    "chunk_index": int(row["chunk_index"]),
                    "char_start": int(row["char_start"]),
                    "char_end": int(row["char_end"]),
                },
                "document_law_id": row["document_law_id"],
                "document_id": row["document_id"],
                "document_title": row["document_title"],
                "document_number": row["document_number"],
                "document_type": row["document_type"],
                "field": row["document_field"],
                "issuer": row["issuer"],
                "signer": row["signer"],
                "issued_at": issued_at,
                "effective_at": effective_at,
                "status": row["document_status"],
                "part_id": row["part_id"],
                "parent_id": row["parent_part_id"],
                "level": row["part_level"],
                "part_title": row["part_title"],
                "article_id": row["article_part_id"],
                "article_title": row["article_title"],
                "ordinal": int(row["part_ordinal"]),
                "ancestor_part_ids": list(row["ancestor_part_ids"] or []),
                "ancestor_path": list(row["ancestor_titles"] or []),
                "source_citations": _json_value(row["source_citations"], []),
                "source_table": _json_value(row["source_table"], None),
                "document_relationships": _json_value(row["document_relationships"], []),
                "metadata": _json_value(row["metadata"], {}),
                "source_part_updated_at": source_part_updated_at,
                "snippet": row["content"],
                "features": features,
            })

        return {
            "question": question,
            "retrieval_mode": "hybrid" if dense_rows else "lexical",
            "expanded_terms": expansion_terms,
            "top_k": top_k,
            "settings": {
                "alpha": hybrid_alpha,
                "hybrid_alpha": self.settings.hybrid_alpha,
                "tantivy_hybrid_alpha": self.settings.tantivy_hybrid_alpha,
                "lexical_backend": self.settings.lexical_backend,
                "lexical_backend_used": lexical_backend_used,
                "tantivy_index_path": self.settings.tantivy_index_path,
                "bm25_top": self.settings.bm25_top,
                "dense_top": self.settings.dense_top,
                "dense_search_mode": self.settings.dense_search_mode,
                "hnsw_ef_search": self.settings.hnsw_ef_search,
                "rerank_candidates": self.settings.rerank_candidates,
                "embedding_column": "retrieval_chunks.embedding_bge_m3",
                "embedding_model": self.settings.embedding_model,
                "document_number_filter_enabled": self.settings.document_number_filter_enabled,
            },
            "detected_document_numbers": detected_document_numbers,
            "detected_document_law_ids": detected_document_law_ids,
            "effective_law_ids": list(effective_law_ids),
            "lexical_candidates": len(bm25_scores),
            "bm25_candidates": len(bm25_scores),
            "dense_candidates": len(dense_scores),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "stage_latency_ms": {key: round(value, 2) for key, value in stage_latency.items()},
            "results": results,
        }

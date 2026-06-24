from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import asyncpg

from app.config import get_settings, require_database_url


DEFAULT_OUTPUT = Path("data/eval/generated_gold.jsonl")
DEFAULT_LEVELS = ["article", "clause", "point"]
SPACE_RE = re.compile(r"\s+")
ARTICLE_PREFIX_RE = re.compile(r"^\s*(?:điều|dieu)\s+[0-9]+[a-z]?\s*[\.:]?\s*", re.IGNORECASE)
ENUM_PREFIX_RE = re.compile(r"^\s*(?:[0-9]+(?:\.[0-9]+)*\.?|[a-zđ]\))\s+", re.IGNORECASE)


SAMPLE_SQL = """
WITH ranked AS (
    SELECT
        id AS retrieval_chunk_id,
        legal_document_part_fk,
        document_law_id,
        document_id,
        document_title,
        document_number,
        document_type,
        document_field,
        issuer,
        part_id,
        part_level,
        part_title,
        article_part_id,
        article_title,
        retrieval_key,
        content,
        row_number() OVER (
            PARTITION BY retrieval_key
            ORDER BY
                CASE
                    WHEN part_level = 'clause'
                         AND length(coalesce(part_title, '')) BETWEEN 30 AND 260 THEN 0
                    WHEN part_level = 'point'
                         AND length(coalesce(part_title, '')) BETWEEN 30 AND 220 THEN 1
                    WHEN part_level = 'article' THEN 2
                    ELSE 3
                END,
                length(content) DESC,
                id ASC
        ) AS rn
    FROM retrieval_chunks
    WHERE length(content) >= $2
      AND ($3::text[] IS NULL OR document_law_id = ANY($3::text[]))
      AND ($4::text[] IS NULL OR part_level = ANY($4::text[]))
      AND ($5::text[] IS NULL OR document_type = ANY($5::text[]))
)
SELECT *
FROM ranked
WHERE rn = 1
ORDER BY md5(retrieval_key || ':' || $1::text)
LIMIT $6;
"""


@dataclass(frozen=True)
class GeneratedQuestion:
    question: str
    question_type: str


def compact_spaces(value: Any) -> str:
    return SPACE_RE.sub(" ", str(value or "")).strip()


def truncate_text(value: str, limit: int) -> str:
    value = compact_spaces(value)
    if len(value) <= limit:
        return value
    cut = value[: max(0, limit - 1)].rstrip()
    sentence_end = max(cut.rfind("."), cut.rfind(";"), cut.rfind(":"))
    if sentence_end >= limit * 0.55:
        cut = cut[: sentence_end + 1]
    return cut.rstrip(" ,;:") + "..."


def clean_heading(value: Any) -> str:
    text = compact_spaces(value)
    text = ARTICLE_PREFIX_RE.sub("", text)
    text = ENUM_PREFIX_RE.sub("", text)
    return text.strip(" -–—:.;")


def lower_first(value: str) -> str:
    value = value.strip()
    if not value:
        return value
    return value[:1].lower() + value[1:]


def document_label(row: dict[str, Any]) -> str:
    title = compact_spaces(row.get("document_title"))
    number = compact_spaces(row.get("document_number"))
    law_id = compact_spaces(row.get("document_law_id"))

    if title and len(title) <= 95:
        if number and number not in title:
            return f"{title} ({number})"
        return title
    if number:
        return f"văn bản {number}"
    if title:
        return truncate_text(title, 110)
    return f"văn bản {law_id}" if law_id else "văn bản pháp luật"


def topic_from_row(row: dict[str, Any]) -> tuple[str, str]:
    article_topic = clean_heading(row.get("article_title")) or clean_heading(row.get("part_title"))
    part_topic = clean_heading(row.get("part_title")) or article_topic
    if not article_topic:
        article_topic = compact_spaces(row.get("content"))
    if not part_topic:
        part_topic = article_topic
    return article_topic, part_topic


def normalize_question(value: str) -> str:
    question = compact_spaces(value).rstrip(" .")
    if not question.endswith("?"):
        question += "?"
    return question


def usable_topic(value: str, max_chars: int) -> bool:
    text = compact_spaces(value)
    if len(text) < 8 or len(text) > max_chars:
        return False
    return len(text.split()) >= 2


def generate_questions(row: dict[str, Any], max_variants: int) -> list[GeneratedQuestion]:
    doc = document_label(row)
    raw_article_topic, raw_part_topic = topic_from_row(row)
    article_topic = truncate_text(raw_article_topic, 150)
    part_topic = truncate_text(raw_part_topic, 140)
    questions: list[GeneratedQuestion] = []

    if usable_topic(raw_article_topic, 150):
        questions.append(GeneratedQuestion(
            normalize_question(f"{article_topic} được quy định như thế nào trong {doc}"),
            "article_topic",
        ))

    if (
        usable_topic(raw_part_topic, 140)
        and raw_part_topic.casefold() != raw_article_topic.casefold()
    ):
        questions.append(GeneratedQuestion(
            normalize_question(f"Theo {doc}, nội dung {lower_first(part_topic)} thuộc quy định nào"),
            "part_specific",
        ))

    number = compact_spaces(row.get("document_number"))
    if number and usable_topic(raw_article_topic, 120):
        questions.append(GeneratedQuestion(
            normalize_question(f"{number} quy định gì về {lower_first(article_topic)}"),
            "document_number_topic",
        ))

    field = compact_spaces(row.get("document_field"))
    if field and usable_topic(raw_article_topic, 120):
        questions.append(GeneratedQuestion(
            normalize_question(f"Trong lĩnh vực {field}, quy định về {lower_first(article_topic)} nằm ở đâu"),
            "field_topic",
        ))

    deduped: list[GeneratedQuestion] = []
    seen: set[str] = set()
    for item in questions:
        key = item.question.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) >= max_variants:
            break
    return deduped


def gold_item(row: dict[str, Any], generated: GeneratedQuestion, snippet_chars: int) -> dict[str, Any]:
    document_law_id = compact_spaces(row.get("document_law_id"))
    part_id = compact_spaces(row.get("part_id"))
    return {
        "question": generated.question,
        "question_type": generated.question_type,
        "expected_retrieval_keys": [compact_spaces(row.get("retrieval_key"))],
        "expected_part_refs": [f"{document_law_id}:{part_id}"],
        "expected_legal_document_part_ids": [int(row["legal_document_part_fk"])],
        "gold_document_law_id": document_law_id,
        "gold_document_id": compact_spaces(row.get("document_id")),
        "gold_document_title": compact_spaces(row.get("document_title")),
        "gold_document_number": compact_spaces(row.get("document_number")),
        "gold_document_type": compact_spaces(row.get("document_type")),
        "gold_document_field": compact_spaces(row.get("document_field")),
        "gold_issuer": compact_spaces(row.get("issuer")),
        "gold_article_part_id": compact_spaces(row.get("article_part_id")) or part_id,
        "gold_article_title": compact_spaces(row.get("article_title")),
        "gold_part_id": part_id,
        "gold_part_level": compact_spaces(row.get("part_level")),
        "gold_part_title": compact_spaces(row.get("part_title")),
        "gold_snippet": truncate_text(compact_spaces(row.get("content")), snippet_chars),
    }


async def fetch_candidate_rows(
    *,
    seed: str,
    row_limit: int,
    min_content_chars: int,
    law_ids: list[str],
    levels: list[str],
    document_types: list[str],
) -> list[dict[str, Any]]:
    settings = get_settings()
    connection = await asyncpg.connect(
        require_database_url(settings.database_url),
        timeout=30,
        command_timeout=180,
    )
    try:
        rows = await connection.fetch(
            SAMPLE_SQL,
            seed,
            min_content_chars,
            law_ids or None,
            levels or None,
            document_types or None,
            row_limit,
        )
        return [dict(row) for row in rows]
    finally:
        await connection.close()


async def build_benchmark(args: argparse.Namespace) -> list[dict[str, Any]]:
    row_limit = max(args.limit * 3, args.limit + 25)
    rows = await fetch_candidate_rows(
        seed=str(args.seed),
        row_limit=row_limit,
        min_content_chars=args.min_content_chars,
        law_ids=args.law_id,
        levels=args.level,
        document_types=args.document_type,
    )

    items: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    for row in rows:
        for question in generate_questions(row, args.variants_per_key):
            key = question.question.casefold()
            if key in seen_questions:
                continue
            seen_questions.add(key)
            items.append(gold_item(row, question, args.snippet_chars))
            if len(items) >= args.limit:
                return items
    return items


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a retrieval benchmark JSONL from retrieval_chunks."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=100, help="Maximum number of benchmark questions to write.")
    parser.add_argument("--seed", default="42", help="Deterministic sampling seed.")
    parser.add_argument("--min-content-chars", type=int, default=80)
    parser.add_argument("--snippet-chars", type=int, default=360)
    parser.add_argument("--variants-per-key", type=int, default=2)
    parser.add_argument(
        "--level",
        action="append",
        default=None,
        help="Part level to sample. Repeatable. Defaults to article, clause, and point.",
    )
    parser.add_argument("--law-id", action="append", default=[], help="Restrict to a LegalDocument lawId.")
    parser.add_argument("--document-type", action="append", default=[], help="Restrict to a document type.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.level is None:
        args.level = list(DEFAULT_LEVELS)
    if args.limit < 1:
        raise SystemExit("--limit must be at least 1.")
    if args.variants_per_key < 1:
        raise SystemExit("--variants-per-key must be at least 1.")
    items = asyncio.run(build_benchmark(args))
    write_jsonl(args.output, items)
    print(f"[benchmark] Wrote {len(items)} examples to {args.output}")
    print("[benchmark] Evaluate with:")
    print(f"  python -m app.evaluate --gold {args.output} --mode retrieval_key --top-k 20 --beta 2")


if __name__ == "__main__":
    main()

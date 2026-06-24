from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean
from typing import Any

from app.retrieval import RetrievalEngine


def precision_recall_fbeta(gold: set[str], pred: list[str], beta: float = 2.0) -> dict[str, float]:
    pred_set = set(pred)
    if not gold and not pred_set:
        return {"precision": 1.0, "recall": 1.0, "f_beta": 1.0}
    if not gold:
        return {"precision": 0.0, "recall": 0.0, "f_beta": 0.0}
    true_positive = len(gold & pred_set)
    precision = true_positive / len(pred_set) if pred_set else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    if precision == 0.0 and recall == 0.0:
        f_beta = 0.0
    else:
        beta2 = beta * beta
        f_beta = (1 + beta2) * precision * recall / (beta2 * precision + recall)
    return {"precision": precision, "recall": recall, "f_beta": f_beta}


def first_hit_rank(gold: set[str], pred: list[str]) -> int | None:
    if not gold:
        return None
    for index, value in enumerate(pred, start=1):
        if value in gold:
            return index
    return None


def load_gold(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Gold file not found: {path}. Create it first, for example:\n"
            '{"question":"Điều kiện kết hôn là gì?",'
            '"expected_retrieval_keys":["238640:dieu_8"]}\n'
        )
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    if isinstance(payload, dict) and "items" in payload:
        return list(payload["items"])
    if isinstance(payload, list):
        return payload
    raise ValueError("Gold file must be JSON list, JSON object with items, or JSONL.")


def gold_ids(item: dict[str, Any], mode: str) -> set[str]:
    if mode == "part_fk":
        values = item.get("expected_legal_document_part_ids") or item.get("gold_legal_document_part_ids") or []
    elif mode == "part_ref":
        values = item.get("expected_part_refs") or item.get("gold_part_refs") or []
    elif mode == "retrieval_key":
        values = item.get("expected_retrieval_keys") or item.get("gold_retrieval_keys") or []
    else:
        raise ValueError(f"Unsupported eval mode: {mode}")
    return {str(value) for value in values}


def prediction_ids(results: list[dict[str, Any]], mode: str) -> list[str]:
    values: list[str] = []
    for result in results:
        citation = result["citation"]
        if mode == "part_fk":
            values.append(str(citation["legal_document_part_id"]))
        elif mode == "part_ref":
            values.append(f"{citation['document_law_id']}:{citation['part_id']}")
        elif mode == "retrieval_key":
            article_part_id = citation["article_part_id"] or citation["part_id"]
            values.append(f"{citation['document_law_id']}:{article_part_id}")
        else:
            raise ValueError(f"Unsupported eval mode: {mode}")
    return values


async def evaluate(path: Path, top_k: int, mode: str, beta: float) -> dict[str, Any]:
    items = load_gold(path)
    engine = await RetrievalEngine.create()
    rows: list[dict[str, Any]] = []
    try:
        for item in items:
            question = str(item.get("question") or item.get("query") or "").strip()
            if not question:
                continue
            payload = await engine.retrieve(question, top_k=top_k)
            gold = gold_ids(item, mode)
            pred = prediction_ids(payload["results"], mode)
            metrics = precision_recall_fbeta(gold, pred, beta=beta)
            rank = first_hit_rank(gold, pred)
            rows.append({
                "question": question,
                "gold": sorted(gold),
                "pred": pred,
                "first_hit_rank": rank,
                "reciprocal_rank": 1.0 / rank if rank else 0.0,
                **metrics,
            })
    finally:
        await engine.close()

    summary = {
        "count": len(rows),
        "top_k": top_k,
        "mode": mode,
        "beta": beta,
        "precision": mean([row["precision"] for row in rows]) if rows else 0.0,
        "recall": mean([row["recall"] for row in rows]) if rows else 0.0,
        "f_beta": mean([row["f_beta"] for row in rows]) if rows else 0.0,
        "hit_at_1": mean([row["first_hit_rank"] == 1 for row in rows]) if rows else 0.0,
        "hit_at_5": mean([
            row["first_hit_rank"] is not None and row["first_hit_rank"] <= 5 for row in rows
        ]) if rows else 0.0,
        "hit_at_k": mean([row["first_hit_rank"] is not None for row in rows]) if rows else 0.0,
        "mrr": mean([row["reciprocal_rank"] for row in rows]) if rows else 0.0,
        "mean_first_hit_rank": mean([
            row["first_hit_rank"] for row in rows if row["first_hit_rank"] is not None
        ]) if any(row["first_hit_rank"] is not None for row in rows) else None,
    }
    return {"summary": summary, "items": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval precision/recall/F-beta.")
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument(
        "--mode",
        choices=["part_fk", "part_ref", "retrieval_key"],
        default="retrieval_key",
        help=(
            "part_fk compares LegalDocumentPart.id; part_ref compares lawId:partId; "
            "retrieval_key compares lawId:articlePartId and is usually best for article-level retrieval."
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print only the summary metrics to stdout. The full report is still written with --output.",
    )
    args = parser.parse_args()
    payload = asyncio.run(evaluate(args.gold, args.top_k, args.mode, args.beta))
    printable = payload["summary"] if args.summary_only else payload
    text = json.dumps(printable, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

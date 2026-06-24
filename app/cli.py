from __future__ import annotations

import argparse
import asyncio
import json

from app.retrieval import RetrievalEngine


async def run(args: argparse.Namespace) -> dict:
    engine = await RetrievalEngine.create()
    try:
        return await engine.retrieve(
            args.question,
            top_k=args.top_k,
            law_ids=args.law_id,
            levels=args.level,
        )
    finally:
        await engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve legal document parts for one question.")
    parser.add_argument("--question", "-q", required=True)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--law-id", action="append", default=[])
    parser.add_argument("--level", action="append", default=[])
    args = parser.parse_args()
    payload = asyncio.run(run(args))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

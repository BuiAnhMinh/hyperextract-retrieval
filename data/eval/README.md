# Retrieval evaluation gold files

Use JSONL or JSON.

For article-level retrieval, prefer `expected_retrieval_keys`:

```jsonl
{"question":"Điều kiện kết hôn là gì?","expected_retrieval_keys":["238640:dieu_8"]}
```

Other supported modes:

```jsonl
{"question":"Điều kiện kết hôn là gì?","expected_legal_document_part_ids":[123]}
{"question":"Điều kiện kết hôn là gì?","expected_part_refs":["238640:khoan_1_dieu_8"]}
```

Generate a larger seed set directly from `retrieval_chunks`:

```bash
uv run python -m app.benchmark \
  --output data/eval/generated_gold.jsonl \
  --limit 100 \
  --seed 42
```

The generated file is deterministic for the same indexed database and seed. It
uses `expected_retrieval_keys` for article-level evaluation and also stores
gold document/part metadata so each generated question can be reviewed.

The evaluator summary includes precision/recall/F2 plus rank-oriented retrieval
metrics: `hit_at_1`, `hit_at_5`, `hit_at_k`, `mrr`, and
`mean_first_hit_rank`.

Use `--summary-only` when running larger files so stdout stays short while the
full per-question report is saved with `--output`.

# HyperExtract Retrieval

VLSP-style hybrid retrieval over the existing HyperExtract Postgres schema.

This repo indexes `LegalDocument` and `LegalDocumentPart` into derived Postgres
retrieval tables plus a Tantivy lexical BM25 index. Postgres remains the source
of truth for citations and dense vectors; Tantivy handles fast inverted-index
search for the lexical leg of hybrid retrieval.

## Database requirements

The target database must have pgvector installed on the Postgres host:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

The current supplied server does not yet have pgvector installed at the system
level; `CREATE EXTENSION vector` fails because `vector.control` is missing. Once
pgvector is installed on the server, the commands below will create and populate
the retrieval schema.

## Derived tables

`python -m app.schema` creates:

- `retrieval_chunks`
  - one row per indexed legal chunk;
  - foreign keys to `LegalDocument(id)` and `LegalDocumentPart(id)`;
  - source metadata copied from the document and part;
  - `source_citations`, `source_table`, `document_relationships`, and `metadata`;
  - `embedding_bge_m3 vector(1024)`;
  - HNSW cosine index on `embedding_bge_m3`;
  - document-number index for exact document disambiguation.
- `retrieval_chunk_stats`
- `retrieval_chunk_term_freq`
- `retrieval_chunk_term_stats`
- `retrieval_chunk_collection_stats`

The `retrieval_chunk_*` BM25 tables mirror VLSP’s `article_chunks`,
`chunk_stats`, `chunk_term_freq`, `chunk_term_stats`, and
`chunk_collection_stats`, but adapted to the `LegalDocumentPart` hierarchy.
They are still built as a SQL fallback and audit path. The default lexical
runtime path is the generated Tantivy index under `data/tantivy/retrieval`.

## Chunking

`app.index` reads `LegalDocument` joined with `LegalDocumentPart`, reconstructs
parent headings through `parentId`, skips structure-only levels, and splits long
parts with overlap.

Each chunk’s search text includes:

```text
Văn bản: ...
Số hiệu: ...
Loại văn bản: ...
Lĩnh vực: ...
Cơ quan ban hành: ...
Cấu trúc: Chương ... > Điều ...
Nội dung: ...
```

The stored citation points back to:

- `legal_document_fk`
- `legal_document_part_fk`
- `document_law_id`
- `part_id`
- `article_part_id`
- `chunk_index`
- `char_start`
- `char_end`

BM25 tokenization uses `underthesea.word_tokenize(..., format="text")` by
default, matching the old VLSP pipeline. The current defaults also add
unaccented variants of Vietnamese tokens to make accentless queries more robust.
Set `TOKENIZE_ADD_UNACCENTED=false` for stricter old-pipeline parity.

## Build pipeline

```bash
cp .env.example .env
uv sync --extra local-embeddings
```

Create tables:

```bash
uv run python -m app.schema
```

Build chunks and persisted BM25 stats:

```bash
uv run python -m app.index
```

Build the Tantivy lexical BM25 index from `retrieval_chunks`:

```bash
uv run python -m app.tantivy_index build
```

The generated Tantivy files are ignored by git. Rebuild this index after
changing chunk content, tokenization, schema version, or `retrieval_chunks`.

Persist BGE-M3 embeddings in `retrieval_chunks.embedding_bge_m3`:

```bash
uv run python -m app.embed_database
```

Audit chunk citations and BM25 table consistency:

```bash
uv run python -m app.audit_index
```

## Query

CLI:

```bash
uv run python -m app.cli \
  -q "Điều kiện kết hôn theo Luật Hôn nhân và gia đình là gì?" \
  --top-k 10
```

API:

```bash
uv run uvicorn app.api:app --host 0.0.0.0 --port 7000
```

```bash
curl -X POST http://127.0.0.1:7000/v1/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"question":"Điều kiện kết hôn là gì?","top_k":10}'
```

## Retrieval behavior

The API performs:

1. Tantivy BM25 over the on-disk lexical index.
2. SQL ANN over `retrieval_chunks.embedding_bge_m3` using pgvector cosine HNSW.
3. Article-level grouping through `retrieval_key`.
4. Hybrid fusion plus lightweight legal reranking.
5. Citation-rich result formatting for downstream answer generation.

The retriever also detects legal document numbers in questions, such as
`31/2026/QĐ-UBND` or accentless `31/2026/QD-UBND`, and uses the matching
`document_law_id` as an automatic filter when the number resolves in Tantivy
or `retrieval_chunks`. Set `DOCUMENT_NUMBER_FILTER_ENABLED=false` to disable
this.

Useful speed/recall knobs:

- `LEXICAL_BACKEND=tantivy` uses Tantivy. Set `sql` for the old SQL BM25 path,
  or `auto` to prefer Tantivy when a compatible index is present.
- `TANTIVY_INDEX_PATH=data/tantivy/retrieval` points to the generated index.
- `TANTIVY_SEARCH_LIMIT=2000` controls how many raw lexical hits Tantivy returns
  before grouping by `retrieval_key`.
- `TANTIVY_HYBRID_ALPHA=0.12` tunes lexical/dense fusion for Tantivy scoring.
  SQL fallback still uses `HYBRID_ALPHA`.
- `BM25_TOP=300` controls grouped lexical candidates passed into fusion.
- `DENSE_SEARCH_MODE=ann` uses pgvector HNSW. Set `exact` for exact pgvector
  scans on small corpora or debugging runs.
- `HNSW_EF_SEARCH=100` controls HNSW recall/latency.
- `DENSE_TOP=500` controls dense chunk candidates before article grouping.
- `RERANK_CANDIDATES=80` controls fused article candidates passed to the
  lightweight reranker.

Responses include `settings.lexical_backend_used` plus `stage_latency_ms` with
`document_lookup`, `tokenize`, `lexical`, `bm25`, `dense_embed`, `dense_sql`,
`fetch_candidates`, `rerank`, and `fetch_results` timings.

## Evaluation

Create a gold JSONL file such as:

```jsonl
{"question":"Điều kiện kết hôn là gì?","expected_retrieval_keys":["238640:dieu_8"]}
```

Or generate a seed benchmark from the indexed database:

```bash
uv run python -m app.benchmark \
  --output data/eval/generated_gold.jsonl \
  --limit 100 \
  --seed 42
```

Each generated row includes the evaluator fields plus auditable gold metadata
such as document title, document number, article title, part title, and snippet.

Then run:

```bash
uv run python -m app.evaluate \
  --gold data/eval/gold.jsonl \
  --mode retrieval_key \
  --top-k 20 \
  --beta 2 \
  --summary-only
```

The summary reports macro-averaged precision, recall, F2, Hit@1, Hit@5,
Hit@K, MRR, and mean first-hit rank. Use `--mode part_fk` to evaluate exact
`LegalDocumentPart.id` citations, or `--mode part_ref` to evaluate
`lawId:partId` citations.

## Tests

```bash
uv run python -m unittest discover -s tests -v
```

## Main modules

- `app/schema.py`: pgvector chunk schema and SQL BM25 fallback schema.
- `app/index.py`: database chunk creation and SQL BM25 fallback rebuild.
- `app/tantivy_index.py`: Tantivy lexical BM25 build/search CLI.
- `app/embed_database.py`: BGE-M3 embedding writer.
- `app/retrieval.py`: Tantivy or SQL lexical search, pgvector ANN, fusion, and citation output.
- `app/api.py`: FastAPI service.

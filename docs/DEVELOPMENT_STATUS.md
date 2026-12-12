# AtlasFlow Development Status

Read this before starting a new phase; update it after completing each phase.
Last updated: end of Phase 2 (final adjustments applied).

## Completed phases

### Phase 1: Project initialization
- `pyproject.toml` (setuptools, src layout, Python 3.11), `.env.example`, `README.md`.
- `src/atlasflow/config.py`: single validated `Settings` (pydantic-settings). API keys are optional
  at construction and checked lazily via `require_*()`. Paths anchor to the project root.
  LangSmith tracing is off by default.
- `src/atlasflow/logging_setup.py`: stdlib logging.
- Reranking decision: Pinecone managed reranking (`bge-reranker-v2-m3`, Inference API) replaces local
  Sentence Transformers. No PyTorch dependency. Not implemented yet (Phase 4).

### Phase 2: Ingestion and metadata
- `config/document_manifest.json`: hand-curated metadata for all 28 documents.
- `src/atlasflow/schemas.py`: `DocumentMeta`, `Manifest`, `Chunk` and related models.
- `src/atlasflow/ingestion/`:
  - `manifest.py`: loads the manifest and validates it against the knowledge base.
  - `chunking.py`: custom heading parser plus recursive splitting of oversized sections.
  - `tokens.py`: exact tiktoken counting from a verified local cache; explicit `approx` for tests.
  - `pipeline.py`: offline ingestion writing `artifacts/chunks.jsonl` and `artifacts/ingestion_report.json`.
- Run: `python -m atlasflow.ingestion.pipeline`

## Repository structure

```
CLAUDE.md                      project instructions
README.md  pyproject.toml  .env.example  .gitignore
config/document_manifest.json  curated metadata (version-controlled)
docs/DEVELOPMENT_STATUS.md     this file
src/atlasflow/
  config.py  logging_setup.py  schemas.py
  ingestion/  manifest.py  chunking.py  tokens.py  pipeline.py
tests/
  conftest.py  helpers.py
  test_config.py  test_tokens.py  test_chunking.py  test_manifest.py  test_ingestion_pipeline.py
artifacts/                     generated, git-ignored (chunks.jsonl, ingestion_report.json)
atlasflow_knowledge_base/      original KB, read-only, git-ignored
Notes/                         private; never read or modify
```

## Test results (actual)
`python -m pytest`: **87 passed, 0 skipped, 0 failed** (about 1.2 s, fully offline).
By file: test_config 35, test_tokens 13, test_chunking 16, test_manifest 14, test_ingestion_pipeline 9.
Tests that need the real tiktoken vocabulary use only the already-cached local copy and skip otherwise.

## Ingestion statistics (tiktoken `cl100k_base`, exact)
| Measure | Value |
|---|---|
| Documents | 28 |
| Chunks | 233 (222 from current documents, 11 from historical documents) |
| Oversized (split) sections | 0 |
| Chunks over 500 tokens | 0 |
| Tokens per chunk | min 13, max 137, mean 49.3, median 47, total 11,490 |
| Corpus SHA-256 | `42ca9325d2c81fd553a7686c18785156d9b7b929f47f564d55f7b8edcce56652` |

Re-running produces byte-identical artifacts (`chunks.jsonl` SHA-256 starts `4dc66bb9`).
Nine documents state a date explicitly: six `last_updated`, two `release_window`, one `last_reviewed`.

## Important technical decisions
- Chunk unit is the section under an H1/H2/H3 heading. Heading breadcrumb is prepended to `embedding_text`
  (embedded and BM25-indexed). `text` is the original section text used for citations.
- Custom heading parser (not `MarkdownHeaderTextSplitter`): preserves original text, heading lines and
  1-based source line numbers, and ignores `#` inside code fences.
- IDs: `doc_id` is the filename stem; `chunk_id` is `<doc_id>:c<NNN>` (ordinal in the document).
  `content_hash` is the SHA-256 of `embedding_text`.
- Manifest provenance: every classification is `explicit` (with a verbatim quote validated against the
  document) or `inferred`. Dates are explicit only and never invented.
- Authority is topic-specific: only `11-data-retention-policy` (audit and data retention) and
  `18-api-rate-limits` (current API rate limits) are `authoritative`, each for the topics in `authoritative_for`.
- `historical` status (`27`, `28`) does not invalidate every statement in a document. Supersession is
  topic-specific, and historical documents stay retrievable.
- Tokenizer: default `tiktoken`/`cl100k_base`, which matches all supported embedding models
  (config validation rejects a mismatch). The cached vocabulary is verified by SHA-256. A missing or corrupt
  cache raises an actionable error. There is no implicit download and no silent approximate fallback.
- Reranking: Pinecone standalone reranking after dense retrieval, BM25 and RRF, behind a small replaceable
  function. On failure or quota exhaustion, fall back to RRF order with logging and tracing.

## Known limitations
- Chunks from a recursively split section inherit the parent section's `line_start`/`line_end`. No section
  in the current corpus is split, so this is untested on real data.
- Ordinal chunk IDs shift when sections are inserted or removed in a document. Use `content_hash` for change detection.
- Stale vectors after re-ingestion are not handled yet (Phase 3 indexing).
- Some chunks are very short (a title plus one line). They were not merged.
- The tiktoken cache check depends on tiktoken's cache file naming; a future tiktoken version could change it.
  The vocabulary lives in the system temp directory by default; set `TIKTOKEN_CACHE_DIR` to pin it.
- Manifest categories, topics, `standard`/`supporting` authority levels, `28` as historical, `26` as current,
  and 40 inferred relations are curator judgements awaiting owner review. Fact-level supersession is not
  recorded in the manifest.
- No lock file yet; dependencies use lower bounds only.

## Pending Phase 3 tasks
- Embedding generation with `text-embedding-3-small` (1536 dimensions) in `src/atlasflow/` (lazy OpenAI client).
- Pinecone index validation (dimension/metric match config) and idempotent upsert of `chunks.jsonl`
  using `content_hash` to skip unchanged chunks.
- Stale-vector handling: delete vectors for chunk IDs no longer in `chunks.jsonl`, and re-upsert changed content.
- Dense retrieval (top 15) with metadata returned.
- Baseline generation: Pydantic structured output, evidence statuses, citation validation against retrieved context.
- Input validation and prompt-injection safeguards for the baseline path.
- Mocked offline tests for all of the above.

## External services not configured yet
- OpenAI: API key and chat model (`CHAT_MODEL` unset).
- Pinecone: API key, index (manual creation), namespace, cloud and region. Reranking quota not used yet.
- LangSmith: tracing disabled; no key or project configured.
- No real `.env` exists. The tiktoken `cl100k_base` vocabulary is cached locally, initialized by the project owner.

# AtlasFlow Development Status

Read this before starting a new phase; update it after completing each phase.
Last updated: end of Phase 3 (Baseline RAG implemented, tested offline, and live-verified by the project owner).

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

### Phase 3: Complete Baseline RAG (implemented, tested offline, live-verified)
- External clients (`clients.py`): lazy, cached-per-settings factories for OpenAI embeddings and ChatOpenAI
  (LangChain) and the Pinecone client/index. No network at import; timeouts from `REQUEST_TIMEOUT_S`, bounded
  retries from `API_MAX_RETRIES`. Embeddings send raw text (`check_embedding_ctx_length=False`), so no client-side
  tokenization. The chat model sends only `max_completion_tokens` (no `temperature`; reasoning-model safe).
- Errors (`errors.py`): `ExternalServiceError` with a `kind` (authentication, rate_limit, connection, timeout,
  bad_request, not_found, service, unknown). Messages and logs carry only the exception class, HTTP status and a
  short error code, never provider message text (OpenAI's can echo a partially masked key).
  `call_with_retries` retries only transient kinds with bounded exponential backoff (used for Pinecone).
- Canonical chunks (`chunk_store.py`): validates `chunks.jsonl` (unique IDs, ID/document consistency, non-empty
  text, `content_hash` integrity, agreement with `ingestion_report.json` chunk count).
- Vector store (`vectorstore.py`): `validate_index` (ready, dimension, metric, dense) and `NamespaceStore`, bound to
  one non-empty namespace, delete-by-explicit-ID only, per-call timeout and retries.
- Indexing (`indexing/records.py`, `indexing/pipeline.py`): manual CLI
  `python -m atlasflow.indexing.pipeline [--dry-run] [--delete-stale]`. Incremental and idempotent: a chunk is
  skipped when stored metadata equals what would be written now. Stale vectors are reported, and deleted only with
  `--delete-stale`, after the new corpus is validated, all embeddings checked and all upserts acknowledged.
  Writes `artifacts/indexing_report.json`. Exit codes 0 / 1 failed / 2 stale vectors remain.
- Dense retrieval (`retrieval/dense.py`): query embedding + Pinecone top `DENSE_TOP_K`; hits hydrated from canonical
  chunks; unknown IDs or `content_hash`/`embedding_model` mismatches are excluded as stale; all-stale raises
  `IndexMismatchError`. No similarity threshold; historical documents are kept.
- Generation (`rag/prompts.py`, `rag/generation.py`): approved system prompt (SHA-256 pinned by a test); evidence and
  question are delimited untrusted user-turn content with delimiter neutralization; one
  `with_structured_output(LLMAnswer, method="json_schema", strict=True, include_raw=True)` call.
- Citation validation (`rag/citations.py`): every cited ID must be in the exact evidence supplied to the model, every
  claim needs a citation, `answered/partial/conflicting` need at least one claim, chunk-ID-like strings in prose must
  be supplied IDs. Any failure withholds the answer. Sources are built from canonical metadata.
- Orchestration (`rag/pipeline.py`): `answer_question(question, mode="baseline")` returns an `AnswerResult`;
  expected failures set `error` and leave `status=None`, so errors cannot be confused with abstentions.
  `mode="adaptive"` raises `NotImplementedError`.
- Input guardrails (`rag/guardrails.py`): type, empty/whitespace, control characters, `MAX_QUERY_CHARS`.
- CLI (`cli.py`): `python -m atlasflow.cli retrieve "<q>"` and `python -m atlasflow.cli ask "<q>" [--debug]`.
- Schemas added to `schemas.py`: `RetrievedChunk`, `LLMClaim`, `LLMAnswer`, `SourceCitation`, `VerifiedClaim`,
  `TokenUsage`, `PipelineError`, `AnswerResult`.
- New settings: `EMBEDDING_BATCH_SIZE` (64), `UPSERT_BATCH_SIZE` (100), `ANSWER_MAX_OUTPUT_TOKENS` (3000),
  `API_MAX_RETRIES` (2). `PINECONE_NAMESPACE` is now required for indexing/retrieval (`require_pinecone_namespace`).
  `.env.example` updated; a test keeps it in sync with `Settings`.

#### Phase 3 live verification (actual results, run manually by the project owner)
- OpenAI embeddings (`text-embedding-3-small`) and `gpt-5.4-mini` connectivity verified.
- Pinecone: standard vector index `atlasflow-vectors`, namespace `atlasflow-v1`. The initial index was created with a
  document schema, which is incompatible with the Vectors API (upsert/query/list/fetch) this application uses. Creating a
  standard vector index fixed it with no application code change. The README now says the index must be a standard
  vector index.
- Initial indexing: 233 chunks embedded, 233 vectors uploaded, 0 failed uploads, 0 stale vectors. Expected and observed
  namespace vector count both 233. Indexing time 11.172 s. Local embedding token count 11,490 (sum of chunk `token_count`,
  not API-reported usage).
- Offline suite: 364 passed.
- First grounded answer: the current Growth plan API rate limit is 180 requests/minute. Latency 6.214 s; token usage
  1,380 input and 91 output. The historical October 2025 rate limit was correctly answered as 120 requests/minute.
- Baseline smoke tests demonstrated grounding, missing-information handling, historical reasoning, false-premise
  correction, external-knowledge abstention and basic prompt-injection resistance.
- These are manual smoke-test observations, not formal evaluation results (no golden dataset or metrics yet).
- Baseline retrieval and generation behaviour was not changed after the live run.

## Repository structure

```
CLAUDE.md                      project instructions
README.md  pyproject.toml  .env.example  .gitignore
config/document_manifest.json  curated metadata (version-controlled)
docs/DEVELOPMENT_STATUS.md     this file
src/atlasflow/
  config.py  logging_setup.py  schemas.py  errors.py  clients.py  chunk_store.py
  vectorstore.py  embedding.py  cli.py
  ingestion/  manifest.py  chunking.py  tokens.py  pipeline.py
  indexing/   records.py  pipeline.py
  retrieval/  dense.py
  rag/        guardrails.py  prompts.py  generation.py  citations.py  pipeline.py
tests/
  conftest.py  helpers.py  fakes.py
  Phase 1-2: test_config  test_tokens  test_chunking  test_manifest  test_ingestion_pipeline
  Phase 3:   test_errors  test_clients  test_chunk_store  test_indexing_records  test_vectorstore
             test_indexing_pipeline  test_dense_retrieval  test_guardrails  test_prompts  test_citations
             test_generation  test_baseline_pipeline  test_cli  test_pinecone_sdk_compat  test_openai_wire_compat
artifacts/                     generated, git-ignored (chunks.jsonl, ingestion_report.json, indexing_report.json)
atlasflow_knowledge_base/      original KB, read-only, git-ignored
Notes/                         private; never read or modify
```

## Test results (actual)
`python -m pytest`: **364 passed, 0 skipped, 0 failed** (about 5 s, fully offline). The original 87 Phase 1-2 tests
still pass unchanged (test_config now has 48 tests: 35 original + 13 added).
By file: baseline_pipeline 38, chunk_store 12, chunking 16, citations 17, cli 10, clients 10, config 48,
dense_retrieval 18, errors 29, generation 26, guardrails 16, indexing_pipeline 29, indexing_records 11,
ingestion_pipeline 9, manifest 14, openai_wire_compat 10, pinecone_sdk_compat 4, prompts 10, tokens 13,
vectorstore 24.
Test isolation: an autouse fixture ignores the real `.env` and process settings and blocks non-loopback sockets and
DNS, so a test that tried to reach an external service would fail loudly.
Offline compatibility evidence against the installed SDKs (openai 3.68.0, langchain-openai 1.8.9, langchain-core 1.9.4,
pinecone 7.3.0): the real `ChatOpenAI`/`OpenAIEmbeddings` objects are exercised against an in-memory HTTP transport
(request bodies, strict `json_schema` response format, parsing, errors), and the real Pinecone `Index`/model classes
against a stubbed API layer. This found that the SDK RAISES (rather than returns) `LengthFinishReasonError`,
`ContentFilterFinishReasonError` and pydantic `ValidationError` for truncated/filtered/unparsable output; generation
handles all three.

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
- IDs: `doc_id` is the filename stem; `chunk_id` is `<doc_id>:c<NNN>` (ordinal in the document) and is the Pinecone
  vector ID. `content_hash` is the SHA-256 of `embedding_text`.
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
- Phase 3: the local `chunks.jsonl` is the source of truth for evidence; Pinecone metadata is a convenience copy and
  a staleness signal (`content_hash`, `embedding_model`). Embeddings are all generated and validated before any
  write; deletion is last and opt-in (`--delete-stale`). No delete-all/filter/namespace/index deletion exists in code.
- Phase 3: Baseline evidence shows chunk ID, title, file, section and lines only (no authority/status/date) so the
  Adaptive configuration's source-authority features are a real, comparable difference.
- Phase 3: a retrieval/generation/validation failure yields `AnswerResult(status=None, error=...)`; only a genuine
  "no evidence" outcome yields `status="insufficient"` (without calling the model). Evaluation must treat the two
  differently.
- Phase 3: a cited ID outside the evidence supplied to the model fails validation even if the chunk was retrieved
  (only the top `FINAL_CONTEXT_K` are supplied).

## Known limitations
- Chunks from a recursively split section inherit the parent section's `line_start`/`line_end`. No section
  in the current corpus is split, so this is untested on real data.
- Ordinal chunk IDs shift when sections are inserted or removed in a document. Use `content_hash` for change detection;
  the indexing plan compares full stored metadata, so shifted IDs re-upsert and the old IDs become stale.
- Some chunks are very short (a title plus one line). They were not merged.
- The tiktoken cache check depends on tiktoken's cache file naming; a future tiktoken version could change it.
  The vocabulary lives in the system temp directory by default; set `TIKTOKEN_CACHE_DIR` to pin it.
- Manifest categories, topics, `standard`/`supporting` authority levels, `28` as historical, `26` as current,
  and 40 inferred relations are curator judgements awaiting owner review. Fact-level supersession is not
  recorded in the manifest.
- No lock file yet; dependencies use lower bounds only. `urllib3>=1.26.5` is now declared in `pyproject.toml` because
  `errors.py` imports it directly (it was previously only a transitive dependency).
- Live-verified in the owner's first run: a real `gpt-5.4-mini` strict structured-output call, index-host resolution,
  listing/upserting into a never-written namespace, and the default `REQUEST_TIMEOUT_S` (30 s) with a 6.2 s answer.
  Not yet observed: truncation at `ANSWER_MAX_OUTPUT_TOKENS=3000` (the first reported answer used 91 output tokens) and
  rate limiting.
- Indexing report token counts are local `token_count` sums, not API-reported usage (LangChain's `embed_documents`
  does not return usage). Query-embedding tokens are not tracked yet.
- Pinecone `list`/stats are eventually consistent: a re-run right after indexing may re-embed and re-upsert some
  chunks (harmless, idempotent) and stale detection may lag; `--dry-run` later confirms.
- Pinecone `list_paginated` is serverless-only (the project's index is serverless).
- Baseline context selection is plain top-K by similarity (no condition/exception/conflict awareness).
- Citation validation is structural, not semantic. Faithfulness/citation support are evaluation-phase metrics.
- Input guardrails are basic; no overall request deadline (only per-call timeouts and bounded retries).
- No conversation history, Streamlit UI, LangSmith tracing, feedback or evaluation dataset yet.

### Baseline limitations observed in live smoke tests (not formal evaluation results)
Baseline retrieval and generation are intentionally unchanged; these are inputs for Phase 4 and evaluation.
- Dense-only ranking: for the current Growth API rate-limit question the historical October 2025 release notes ranked
  first and the authoritative API rate limits section ranked fourth (within the top `FINAL_CONTEXT_K` of 6, so it was
  still supplied to the model, and the answer was correct). Relevance and source authority are not separated in Baseline (Adaptive: authority/version awareness, BM25, RRF, reranking).
- Evidence status labels are not always the best fit: some answers were classified `partial` where `answered` or
  `ambiguous` would be more appropriate. Status accuracy needs formal measurement before changing prompts.
- Out-of-scope questions still run retrieval and generation (the model abstains correctly, but it costs an embedding
  and a generation call). No relevance gate exists, and none is introduced without evaluation evidence; Adaptive RAG's
  evidence assessment is the planned place to handle it.

## Pending work
- Phase 4: BM25 over the same chunks, RRF, Pinecone managed reranking behind a replaceable function, source authority
  and version awareness, related-source expansion.
- Adaptive RAG: evidence assessment, conditional query rewriting, at most one retrieval retry; adaptive entry in
  `answer_question`.
- Guardrails phase: fuller prompt-injection testing, execution deadlines.
- Streamlit UI with session-state history and feedback; LangSmith tracing and run IDs.
- Golden evaluation dataset, evaluators, baseline-vs-adaptive comparison, evaluation and architecture notes.
- Phase 4 should use the smoke-test observations above (authority ranking, status labels, out-of-scope cost) as
  starting hypotheses and confirm them on the golden dataset before tuning anything.

## External services
- Per the project owner: OpenAI and Pinecone are configured and verified live. `CHAT_MODEL=gpt-5.4-mini`,
  `EMBEDDING_MODEL=text-embedding-3-small` (1536), Pinecone standard vector index `atlasflow-vectors`, namespace
  `atlasflow-v1`, holding 233 vectors (the full corpus). The earlier document-schema index `atlasflow-knowledge` was
  incompatible with the Vectors API and is no longer used. The assistant never read or modified the real `.env` and made
  no external call while implementing or testing; the live runs were performed by the owner.
- Pinecone reranking quota not used yet. LangSmith tracing disabled; no key or project configured.
- The tiktoken `cl100k_base` vocabulary is cached locally, initialized by the project owner.

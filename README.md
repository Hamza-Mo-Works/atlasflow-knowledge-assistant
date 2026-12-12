# AtlasFlow Grounded Knowledge Assistant

Evidence-grounded RAG assistant over the AtlasFlow knowledge base, with a
Baseline and an Adaptive configuration. **Status: Phases 1-3 complete
(configuration, ingestion, Baseline RAG). Adaptive RAG, Streamlit, LangSmith
tracing, feedback and evaluation are not implemented yet.**

## Setup (manual)

Requires Python 3.11.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env             # then fill in values manually
pytest
```

Notes:
- `atlasflow_knowledge_base/` and `Notes/` are git-ignored. Place the
  knowledge base at the project root (or set `KB_DIR`).
- API keys are only required when the relevant service is initialized;
  offline development and tests need none.
- External clients are created lazily on first use. Importing any module
  must not make network calls or download models.
- Reranking (Adaptive RAG, implemented in Phase 4) will use the standalone
  Pinecone Inference API (`bge-reranker-v2-m3`) after dense retrieval, BM25
  and Reciprocal Rank Fusion. No local model or PyTorch is required. The
  Pinecone Starter plan includes a limited monthly reranking allowance.
- If reranking fails or the quota is exhausted, the pipeline falls back to
  the RRF-ranked results, with the fallback logged and traced.
- Reranking will sit behind a small replaceable function so a local
  cross-encoder can be introduced later.
- Future improvement: a local Sentence Transformers cross-encoder for
  offline inference, reduced vendor dependency, greater model control and
  workloads exceeding the free reranking allowance.
- LangSmith tracing is off unless `LANGSMITH_TRACING=true` and a key is set.
- A reproducible dependency lock will be generated from a verified working
  environment after installation (not yet created).

## Ingestion (Phase 2, fully offline)

```powershell
python -m atlasflow.ingestion.pipeline            # validates the manifest, writes artifacts/
python -m atlasflow.ingestion.pipeline --tokenizer approx
```

- `config/document_manifest.json` is the hand-curated, version-controlled
  metadata manifest. It is validated against the knowledge base on every run
  (titles, explicit dates and explicit evidence quotes must match the
  documents; nothing marked `explicit` can be invented).
- Generated output goes to the git-ignored `artifacts/` directory:
  `chunks.jsonl` (shared later by Pinecone and BM25) and
  `ingestion_report.json`. Re-running produces byte-identical files.
- Chunk IDs are `<doc_id>:c<NNN>`; document IDs are filename stems.
- Tokenizer: the default `TOKENIZER=tiktoken` uses `cl100k_base` (the encoding
  of `text-embedding-3-small`) for exact token counts. Ingestion never
  downloads the vocabulary and never silently falls back to estimates: if it is
  not cached locally you get an error with instructions. Initialize it once
  while online:
  `python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"`
  (or point `TIKTOKEN_CACHE_DIR` at a directory that already contains it).
  `TOKENIZER=approx` is a rough character-based estimate for offline unit tests
  only; it is not a guaranteed upper bound on real token counts.
- Tokenizer and embedding model: `TOKENIZER_ENCODING` must match the
  embedding model's encoding (`cl100k_base` for all supported OpenAI embedding
  models); configuration validation rejects a mismatch. The cached vocabulary
  is verified against tiktoken's SHA-256; a missing, corrupt or unsupported
  vocabulary produces an actionable error, never an implicit download.
- Authority is topic-specific (`authoritative_for`). `historical` status flags
  documents whose statements may be superseded, but supersession is also
  topic-specific: only statements on topics a current authoritative source
  covers are overridden, other statements may remain valid, and historical
  documents stay retrievable.

### Known ingestion limitations

- Chunks produced by recursively splitting an oversized section inherit the
  parent section's source line range (`line_start`/`line_end`); per-part line
  ranges are not computed. (No section in the current corpus is split.)
- Chunk IDs use the chunk's ordinal in its document, so inserting or removing
  a section shifts the IDs of later chunks in that document. `content_hash`
  detects changed content.
- Stale vectors after re-ingestion are handled by the Phase 3 indexing
  pipeline (see "Safe reindexing" below).

## Indexing into Pinecone (Phase 3, run manually; makes paid OpenAI calls)

Prerequisites: `.env` has `OPENAI_API_KEY`, `PINECONE_API_KEY`,
`PINECONE_INDEX_NAME` and a non-empty `PINECONE_NAMESPACE`; a **standard vector
index** (dense, cosine, 1536 dimensions) already exists (this project never creates
or deletes an index); and `python -m atlasflow.ingestion.pipeline` has produced
`artifacts/`.

Create the index as a standard vector index, not one with a document schema:
a document-schema index is incompatible with the Vectors API this application
uses (upsert, query, list, fetch). The project's initial index was a document-schema
index and was incompatible; creating a standard vector index (`atlasflow-vectors`)
resolved it with no application code change.
Verified live: 233 chunks embedded and 233 vectors uploaded to namespace
`atlasflow-v1` in 11.172 s (0 failed, 0 stale; expected and observed count both 233).

```powershell
python -m atlasflow.indexing.pipeline --dry-run        # plan only: reads Pinecone, no embeddings, no writes
python -m atlasflow.indexing.pipeline                  # embed + upsert new or changed chunks
python -m atlasflow.indexing.pipeline --delete-stale   # additionally delete vectors no longer in the corpus
```

What a run does: validates `chunks.jsonl` (hash integrity, unique IDs, agreement
with `ingestion_report.json`), checks the index is ready and matches the
configured dimensions, metric and dense type, then embeds `embedding_text` with
`EMBEDDING_MODEL` (batches of `EMBEDDING_BATCH_SIZE`, default 64) and upserts
(batches of `UPSERT_BATCH_SIZE`, default 100) into the configured namespace.
Vector IDs are the deterministic chunk IDs. Metadata is flat (strings, numbers,
lists of strings; nulls and empty lists omitted) and keeps the original text,
embedding text, document/filename/section/line references, authority, status,
date, topics, related documents and `content_hash`.
It writes `artifacts/indexing_report.json` (actual counts, hashes, timings,
status; token counts there are local `token_count` sums, not API-reported
usage). Exit code: 0 success, 1 failure, 2 completed but stale vectors remain.

### Safe reindexing

1. Re-run ingestion if the knowledge base or manifest changed.
2. `--dry-run` shows how many chunks are unchanged, to upsert and stale.
3. Run without flags: unchanged chunks are skipped (no OpenAI call, no write), so
   re-running on an unchanged corpus is a no-op and never duplicates vectors.
   Changed chunks are overwritten in place (same ID).
4. Stale vectors (in the namespace, not in the corpus) are only REPORTED. After
   reviewing `stale_vector_ids`, re-run with `--delete-stale` to delete exactly
   those IDs. Deletion happens only after the new corpus is validated, every
   embedding checked and every upsert acknowledged. The code has no delete-all,
   filter-delete, namespace-delete or index-delete path, and only touches the
   configured namespace.
5. Changing `EMBEDDING_MODEL`/`EMBEDDING_DIMENSIONS` re-embeds everything (stored
   metadata differs); the index must have matching dimensions.

Partial failure: all embeddings are generated and validated before the first
write; upserting stops at the first failed batch and the report lists the
failed IDs and the number not attempted; nothing is deleted after any failure.
Re-running is safe and resumes (already-written vectors are skipped as unchanged).
Transient Pinecone errors are retried up to `API_MAX_RETRIES`.

Eventual consistency: after writing, the namespace vector count is polled for up
to about 30 seconds. If it has not converged the report says `count_verified:
false` (the writes were still acknowledged). A lagging `list` can also make an
immediate re-run re-upsert some vectors, which is harmless. Confirm later with `--dry-run`.

## Asking questions (Phase 3 Baseline RAG, manual; calls OpenAI and Pinecone)

```powershell
python -m atlasflow.cli retrieve "How long are audit logs retained?"          # dense retrieval only
python -m atlasflow.cli ask "How long are audit logs retained?"               # grounded answer + sources
python -m atlasflow.cli ask "How long are audit logs retained?" --debug       # + retrieved chunks, scores, claims, tokens, timings
```

From Python: `from atlasflow.rag.pipeline import answer_question` then
`answer_question(question, mode="baseline")` returns an `AnswerResult`
(`status`, `answer`, `claims`, `sources`, `limitations`, `error`, ...). Adaptive
mode raises `NotImplementedError` until a later phase.

Pipeline: input validation (type, empty, `MAX_QUERY_CHARS`) -> query embedding ->
Pinecone top `DENSE_TOP_K` (15) -> hits hydrated from the canonical local chunks
(a vector whose ID or `content_hash` no longer matches is excluded as stale) ->
top `FINAL_CONTEXT_K` (6) chunks as evidence -> one structured-output call to
`CHAT_MODEL` (the approved system prompt in `rag/prompts.py`; evidence and question
are delimited, untrusted user-turn content) -> deterministic citation validation
-> answer with sources built from canonical metadata (the model never writes
filenames, titles or line numbers).

- No evidence retrieved: abstains (`insufficient`) without calling the model.
- Failures (service errors, refusal, truncated/malformed/empty output, failed
  citation validation) return `status=None` and an `error`; no answer is invented
  and a failed-validation answer is withheld. Errors never include keys, raw
  provider messages or internal configuration.
- Similarity scores are raw cosine values, not confidence; there is no similarity
  threshold and historical documents are not filtered out.

### Known Phase 3 limitations

- Baseline context selection is plain top-K by similarity: it cannot recognize
  exceptions, conditions, conflicts or source authority. The evidence shown to the
  model includes title, file, section and lines only (no authority/status/date),
  by design, so the Adaptive configuration can be compared fairly.
- Citation validation is structural (IDs exist in the supplied evidence, claims are
  cited, no fabricated IDs in the text). It does not prove a chunk semantically
  supports its claim; faithfulness is measured in the evaluation phase.
- Input guardrails are basic; prompt-injection defenses are the system prompt plus
  delimiting/treating content as untrusted, and are not complete. Dedicated
  guardrails and adversarial tests come later.
- No overall request deadline: each OpenAI/Pinecone call has `REQUEST_TIMEOUT_S`
  (default 30) and bounded retries (`API_MAX_RETRIES`, default 2), so a failing call
  chain can take several minutes in the worst case. Raise `REQUEST_TIMEOUT_S` if a
  reasoning model times out.
- No conversation history yet (follow-ups arrive with the UI phase).
- Automated tests use fakes and mocked HTTP only. Live behaviour was verified
  manually by the project owner: a real `gpt-5.4-mini` structured-output call
  worked (first answer: current Growth API rate limit 180 requests/minute, 6.214 s,
  1,380 input and 91 output tokens; the historical October 2025 limit was correctly
  answered as 120 requests/minute).
- Observed in live smoke tests (not formal evaluation results): historical October
  2025 release notes ranked first for the current Growth API rate-limit question
  while the authoritative API rate limits section ranked fourth (the answer was
  still correct); some answers were labelled `partial` where `answered` or
  `ambiguous` fit better; out-of-scope questions still run retrieval and
  generation. These are left to the Adaptive configuration and formal evaluation.

## Configuration

All settings live in `src/atlasflow/config.py` (`Settings`) and are overridable
through environment variables; see `.env.example`. Phase 3 added
`EMBEDDING_BATCH_SIZE` (64), `UPSERT_BATCH_SIZE` (100), `ANSWER_MAX_OUTPUT_TOKENS`
(3000; reasoning models count hidden reasoning tokens against it) and
`API_MAX_RETRIES` (2). `PINECONE_NAMESPACE` is now required for indexing and
retrieval (the default namespace is never used). Only `max_completion_tokens` and
the structured-output schema are sent to the chat model (no `temperature`).

## Tests

```powershell
python -m pytest        # fully offline: fakes and mocked HTTP only; never reads .env
```

The test suite blocks non-loopback network access and ignores the real `.env`.

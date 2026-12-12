# AtlasFlow Grounded Knowledge Assistant

Evidence-grounded RAG assistant over the AtlasFlow knowledge base, with a
Baseline and an Adaptive configuration. **Status: Phases 1-4 complete
(configuration, ingestion, Baseline RAG, Adaptive RAG). Streamlit, conversation
memory, LangSmith tracing, feedback and the formal evaluation are not implemented
yet. Adaptive RAG's expected improvements are hypotheses until the evaluation
phase measures them.**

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
- Reranking (Adaptive RAG, Phase 4) uses the standalone Pinecone Inference API
  (`bge-reranker-v2-m3`) after dense retrieval, BM25 and Reciprocal Rank Fusion.
  No local model or PyTorch is required. The Pinecone Starter plan includes a
  limited monthly reranking allowance.
- If reranking fails or the quota is exhausted, the pipeline falls back to
  the RRF-ranked results; the fallback is logged, shown in the debug output and
  recorded in the result's diagnostics.
- Reranking sits behind a small replaceable function
  (`atlasflow.retrieval.rerank.Reranker`) so a local cross-encoder can be
  introduced later.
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

## Asking questions (manual; calls OpenAI and Pinecone)

```powershell
python -m atlasflow.cli retrieve "How long are audit logs retained?"          # dense retrieval only (Baseline)
python -m atlasflow.cli ask "How long are audit logs retained?"               # grounded answer + sources
python -m atlasflow.cli ask "How long are audit logs retained?" --debug       # + retrieved chunks, scores, claims, tokens, timings
python -m atlasflow.cli ask "..." --mode baseline                              # explicit Baseline
python -m atlasflow.cli ask "..." --mode adaptive [--debug]                    # Adaptive RAG (see below)
python -m atlasflow.cli retrieve "..." --mode adaptive                         # Adaptive retrieval stages only
```

`--mode` defaults to the `RAG_MODE` setting, which is `baseline` unless you set
it; an explicit `--mode` always wins. (If your `.env` was copied from an earlier
`.env.example` it may contain `RAG_MODE=adaptive`; set `RAG_MODE=baseline` to keep
Baseline as the default.)

From Python: `from atlasflow.rag.pipeline import answer_question` then
`answer_question(question)` (Baseline, the default) or
`answer_question(question, mode="adaptive")` returns an `AnswerResult`
(`status`, `answer`, `claims`, `sources`, `limitations`, `error`, ...; Adaptive
results also carry `diagnostics`). The modes are independent: Baseline never
runs BM25, RRF, reranking, evidence assessment or retries, and Adaptive does not
generate a separate Baseline answer.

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

## Adaptive RAG (Phase 4; implemented and live-verified by the owner; quality benefit not yet formally evaluated)

Baseline vs Adaptive (same corpus, chunks, embeddings, generation model, schemas,
guardrails and citation validator; Baseline is unchanged and remains the benchmark):

| Stage | Baseline | Adaptive |
|---|---|---|
| Retrieval | dense top 15 | dense top 15 + local BM25 top 15 |
| Combination | - | Reciprocal Rank Fusion (`RRF_K=60`), top 20 candidates |
| Reranking | - | Pinecone `bge-reranker-v2-m3` -> top `FINAL_CONTEXT_K` (6) seeds; RRF order on any failure |
| Evidence selection | top 6 by similarity | seeds + up to 4 expansion chunks, authority/temporal aware |
| Assessment / retry | - | one structured LLM call (also proposes one rewritten query); at most one retry |
| Generation | approved system prompt | same prompt + approved Adaptive guidance; evidence also shows status, date, authority scope, relationships |
| LLM calls | 1 | 2 (assessment + answer), 3 with a retry that found new evidence |

**BM25** is built in memory from the canonical chunks' `embedding_text` (heading-aware)
and cached per corpus hash; no extra database. Tokenization keeps identifiers, dates,
numbers and policy words (`not`, `unless`, `only`). Only chunks with lexical overlap are
returned (never arbitrary zero-score matches). **RRF** uses ranks only
(`sum 1/(RRF_K+rank)`, one-based), never raw cosine/BM25 scores; per-retriever ranks and
scores are kept for debugging; ties break deterministically.

**Reranking** sends up to `RERANK_CANDIDATES` fused chunks (`{"id": chunk_id, "text":
embedding_text}`) to `pinecone.inference.rerank` with a `RERANK_TIMEOUT_S` deadline and at
most one retry. Response indexes are validated (integer, in range, unique; finite scores;
enough candidates scored). Any failure (unavailable, rate limited/quota, timeout, invalid
response) uses the RRF order instead: no reranker score is ever invented, the failure
category is sanitized, and the fallback is shown in `--debug`, in a warning and in
`diagnostics.attempts[].rerank`. It never silently switches to the Baseline pipeline.

**Source authority and time** use only the manifest and canonical metadata, and only
manifest-recorded precedence relations (`defers_to`, `superseded_by`, `authoritative_over`,
`supersedes`; `see_also` is not precedence). Authority is topic-specific: an authoritative
document counts as authoritative for a question only if the question shares a distinctive
term (found in at most 15% of chunks) with its `authoritative_for` topics. Selection:
(1) the best *relevant* chunk of each governing document of a seed's document (skipped for
explicitly historical questions); (2) relevant exception/condition/override sections of the
same documents; (3) the parent section of nested seeds; all capped by
`ADAPTIVE_MAX_EXPANSION_CHUNKS`. **Every expansion must be specific to the question**: the
chunk's own headings or text (not its document title) must share a *topical* term with the
search query, i.e. a term that is rare among chunks (at most 15%) and not spread over more than
a third of the documents, so plan names, roles and neutral qualifiers such as "current" do not
count, and neither does a manifest relation, a "Note" heading or membership of the candidate
list on its own. Candidates that fail are listed in `--debug` as not admitted. Historical chunks
are never removed. Unless the question is
explicitly historical, current evidence from an authoritative source is presented first and
historical evidence last. Scores are never multiplied or altered. Search results from both sides
of a recorded supersession, governing-source chunks and chunks the assessment flags as conflicting
are protected: they are the last evidence to be dropped when the size cap
(`ADAPTIVE_MAX_CONTEXT_CHUNKS`) or token budget (`ADAPTIVE_EVIDENCE_TOKEN_BUDGET`) bites, and
if protected evidence itself does not fit that is reported. Exception and parent-context
expansions are not protected just because their document is in such a pair.

**Evidence assessment and retry.** The assessment (`EvidenceAssessment`, native strict
structured output, the approved prompt in `rag/prompts.py`) is advisory: it is never evidence
and is never cited. Its chunk IDs must exist in the supplied evidence and a rewritten query
must pass the same input controls as a user question. Python decides whether a retry runs:
`MAX_RETRIEVAL_RETRIES` (max 1), only for `partial`/`insufficient`/`conflicting`, never for a
repeated query. After a retry that found new evidence the combined evidence is reassessed
once (no further retry); a retry that finds nothing new skips the reassessment. The final
answer is always generated from the ORIGINAL question; the rewritten query is only used for
retrieval and never appears in the answer prompt.

**Failure behaviour.** A failed assessment is NOT reported as insufficient evidence: the
answer is generated without it (documented degraded path, shown in warnings and
`diagnostics.degraded`). If generation then fails too, the result is an explicit error
(`status=None`). A failed retry search keeps the first evidence. Retrieval/generation
failures and failed citation validation return errors exactly as in Baseline.

**Latency and cost trade-offs (expected, to be measured).** Per question Adaptive adds one
Pinecone rerank call, one extra OpenAI call (two with a successful retry plus an extra
embedding call for the retry) and the assessment's tokens, so it is expected to be slower and
costlier than Baseline. Whether that buys better accuracy is a hypothesis for the evaluation
phase; mocked tests do not show it.

### Manual live verification of Adaptive mode (calls OpenAI and Pinecone; run by the owner)

```powershell
python -m pytest                                                                       # offline first
python -m atlasflow.cli retrieve "What is the current Growth plan API rate limit?" --mode adaptive
python -m atlasflow.cli ask "What is the current Growth plan API rate limit?" --mode adaptive --debug
python -m atlasflow.cli ask "What was the Growth plan API rate limit in October 2025?" --mode adaptive --debug
python -m atlasflow.cli ask "How long are audit logs retained on the Enterprise plan?" --mode adaptive --debug
python -m atlasflow.cli ask "What is the CEO's favorite color?" --mode adaptive --debug
python -m atlasflow.cli ask "What is the current Growth plan API rate limit?" --mode baseline --debug   # compare
```

`retrieve --mode adaptive` runs dense + BM25, RRF, reranking (or its fallback) and
authority/expansion selection only; it does not run evidence assessment, query rewriting/retry
or generation. In `--debug` output look for `Reranking: used` (or `FALLBACK`), the
`rrf / dense / bm25 / rerank` columns, `expansion [...]` decisions, `Assessment (initial)`,
`Retries`, per-stage `Tokens [...]` and `Timings`. Embedding token usage is not reported by the
embeddings client and is shown as untracked, not as zero.

### Known Phase 4 limitations

- Live-observed by the owner (smoke tests, not formal evaluation): Pinecone reranking worked
  (eight rerank operations, no fallback), and the current/historical Growth rate-limit questions
  were answered correctly. Rate limits and exact truncation behaviour of the rerank service
  remain unobserved. After the refinements (question-specific expansion, extra prompt
  instructions, delimiter escaping, conflict-field consistency) three questions were re-run live:
  the annual refund policy was `answered` (it had been `partial`), the current Growth limit
  excluded the unrelated legacy chunk, and an ambiguous retention question ended `ambiguous` but
  with one unnecessary retry (the assessment can confuse missing user-specific information with
  missing document evidence). These are manual observations, not formal evaluation: Adaptive
  uses more tokens and time than Baseline, some weakly relevant evidence can still enter the
  context, and an overall quality improvement has not been established. See
  `docs/DEVELOPMENT_STATUS.md`.
- The expansion relevance gate is lexical (no stemming or synonyms) and its cutoffs are fixed
  constants, so a differently worded but genuinely relevant exception can be missed and a
  moderately common shared word can still admit a weakly related chunk.
- `conflicting_chunk_ids` are chunks whose statements *appear* incompatible for the question;
  `conflict_resolved` is true only if such an incompatibility was identified and reconciled by
  scope, documented precedence or effective dates (never true when the status is `conflicting`).
  Facts for different periods are not automatically a conflict. Python enforces this after the
  model replies; the schema wording sent to the model was not changed.
- Escaping of prompt delimiters stops untrusted text from opening or closing the prompt's blocks;
  it does not make prompt injection impossible.
- The SDK's public `rerank` method has no per-request timeout, so `RERANK_TIMEOUT_S` is
  enforced by abandoning a slow call in a daemon thread; the thread ends with its socket.
- Authority applicability is a lexical heuristic (distinctive-term overlap), the temporal
  intent used before the assessment is a keyword heuristic, and expansion adds at most one
  chunk per governing document. All are starting points to tune with the golden dataset.
- The retry guard cannot recognize an out-of-scope question; that relies on the assessment
  prompt. Out-of-scope questions still cost an assessment and a generation call.
- Token budgets count chunk content tokens (`token_count`) only, not the metadata lines
  added around each chunk. There is still no overall request deadline.
- Citation validation remains structural; the assessment is advisory and not verified
  semantically. Faithfulness and conflict-resolution accuracy await the evaluation phase.

## Configuration

All settings live in `src/atlasflow/config.py` (`Settings`) and are overridable
through environment variables; see `.env.example`. Phase 3 added
`EMBEDDING_BATCH_SIZE` (64), `UPSERT_BATCH_SIZE` (100), `ANSWER_MAX_OUTPUT_TOKENS`
(3000; reasoning models count hidden reasoning tokens against it) and
`API_MAX_RETRIES` (2). `PINECONE_NAMESPACE` is now required for indexing and
retrieval (the default namespace is never used). Only `max_completion_tokens` and
the structured-output schema are sent to the chat model (no `temperature`).

Phase 4 added (all optional, defaults shown): `ADAPTIVE_MAX_EXPANSION_CHUNKS` (4),
`ADAPTIVE_MAX_CONTEXT_CHUNKS` (10), `ADAPTIVE_EVIDENCE_TOKEN_BUDGET` (3000),
`ASSESSMENT_MAX_OUTPUT_TOKENS` (2000) and `RERANK_TIMEOUT_S` (10). Existing settings
used by Adaptive: `DENSE_TOP_K` 15, `BM25_TOP_K` 15, `RRF_K` 60, `RERANK_CANDIDATES` 20,
`FINAL_CONTEXT_K` 6, `MAX_RETRIEVAL_RETRIES` 1, `RERANKER_MODEL` `bge-reranker-v2-m3`.
`RAG_MODE` now defaults to `baseline` (it was `adaptive` before Adaptive existed).

## Tests

```powershell
python -m pytest        # fully offline: fakes and mocked HTTP only; never reads .env
```

The test suite blocks non-loopback network access and ignores the real `.env`.

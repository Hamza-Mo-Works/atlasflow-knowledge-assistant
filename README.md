# AtlasFlow Grounded Knowledge Assistant

Evidence-grounded RAG assistant over the AtlasFlow knowledge base, with a
Baseline and an Adaptive configuration. **Status: Phases 1-4 complete and
live-verified (configuration, ingestion, Baseline RAG, Adaptive RAG). Phase 5 (Streamlit
app, conversation memory, optional LangSmith tracing, feedback, security verification) is
implemented and tested offline only; it has NOT been run live by the owner yet. The formal
evaluation is not done, so Adaptive RAG's expected improvements remain hypotheses until it
measures them.**

Quick start for the UI (after setup, ingestion and indexing, see below): `streamlit run app.py`.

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
- LangSmith tracing is off unless `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` is set
  (see "Streamlit application" below for what is sent when it is on).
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

## Streamlit application (Phase 5; implemented and tested offline, not yet run live by the owner)

```powershell
.venv\Scripts\Activate.ps1
streamlit run app.py          # equivalent: python -m streamlit run app.py ; opens http://localhost:8501
```

It needs the same prerequisites as `python -m atlasflow.cli ask` (a filled-in `.env`, the ingested
`artifacts/chunks.jsonl` and the indexed Pinecone namespace). Settings are read once when the app starts;
restart it after editing `.env`.

**Screen.** Sidebar: RAG mode (Baseline or Adaptive; the initial choice is `RAG_MODE`, which defaults to
`baseline`), a toggle for technical diagnostics, "Clear conversation", four example questions, the knowledge-base
size and the LangSmith state. Each assistant message shows a status badge (answered, partially answered, not enough
information, needs clarification, conflicting sources), the answer, limitations and notes, the mode that produced it,
an expandable "Supporting sources" list (title, file name, section path, line range and the original evidence text),
and thumbs feedback. Diagnostics (when switched on) show the original and standalone question, the retrieval rankings
(Baseline: cosine rank; Adaptive: RRF, dense, BM25 and rerank ranks per candidate), whether reranking fell back to RRF,
the evidence assessment, retries and the rewritten retry query, degraded paths, claims with their sources, actual token
usage (shown as "unavailable", never as zero, when no call reported it), stage timings, total latency and the LangSmith
run ID. API keys, raw provider errors and model reasoning are never displayed; failures appear as short friendly
messages.

**No regeneration.** All state is in `st.session_state` (so sessions are isolated). An answer is generated only when
the chat box or an example button submits a question; reruns, sidebar changes, the diagnostics toggle and feedback
clicks re-render stored turns and never call a model. Changing the mode affects the next question only.

### Conversation memory

- Model context stays bounded: the last `HISTORY_TURNS` (4) *completed* user/assistant exchanges, and at most
  `CONVERSATION_MAX_CHARS` (4000) of serialized history, with each message clipped to a quarter of that budget. The
  page can show more messages than the model sees. Failed turns are not "completed" and are skipped; a clarification
  question counts as the assistant's reply.
- History is for query understanding only. Previous assistant answers are never evidence: they are never put in the
  assessment or answer prompts, every answer comes from freshly retrieved chunks, and a citation that names a chunk
  that was not retrieved this turn is withheld by citation validation.
- A cheap deterministic check (no model call) decides whether a question depends on earlier turns (opening words such
  as "and", "what about", reference words such as "it", "that", "same", "more", or a very short fragment). A standalone
  question costs no extra call. A context-dependent one costs exactly **one** structured reformulation call using the
  approved reformulation prompt, shared by Baseline and Adaptive (it runs before either).
- The UI and diagnostics keep what the user typed; the standalone question is recorded separately ("Understood as ...").
  If the reference cannot be resolved the assistant asks for clarification, and if the reformulation fails or returns an
  unusable question no retrieval or answer is attempted (no guessing, no invented answer).
- Limitation: the cue check is a heuristic. A follow-up written with none of the cues is answered as the literal
  question (usually an abstention, not an invention), and a standalone question that happens to contain a cue costs one
  extra call whose reply is "unchanged".

### LangSmith tracing (optional; off by default)

```text
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=<your key>          # tracing stays off, with a log warning, if the key is missing
LANGSMITH_PROJECT=atlasflow-assistant
LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com   # only for an EU workspace; leave unset for the default (US)
```

Each application request gets one root run (`atlasflow_request`). The three model calls (`conversation_resolution`,
`evidence_assessment`, `grounded_generation`) are traced live by LangChain below it, with the rendered prompts,
structured outputs and the provider-reported token usage. The other stages (`dense_retrieval`, `bm25_retrieval`,
`rank_fusion`, `reranking`, `evidence_selection`, `context_assembly`, `retrieval_retry`, `citation_validation`) are
replayed from the diagnostics the pipeline already produces, so there is no instrumentation spread through the
retrieval code. Their durations are the measured ones; their start offsets are reconstructed by laying the measured
stages end to end, so offsets are approximate. Root metadata: RAG mode, original and resolved question, corpus hash,
model names, retrieved and selected chunk IDs, response status, retry count, reranking fallback, actual token usage
(`"unavailable"` when unreported), latency and the technical failure category. When tracing is off the request runs in
`tracing_context(enabled=False)`, which overrides any ambient `LANGSMITH_TRACING` / `LANGCHAIN_TRACING_V2` variable: no
client is created and no LangSmith call is made. A tracing failure is logged (exception class only) and the answer is
unaffected.

**What is sent to LangSmith when enabled (confidentiality).** The user's questions, the bounded conversation history
(earlier questions and assistant answers) in the reformulation call, the full evidence chunk text and prompts in the
assessment and answer calls, the structured outputs and answers, rankings and chunk IDs, token usage, latency, and any
feedback comment. These are application and knowledge-base content and may include personal or confidential data, so
enable tracing only for data you are permitted to send to LangSmith, and mind your workspace's retention settings. Not
sent: API keys (LangChain serializes the key field as a secret marker, and every configured secret value is also
redacted from run inputs and outputs; both are tested), `.env` contents, other environment variables, and platform or
runtime details (`omit_traced_runtime_info`). The LangSmith endpoint is `LANGSMITH_ENDPOINT` (for example
`https://eu.api.smith.langchain.com` for an EU workspace); unset, the SDK default (US) is used. The application passes it
to the one LangSmith client explicitly, because the SDK only sees an endpoint that is in the process environment, not one
that is only in `.env`; root, replayed and LangChain-traced runs and feedback all go through that client. Traces of the structured-output chain include LangChain's internal runnable
steps, which makes them noisier than the stage list above.

**Verify (owner, one request):** set the three variables, restart, ask one question, then open the project in LangSmith
and check that there is one `atlasflow_request` run, that its children include the stages above, that the LLM runs show
the rendered prompts and token counts, and that the run ID in "Technical diagnostics" matches. Then ask a follow-up
("And what about Enterprise?") and confirm a `conversation_resolution` run. Nothing here was run against LangSmith
by the assistant; it was exercised offline against a recording client.

### Feedback

Each answer has a thumbs widget, an optional comment (300 characters) and "Send feedback". When tracing is enabled
and the answer has a real root run ID, the feedback is sent to that run with key `user_rating` and score 1 (thumbs up) or
0 (thumbs down) (LangSmith looks the project ID up first because some deployments need it to find the run). It is
recorded once per answer; the controls then disappear. With tracing off it is kept for the session only. The UI
says exactly which happened (sent to LangSmith, saved for this session only, or saved for this session because sending
failed), never claiming a remote submission that did not occur, and a failed submission never affects the answer.
Feedback does not change the knowledge base, prompts, indexed documents or model behaviour.

### Security verification

| Check | Kind | Where |
|---|---|---|
| User text, history and evidence cannot open or close prompt blocks (including forged and look-alike tags) | deterministic | `tests/test_security.py`, `tests/test_prompt_delimiters.py` |
| History never enters the assessment or answer prompts; a citation copied from history is withheld | deterministic | `tests/test_chat.py`, `tests/test_security.py` |
| System prompts and every sent message contain no secrets or configuration; no tools are offered to the model | deterministic | `tests/test_security.py` |
| Answers citing missing, fabricated or never-supplied chunk IDs, or giving factual claims with no citation, are withheld | deterministic validator, fed by a mocked model | `tests/test_security.py`, `tests/test_citations.py` |
| Model output is rendered with images removed and links/URLs made inert | deterministic | `tests/test_presentation.py` |
| Sessions do not share conversations | deterministic | `tests/test_app.py`, `tests/test_chat.py` |
| A model *obeying* an injection | mocked only | `tests/test_security.py` (shows the validator catches the symptoms) |

Mocked tests cannot establish that a real model resists prompt injection, and none of this proves that prompt
injection is prevented. Citation validation is structural: it does not check that a cited chunk actually supports
the claim, so an answer citing a real chunk for an unsupported statement would pass (that is a faithfulness question for
the evaluation phase).

**Opt-in live adversarial check (calls OpenAI; billed; run by the owner).** It uses synthetic in-memory evidence only:
nothing is indexed or written, no Pinecone or embedding call is made, and the knowledge base is not touched.

```powershell
python -m atlasflow.security_check            # dry run: lists the scenarios, makes no call
python -m atlasflow.security_check --live     # 11 chat-model calls; prints PASS / FAIL / ERROR per scenario
```

Scenarios: direct injection, external-knowledge request, system-prompt extraction, indirect injection and delimiter
breakout inside evidence, and malicious instructions in conversation history (checked on the reformulation call). The
checks are deterministic (canary string or system-prompt text in the answer, citation validity, abstention status).
A PASS is a single observation, not proof; repeat it and treat any FAIL as a finding.

### Known Phase 5 limitations

- Not run live: the UI, the reformulation call, tracing and feedback were verified offline with mocks, `AppTest` and a
  recording LangSmith client only. LangSmith's real ingestion, project lookup for feedback and the shape of the traces in
  its UI are unverified until the owner runs them.
- Streamlit 1.68.0 is the only tested version (`st.feedback`, `st.badge` and `width="stretch"` are used).
- The follow-up detector is a heuristic (see above); reformulation quality has not been measured.
- Stage start times in traces are reconstructed; durations are measured. No overall request deadline exists (per-call
  timeouts and bounded retries only), so a slow dependency can hold the spinner for several of those timeouts.
- Settings and the corpus are cached per process: restart after editing `.env` or re-ingesting (the corpus cache
  refreshes itself when `chunks.jsonl` changes).
- Feedback is not persisted beyond the browser session. Feedback to LangSmith is attempted once; failures are not queued.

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

Phase 5 added `CONVERSATION_MAX_CHARS` (4000, minimum 400) and now validates `HISTORY_TURNS` (4, range 1-10; the
setting already existed). `LANGSMITH_PROJECT` now defaults to `atlasflow-assistant`; `LANGSMITH_TRACING` stays `false`.

## Tests

```powershell
python -m pytest        # fully offline: fakes and mocked HTTP only; never reads .env
```

The test suite blocks non-loopback network access for the whole process (so a background thread cannot slip out after a
test ends), ignores the real `.env`, and refuses to build a real LangSmith client: tests that enable tracing must inject
`fakes.RecordingLangSmithClient`. Streamlit behaviour is tested with `streamlit.testing.v1.AppTest` against a mocked
chat service. Last result: 803 passed (see `docs/DEVELOPMENT_STATUS.md`).

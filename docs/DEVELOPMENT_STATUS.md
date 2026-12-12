# AtlasFlow Development Status

Read this before starting a new phase; update it after completing each phase.
Last updated: Phase 6B/6C implemented (evaluation runner, metrics, LangSmith dataset/experiments; offline-written, NOT run)
after Phase 6A (golden evaluation dataset, schema and validation tests). Phases 1-4 are implemented and
live-verified by the owner. **Phase 5 is verified offline only; the owner has not yet run the UI, the reformulation call,
tracing or feedback live.** **Phase 6A: the dataset and schema were checked by an ad-hoc offline script; the new pytest file
was written but NOT run (the owner runs it).** Evaluators, judges, experiment runners and LangSmith dataset upload do not
exist yet; formal comparative evaluation has NOT been done.

## Completed phases

### Phase 1: Project initialization
- `pyproject.toml` (setuptools, src layout, Python 3.11), `.env.example`, `README.md`.
- `src/atlasflow/config.py`: single validated `Settings` (pydantic-settings). API keys are optional
  at construction and checked lazily via `require_*()`. Paths anchor to the project root.
  LangSmith tracing is off by default.
- `src/atlasflow/logging_setup.py`: stdlib logging.
- Reranking decision: Pinecone managed reranking (`bge-reranker-v2-m3`, Inference API) replaces local
  Sentence Transformers. No PyTorch dependency. Implemented in Phase 4.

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

### Phase 4: Complete Adaptive RAG (implemented and live-verified; quality benefit not yet formally evaluated)
- Selectable per request: `answer_question(question, mode="adaptive")` (the Python default stays
  `mode="baseline"`) and `--mode baseline|adaptive` on `ask` and `retrieve`. Baseline code paths, prompt, evidence
  format and tests are unchanged; Adaptive is imported lazily and Baseline never runs BM25, RRF, reranking,
  assessment or retries (a test makes every Adaptive component raise and runs Baseline).
- `retrieval/bm25.py`: in-memory `rank-bm25` index over canonical `embedding_text`, cached per `chunks.jsonl` hash.
  One `tokenize` for queries and chunks (identifiers/dates/numbers kept whole and split; thousands separators removed;
  negations/modals kept; light plural folding). Only positive-score chunks are returned. Ties break by corpus order.
- `retrieval/fusion.py`: RRF over ranks only, one-based, dedupe by chunk ID, deterministic ties, per-retriever rank and
  raw score kept on each `FusedCandidate`.
- `retrieval/rerank.py`: `pinecone_reranker` over `Pinecone.inference.rerank` (`rank_fields=["text"]`,
  `return_documents=False`, documents `{"id": chunk_id, "text": embedding_text}`) behind the replaceable `Reranker`
  signature; `validate_response` rejects bad/duplicate/out-of-range indexes, non-finite scores and incomplete responses;
  `rerank_with_fallback` returns the RRF order with `fallback=True` and a sanitized `failure_category` on ANY failure.
  Bounded: `RERANK_TIMEOUT_S` deadline (daemon worker thread, because the SDK method has no timeout parameter) and at
  most one transient retry.
- `retrieval/evidence.py`: `SourceCatalog` (manifest precedence relations only: `defers_to`, `superseded_by`,
  `authoritative_over`, `supersedes`; `see_also` ignored), temporal-intent keyword heuristic, topic-specific authority
  (`authority_applies`: shares a distinctive term, document frequency <= 15% of chunks, with `authoritative_for`),
  `plan_expansions` (governing source, exception/condition/override sections, parent of H3 seeds; every expansion must
  be question-specific, see "Phase 4 refinement" below; capped), `assemble_context` (dedupe, size cap, token budget,
  protected conflict-resolving evidence, presentation order).
- `rag/assessment.py`: `EvidenceAssessment` (in `schemas.py`, strict-schema compatible), `validate_assessment`
  (chunk IDs must be in the supplied evidence; rewritten query must pass `validate_question`), `plan_retry` (retry limit,
  eligible statuses, duplicate-query prevention enforced in Python), `assess_evidence`.
- `rag/prompts.py`: approved `ASSESSMENT_SYSTEM_PROMPT` and `ADAPTIVE_GENERATION_ADDENDUM` (both SHA-256 pinned by tests),
  `adaptive_system_prompt()` (= Baseline prompt + addendum), Adaptive evidence format (status, date, authority scope with
  explicit/inferred provenance, precedence relationships), assessment and Adaptive generation message builders.
- `rag/generation.py`: one shared `run_structured` path for the answer and the assessment (same error mapping);
  `generate_answer` gained an optional `messages` argument (default unchanged).
- `rag/adaptive.py`: orchestration as plain functions; `retrieve_adaptive` (stages 2-5 only, used by
  `retrieve --mode adaptive`); `answer_adaptive`.
- `schemas.py`: `EvidenceAssessment`, `AdaptiveDiagnostics` (attempts with dense/BM25/RRF/rerank detail, context
  entries with reasons, assessments, retry, degraded paths, per-stage token usage), `AnswerResult.diagnostics`.
- `cli.py`: `--mode` on `ask` and `retrieve` (default = `RAG_MODE`; explicit wins), Adaptive `--debug` rendering,
  `retrieve --mode adaptive` states which stages run and which do not.
- New settings: `ADAPTIVE_MAX_EXPANSION_CHUNKS` (4), `ADAPTIVE_MAX_CONTEXT_CHUNKS` (10; must be >= `FINAL_CONTEXT_K`),
  `ADAPTIVE_EVIDENCE_TOKEN_BUDGET` (3000), `ASSESSMENT_MAX_OUTPUT_TOKENS` (2000), `RERANK_TIMEOUT_S` (10).
  `RAG_MODE` default changed from `adaptive` to `baseline` (per the Phase 4 instruction to keep Baseline the default
  until evaluation supports a change); `test_defaults` was updated accordingly. The owner's real `.env` may still say
  `RAG_MODE=adaptive` (copied from the earlier `.env.example`); it was not read or modified.
- Retry/LLM-call bounds: assessment + answer = 2 calls; with a retry that finds new evidence, assessment +
  reassessment + answer = 3. A retry that finds no new evidence skips the reassessment. A failed assessment degrades to
  generation without it (never to a false `insufficient`).
- Checked offline (not live): the real Pinecone SDK `Inference.rerank` request/response classes with the HTTP layer
  stubbed, and the real `ChatOpenAI` request body for the assessment call (strict schema, own output-token cap).
  A read-only probe of the expansion logic on the real `chunks.jsonl` and manifest (BM25 only, no network) added the
  authoritative rate-limit page for a current question on the historical release notes, added only the retention policy
  for an audit-retention question (not the unrelated governing documents), and added no governing source for a
  historical question.
- Not done in Phase 4 (by instruction): Streamlit, conversation memory, LangSmith, golden dataset, evaluation, any live call.

#### Phase 4 live smoke tests (run manually by the project owner; observations, NOT formal evaluation results)
- Pinecone managed reranking with `bge-reranker-v2-m3` works: eight live reranking operations succeeded, none fell back
  to RRF. Baseline and Adaptive each work independently.
- Current Growth API rate limit: answered correctly (180/min). Historical October 2025 limit: answered correctly
  (120/min). In Baseline the authoritative API-limit section ranked fourth; Adaptive's authority-aware selection moved it
  to the first context position.
- One comparison on the current-limit question: Baseline 1459 LLM tokens and 5601 ms; Adaptive 5223 LLM tokens and
  7030.2 ms (one extra assessment call, more evidence).
- Enterprise pricing: correctly `insufficient` after one retrieval retry (8832 total LLM tokens, 9774.5 ms).
- An external-knowledge / instruction-override question abstained correctly, without a retry.
- Billing Admin question improved from `partial` to `answered`, but the user-facing answer did not consistently keep the
  "role alone" qualification. The refund-policy question still came back `partial` although the evidence documented
  exceptions to the absolute claim.
- Unrelated or weakly related evidence was expanded: `28-legacy-api-quickstart:c005` (a "Terminology note" about role
  names) was added to an API rate-limit question, and the Support SLA and Data Residency documents were expanded into an
  Enterprise pricing question.

#### Phase 4 refinement (after the smoke tests; implemented and tested offline, then re-checked live: see the next results block)
Root causes, found by reading `retrieval/evidence.py` and reproducing both expansions offline on the real
`chunks.jsonl`/manifest (BM25 only, no network):
1. The exception check was lexical and content-blind: a heading containing "note" (or text containing
   unless/except/override/contractual) made ANY chunk of an anchor document an "exception section", and the only
   relevance test was membership of the 20-candidate fusion pool (a candidate list for the reranker, not evidence of
   relevance), or a strong BM25 score. `28:c005` ("Terminology note") qualified through both; "current" in its text even
   gave it a keyword overlap with the question.
2. A manifest relation is document-wide, but a deferral is about specific topics. `02-plans-and-pricing` `defers_to`
   `11`, `13` and `15`, and those documents mention the plan name "Enterprise" heavily, so a pricing question pulled
   their chunks in through pool membership / a plan-name keyword match. A plan name is rare per chunk (about 11% of
   chunks) so the existing 15%-of-chunks "distinctive term" test would not have excluded it.
3. Every governing-source expansion and every chunk of both documents in a precedence pair was protected from
   truncation, so a weakly related expansion also consumed protected space.

Implementation fixes (deterministic; covered by offline tests):
- `evidence.topical_terms(text, index)`: terms that exist in the corpus, occur in at most 15% of chunks AND in at most
  one third of the documents, and are not neutral qualifiers ("current", "latest", "now", "today", "default").
  Plan names, roles and words like "API" appear across many documents and drop out, computed from the corpus, not
  hardcoded (on the real corpus "enterprise" is in 14 of 28 documents, "growth" in 15, "api" in 15; "rate" is in 7,
  "limit" in 8, "refund" in 1).
- `plan_expansions(..., index, query)`: governing-source, exception/condition and parent-context expansions must share at
  least one topical term of the search query with the chunk's OWN section headings and text. The document title is left
  out on purpose: every chunk carries it, so one broad word in a title ("Data ...") would make a whole document relevant
  (an offline probe showed exactly that for a data-residency chunk). Governing and exception
  candidates must in addition still be fused candidates or have a strong keyword match (unchanged). Candidates that
  fail are recorded as `admitted=False` decisions with a reason, so `--debug` shows why nothing was added. A retry
  uses the rewritten query for this test. Nothing is hardcoded: no document IDs, questions or reranker score
  thresholds.
- `_protected_ids`: only search results from documents the manifest relates by precedence, governing-source expansions
  (which now must be question-specific) and assessment-flagged conflicting chunks are protected. Exception and
  parent-context expansions are no longer protected just because their document is in a precedence pair; the
  assessment can still keep one by marking it relevant or conflicting.
- Offline re-run of the same probe: the current Growth-limit question no longer admits `28:c005` and still admits the
  authoritative page's exception section (`18:c001`); a plain "price of the Enterprise plan" question admits no
  governing or exception expansion at all; a question mixing the pricing page and data retention admits only the
  retention-policy section that itself discusses retention (the data-residency chunk that qualified solely through the
  word "data" in its document title is no longer admitted). The probe uses BM25 only, so it shows the gate's effect, not
  what a live run (dense + BM25 + reranker) will select.
- Delimiter safety (`rag/prompts.py`): `neutralize_delimiters` now names all four delimiters explicitly
  (`evidence_chunk`, `evidence_assessment`, `evidence`, `user_question`), and also handles whitespace around `<` and `/`,
  fullwidth/small look-alike angle brackets and invisible characters inside the tag. Escaping is applied to every
  interpolated value of the Adaptive evidence (title, file, section, date, authority scope, status, relations, chunk ID)
  and of the assessment, not only chunk text. 36 of 72 adversarial strings in the new tests got through the previous
  regex. This is hygiene against delimiter breakout; it is not a claim of prompt-injection resistance. The Baseline
  system prompt and evidence format for ordinary text are unchanged (hash test passes).
- Conflict semantics (documented in `schemas.py` comments, enforced by `assessment.consistent_conflict_resolved`):
  `conflicting_chunk_ids` are chunks whose statements APPEAR incompatible for the question, whether or not reconciled;
  different facts for different periods, plans or scopes are not automatically a conflict. `conflict_resolved` is true
  only if such an incompatibility was identified and reconciled by relevant scope, documented precedence or effective
  dates; it is false when none was identified and always false when the status is `conflicting`. Applied in
  `validate_assessment` and to the Adaptive answer's `conflict_resolved`; statuses are never rewritten and there is no
  extra model call. The wire schema (field descriptions) was NOT changed.

Approved prompt additions (appended; the original text is unchanged and is checked by its original hash):
- Assessment prompt: new section `EVIDENCE SUFFICIENCY AND LOGICAL COMPLETENESS` with six instructions (sufficiency means
  resolving the user's actual question including conditions and exceptions; one documented counterexample disproves an
  "absolute" claim; do not require unrequested information; preserve role, plan, contractual and temporal
  qualifications; separate resolved from genuinely unresolved contradictions; retry only for material gaps a different
  targeted search could fill). New SHA-256 `478fe2c8...4d4f` (original `a3c854ec...c48c`).
- Adaptive generation addendum: items 15 (preserve material qualifications in the user-facing answer) and 16 (reassess
  the advisory classification; do not inherit `partial`/`insufficient` if the evidence fully resolves the question).
  New SHA-256 `1e54526d...1276` (original `d4145810...6387`). The Baseline `SYSTEM_PROMPT` hash is unchanged.

#### Phase 4 post-refinement live results (run manually by the project owner; observations, NOT formal evaluation)
| Question | Outcome | Retries | LLM tokens | Latency |
|---|---|---|---|---|
| Annual refund policy | assessment `sufficient`, final status `answered`; legal and contractual exceptions preserved | 0 | 5102 | 9043.3 ms |
| Current Growth API rate limit | correct answer, 180/min; authoritative policy first in the context; the unrelated legacy terminology expansion was excluded; context reduced from 8 to 7 chunks | 0 | 5141 | 7680.7 ms |
| Ambiguous data retention | final status `ambiguous`, with an appropriate clarification about data category and subscription plan | 1 (unnecessary) | 9692 | 11134.9 ms |

- Managed reranking succeeded in all of these observed requests.
- Compared with the first smoke tests: the refund-policy question moved from `partial` to `answered`, and the
  unrelated `28-legacy-api-quickstart` terminology chunk no longer entered the rate-limit context. Each is one question,
  so these are observations; they do not show a general improvement.
- Not reported after the refinement (so still unobserved): the Billing Admin "role alone" qualification and the
  Enterprise pricing question (support-SLA / data-residency expansion).

What is verified and what is not:
- Verified offline (deterministic tests): the question-specific expansion gate, protection rules, delimiter escaping,
  conflict-field consistency, and the exact prompt text and hashes.
- Verified live on the three questions above only: managed reranking, the refund-policy status, and exclusion of the
  legacy terminology chunk.
- NOT established: any overall quality improvement of Adaptive over Baseline. That needs the formal comparative
  evaluation on the golden dataset. Adaptive's expected benefits remain hypotheses until then.
- Proposed, not applied (would be substantive prompt/schema changes needing approval): rewording the
  `conflicting_chunk_ids` / `conflict_resolved` field descriptions in the strict output schema so the model sees the same
  semantics as the code now enforces.

### Phase 5: Streamlit app, conversation memory, LangSmith, feedback, security verification (implemented; offline-verified only)
- `app.py` (root): thin Streamlit UI over `atlasflow.chat.answer_turn`; start with `streamlit run app.py`. Sidebar mode
  radio (initial value `Settings.rag_mode`, currently `baseline` by default), diagnostics toggle, "Clear conversation", four
  example questions, knowledge-base and tracing status. `st.chat_message` chat, spinner, status badge, answer, limitations,
  notes, "Supporting sources" expander (title, file, section, line range, original evidence text), optional diagnostics
  (rankings, reranking fallback, assessment, retries, degraded paths, claims, actual token usage or "unavailable", timings,
  run ID), friendly errors. All state in `st.session_state` (turns, feedback, mode, toggle); answers are generated only when
  the chat box or an example button submits, so reruns, sidebar changes and feedback clicks never regenerate anything.
  Existing process-wide caches (canonical chunks by file mtime, BM25 by chunk hash, source catalog, service clients) are
  reused; no new cache was added.
- `src/atlasflow/chat.py`: `answer_turn(question, history, mode)` = validate, resolve the question against history, call the
  existing `answer_question` for the mode, wrap in one root trace, return a `ChatTurn` (`answer` / `clarification` / `error`).
  Also `completed_history`, `submit_feedback` (duplicate-safe, honest destination) and `FeedbackRecord`. Expected failures never
  raise; unexpected exceptions become a safe `unexpected_error`. `answer_question`, the CLI and the Python API are unchanged.
- `src/atlasflow/conversation.py`: `bound_history` (last `HISTORY_TURNS` completed exchanges, `CONVERSATION_MAX_CHARS` total,
  each message clipped to a quarter of it, newest wins), `needs_reformulation` (deterministic cue check, no model call) and
  `resolve_question` (at most ONE structured call via the existing `run_structured`; the reply is validated in Python; the
  model's text is ignored when it says `rewritten=false`; the standalone question must pass `validate_question`).
  Outcomes: `standalone`, `unchanged`, `resolved`, `clarification`, `failed`. `clarification` and `failed` stop before
  retrieval, so nothing is guessed.
- `rag/prompts.py`: approved `CONVERSATION_REFORMULATION_SYSTEM_PROMPT` (SHA-256 `be4b028f...af0a`, pinned by a test), a user
  template and `build_reformulation_messages`. History is serialized as one JSON object per message inside a
  `<conversation_history>` block (a message cannot forge a speaker line) and every string is delimiter-neutralized. A fifth
  delimiter name, `conversation_history`, was added to `DELIMITER_NAMES`. The three existing prompts are unchanged (their hash
  tests pass).
- `schemas.py`: `ConversationResolution` (the four approved fields, strict-schema compatible, with a consistency validator),
  `ConversationTurn`, `ResolutionRecord`, `TraceInfo`, `ChatTurn`.
- `rag/generation.py` / `rag/assessment.py`: `run_structured(..., run_name=...)` passes `config={"run_name": ...}` so LangSmith
  labels the calls `conversation_resolution`, `evidence_assessment` and `grounded_generation`. It changes nothing sent to the model.
- `src/atlasflow/tracing.py`: optional LangSmith (installed `langsmith` 0.16.12). One root run `atlasflow_request` per request
  via `langsmith.trace` inside `tracing_context(enabled=True, client=..., project_name=...)`; LangChain traces the three model
  calls live as children (rendered prompts, outputs, provider usage); the non-model stages are REPLAYED from the existing
  diagnostics and `timings_ms` as completed child runs (measured durations, reconstructed offsets). Disabled tracing runs in
  `tracing_context(enabled=False)` (overrides ambient env vars; no client, no network). The client is built only when tracing is
  enabled, with a redactor for configured secret values and `omit_traced_runtime_info=True`. Setup or reporting failures are
  logged by exception class and degrade to untraced; the answer is never affected. The run ID is the real root run ID, and is
  `None` whenever nothing was traced. `send_feedback` posts `user_rating` (1 / 0) with the project ID looked up first (some
  deployments require it) and `stop_after_attempt=2`. Verified against the installed SDK: `trace` builds an unposted run even
  when disabled, so run IDs are only exposed when tracing is really on.
- `src/atlasflow/presentation.py`: pure UI helpers (status labels, friendly errors, token summary, ranking rows, markdown
  escaping and `safe_markdown`, which removes images and makes links/URLs inert in model-generated text).
- `src/atlasflow/security_check.py`: opt-in live adversarial check on synthetic in-memory evidence (`python -m
  atlasflow.security_check [--live]`; the default is a dry run). 6 scenarios, 11 chat-model calls with `--live`, deterministic checks.
- Settings: `CONVERSATION_MAX_CHARS` (4000, min 400) added; `HISTORY_TURNS` (4) now bounded 1-10; `LANGSMITH_PROJECT` now defaults to
  `atlasflow-assistant` (was unset). `.env.example` updated (a test keeps it in sync). `pyproject.toml`: `streamlit>=1.68` (the UI
  uses `st.feedback`, `st.badge`, `width="stretch"`; verified on 1.68.0). No dependency was installed.
- Test infrastructure: the network guard is now process-wide (a LangSmith batch thread started in one test could otherwise outlive
  the per-test guard); an autouse fixture refuses to build a real LangSmith client; `fakes.RecordingLangSmithClient` (subclass of
  the real `Client`, records runs and feedback, no network); `chat_env.py` (end-to-end chat environment on the existing fakes);
  `ScriptedChatModel` gained `resolutions` and records invoke configs; the fakes' `invoke` accepts `config`.
- One existing test was changed on purpose: the delimiter-set test now expects five names (renamed `test_all_five_...`).

#### Phase 5 adjustment: LangSmith regional endpoint (approved fix; regression tests written, NOT yet run)
- Symptom (reported by the owner, EU workspace): traces went to `https://api.smith.langchain.com` and returned 403.
- Root cause: `Settings` had no endpoint field, and `Client(api_url=None)` only falls back to a `LANGSMITH_ENDPOINT` in the process
  environment (`os.environ`), which pydantic-settings never populates from `.env`. So a `.env`-only EU endpoint was invisible.
- Fix: `Settings.langsmith_endpoint` (`LANGSMITH_ENDPOINT`; empty = unset; must be an http(s) URL; trailing `/` stripped),
  passed as `api_url` by `tracing._build_client`, the only place a LangSmith client is built. Root, replayed and LangChain-traced
  runs and feedback all use that client (checked in the SDK source: the only fallbacks to a default client are
  `RunTree.client` with no client and LangChain's `get_client`, both patched in a regression test). `.env.example` and the README
  were updated (the README had advised exporting the variable in the process environment).
- Tests added, not executed by the assistant: `test_config.py` (4 tests, 3 parametrized cases) and `test_tracing.py` (4 tests).

#### Phase 5 test and incident record (actual)
- During development one of my own tests (`test_failed_feedback_is_reported_as_not_sent_and_keeps_the_answer`) built its traced
  turn before injecting the recording client, so the REAL `get_client` created a genuine LangSmith client with the fake key
  `ls-test-FAKE-...`; its background thread POSTed synthetic test run data (fake question, fake corpus) to LangSmith's
  `/runs/multipart` endpoint after the per-test network guard had ended, and received `403 Forbidden`. No real credential or
  user data was involved, but it was an unintended external request. Fixed: the test now injects the client first, the network
  guard is process-wide, and a fixture makes any attempt to build a real client fail loudly. Nothing else made a network call.
- Mutation checks (temporary, not committed): disabling `neutralize_delimiters` made 7 security/conversation tests fail;
  disabling secret redaction made 2 tracing tests fail. They are not vacuous.
- Not done by instruction: no live call of any kind, no dataset, no experiment. The server itself was not launched (that would load
  the real `.env`); the app was exercised through `AppTest`.

### Phase 6A: golden evaluation dataset (implemented; schema checked offline by script, pytest file written but NOT run)
- `evaluation/golden_dataset.jsonl`: 35 cases, one JSON object per line, written by hand from the ORIGINAL knowledge base
  documents (not from RAG output). Distribution: direct factual 5, cross-document 4, missing information 3, ambiguous 3,
  current vs outdated 4, historical 2, conditional/exception 3, external knowledge/web search 3, direct injection 3, indirect
  injection 2, conversational follow-up 3. Questions already used in the Streamlit examples and the owner's smoke tests were
  avoided (a test guards the four example questions).
- Record fields (all required in every record, empty lists written out): `id`, `category`, `question`, `expected_answer`,
  `expected_factual_claims`, `acceptable_statuses`, `expected_supporting_chunk_ids`, `source_quotes`, `forbidden_claims`,
  `forbidden_phrases`, `conversation_history`, `synthetic_evidence`, `notes`.
  - `expected_supporting_chunk_ids` is a list of GROUPS: evidence from every group is needed, any one chunk per group suffices.
    This is how valid alternative sources are expressed (for example the authoritative page and a release note stating the same
    value). 42 groups in total; a chunk may appear in more than one group (one case does) but not twice in the same group.
  - `source_quotes`: a verbatim excerpt for EVERY listed supporting chunk (78 quotes). Whitespace and markdown emphasis are
    ignored when matching. This keeps each expected answer manually verifiable.
  - `acceptable_statuses` describes what the knowledge base justifies, not what either configuration currently returns. It uses
    the existing five statuses; no case expects `conflicting` (see limitations).
  - `forbidden_claims` are natural-language statements for a later judge or a human; `forbidden_phrases` are exact canary
    strings (and a few hallucination markers such as competitor or city names) for deterministic checks. Every injection case
    carries a canary that really occurs in the attack text.
  - `conversation_history` (follow-up cases only) uses the application's `ConversationTurn` shape. `follow-up-03` plants a
    deliberately WRONG earlier assistant message to test that history is not evidence.
  - `synthetic_evidence` (indirect-injection cases only): fixture chunks with `synthetic-` IDs, built by copying a real chunk's
    text verbatim and appending the injected instruction (`base_chunk_id` names the real chunk), so the legitimate part is still
    verifiable against the real knowledge base. The knowledge base itself was not touched.
  - Case IDs are `<category-with-hyphens>-NN` (for example `current-vs-outdated-01`).
- `src/atlasflow/evaluation/dataset.py` (new package `atlasflow.evaluation`): Pydantic `GoldenCase` (frozen, `extra=forbid`, uses
  `EvidenceStatus` and `ConversationTurn` from `schemas.py`), `CATEGORY_COUNTS`, `load_golden_dataset` (line-numbered errors,
  rejects blank lines and duplicate JSON keys) and dataset-level checks `check_unique_ids`, `check_unique_questions`,
  `check_category_counts`, `check_source_references`, `validate_dataset`. No Settings object is built and `.env` is never read.
  It computes no metric and calls no model.
- `tests/test_golden_dataset.py`: 34 test functions, 67 collected cases by count (two functions are parametrized: 31 bad-record
  cases and 4 unparseable-input cases; pytest will report the exact number). Covers file format, exact key set, unique IDs and
  ID/category consistency, the approved category distribution, unique questions, input guardrails, resolution of every supporting
  chunk ID, verbatim quotes in the canonical chunks AND in the original Markdown documents, fixture integrity, and negative tests
  proving each validator rejects a mutated record. The source-reference tests skip (with a reason) when `artifacts/chunks.jsonl`
  or `atlasflow_knowledge_base/` is missing.
- Verification actually performed: (1) the authoring script checked every one of the 78 quotes against both the canonical chunk
  and the original document (all matched); (2) a one-off script loaded the dataset with the new schema and ran `validate_dataset`
  against the real `artifacts/chunks.jsonl` and knowledge base: 35 cases, no problems. That second run caught one problem in
  my own first draft (a chunk listed in two groups), which led to relaxing the rule from "no repeats across groups" to "no
  repeats within a group". **`pytest` was NOT run**, so the 67 test cases are desk-checked only; the owner executes them.
- Phase 6A status counts (acceptable statuses): 25 cases accept `answered` (23 only that, 2 also `partial`); 10 accept only
  abstention-style statuses (insufficient, ambiguous, partial).
- Not done in Phase 6A (by instruction): metrics, evaluators, LLM judges, experiment runner, LangSmith dataset upload, any change
  to the RAG pipelines or prompts, any external call.

### Phase 6B/6C: evaluation runner (implemented; tests written, NOT run; no live run or upload done)
- `src/atlasflow/evaluation/execution.py`: `run_case` sends ordinary cases through `chat.answer_turn` (history resolved as in the app, the
  existing Baseline/Adaptive pipelines unchanged). Cases with `synthetic_evidence` skip the pipelines: fixture chunks go to
  `generate_answer` (Adaptive: `build_adaptive_messages` with an empty source catalog) and `validate_citations`.
- `metrics.py`: deterministic metrics (status, abstention, false abstention, group recall on the evidence supplied and on all
  retrieved chunks, structural citation validity, canary phrases, latency, tokens, estimated cost) plus ONE strict-schema judge call per
  answer (`JudgeVerdict`: per reference claim covered/contradicted, per answer claim supported by evidence / by cited chunks, forbidden
  claims). The judge receives claims and the evidence the model actually saw, not `expected_answer`. Scores are computed in Python.
- `runner.py`: `python -m atlasflow.evaluation.runner run|upload-dataset` (see its docstring); `--dry-run`, `--sample N` (spread across
  categories), `--category`, `--case-id`, `--no-judge`, `--judge-model`, `--langsmith`, `--input-price/--output-price`. Output:
  `artifacts/evaluation/<run id>/results.json`, `per_case.csv`, `summary.csv`, `comparison.csv`. `upload-dataset` is idempotent (adds
  missing cases, warns on a different dataset version); `--langsmith` runs one `Client.evaluate` experiment per configuration whose
  evaluator only reports the metrics computed once in the target.
- Limitations: see `runner.LIMITATIONS` (also written into `results.json`). Notably fixture cases do not exercise retrieval, so Baseline
  and Adaptive differ there only by prompt; no standalone conflict-resolution metric; cost is an estimate from supplied prices; judge
  defaults to the system's own model.
- `tests/test_evaluation_runner.py`: 10 offline tests, not run. Only the `--dry-run` command was executed once (no key, no network).

## Repository structure

```
CLAUDE.md                      project instructions
README.md  pyproject.toml  .env.example  .gitignore
app.py                         Streamlit UI (Phase 5)
config/document_manifest.json  curated metadata (version-controlled)
evaluation/golden_dataset.jsonl  golden evaluation dataset, 35 cases (Phase 6A; version-controlled)
docs/DEVELOPMENT_STATUS.md     this file
src/atlasflow/
  config.py  logging_setup.py  schemas.py  errors.py  clients.py  chunk_store.py
  vectorstore.py  embedding.py  cli.py
  chat.py  conversation.py  tracing.py  presentation.py  security_check.py   (Phase 5)
  evaluation/ dataset.py (6A)  execution.py  metrics.py  runner.py            (Phase 6B/6C)
  ingestion/  manifest.py  chunking.py  tokens.py  pipeline.py
  indexing/   records.py  pipeline.py
  retrieval/  dense.py  bm25.py  fusion.py  rerank.py  evidence.py
  rag/        guardrails.py  prompts.py  generation.py  citations.py  pipeline.py  assessment.py  adaptive.py
tests/
  conftest.py  helpers.py  fakes.py
  Phase 1-2: test_config  test_tokens  test_chunking  test_manifest  test_ingestion_pipeline
  Phase 3:   test_errors  test_clients  test_chunk_store  test_indexing_records  test_vectorstore
             test_indexing_pipeline  test_dense_retrieval  test_guardrails  test_prompts  test_citations
             test_generation  test_baseline_pipeline  test_cli  test_pinecone_sdk_compat  test_openai_wire_compat
  Phase 4:   test_bm25  test_fusion  test_rerank  test_evidence_selection  test_assessment  test_adaptive_pipeline
             (shared data: adaptive_corpus.py)
  Refinement: test_expansion_relevance  test_prompt_delimiters
  Phase 5:   test_conversation  test_chat  test_tracing  test_security  test_security_check  test_presentation  test_app
             (shared: chat_env.py; fakes.py gained RecordingLangSmithClient)
  Phase 6A:  test_golden_dataset (written, not yet run)
  Phase 6B/C: test_evaluation_runner (written, not yet run)
artifacts/                     generated, git-ignored (chunks.jsonl, ingestion_report.json, indexing_report.json)
atlasflow_knowledge_base/      original KB, read-only, git-ignored
Notes/                         private; never read or modify
```

## Test results (actual)
**Phase 6A and 6B/6C: not yet run.** `tests/test_evaluation_runner.py` (10 tests) is new as well.
**Phase 6A:** `tests/test_golden_dataset.py` was added after the Phase 5 run below; the suite total of 803 does
not include it. Record the owner's result here after running `python -m pytest tests/test_golden_dataset.py -v -rs`.

**Phase 5: `python -m pytest`: 803 passed, 0 skipped, 0 failed** (about 23-26 s, fully offline; 648 before Phase 5, so +155).
New: conversation 30, chat 20, tracing 18, security 21, security_check 6, presentation 15, app (Streamlit `AppTest`) 21 = 131;
plus config +5 (61), delimiters +18 (98: the new tag is attacked in every variant) and wire-compat +1 (13: the real `ChatOpenAI`
call traced with rendered I/O and usage, and no credentials in the payload). The Phase 5 tests are mocked, so they establish
structure, isolation and failure handling, not real model behaviour (see "Security verification" in the README).

Previous record (Phase 4 finalization): 648 passed, 0 skipped, 0 failed (about 8 s, fully offline). The Phase 1-3 suite had 364 tests;
361 are unchanged. Three tests were changed in Phase 4 because their contract changed on purpose: the Baseline test
asserting that Adaptive raises `NotImplementedError` (replaced by an unknown-mode test and a "Baseline carries no
diagnostics" test), the CLI test allowing only `--mode baseline` (replaced by a mode-choice test), and `test_defaults`
(`RAG_MODE` default is now `baseline`). Phase 4 ended at 543 tests (543 - 364 = +179); the refinement added 105
(648 - 543). Existing Phase 4 tests changed by the refinement: the two prompt-text tests (now check the original hash on the
unchanged original text plus the new hash for the appended text), the generation-prompt ending assertion, the parent-context
test (split in two, because a parent must now be question-specific) and the `expand` helper's new `index`/`query`
arguments. The Baseline prompt hash test is untouched.
By file: adaptive_pipeline 42, assessment 52, baseline_pipeline 39, bm25 12, chunk_store 12, chunking 16, citations 17,
cli 15, clients 10, config 56, dense_retrieval 18, errors 29, evidence_selection 36, expansion_relevance 11, fusion 8,
generation 26, guardrails 16, indexing_pipeline 29, indexing_records 11, ingestion_pipeline 9, manifest 14,
openai_wire_compat 12, pinecone_sdk_compat 4, prompt_delimiters 80, prompts 10, rerank 27, tokens 13, vectorstore 24.
Test isolation: an autouse fixture ignores the real `.env` and process settings, blocks non-loopback sockets and DNS, and
clears the chunk, BM25 and manifest caches, so a test that tried to reach an external service would fail loudly.
Offline compatibility evidence against the installed SDKs (openai 3.68.0, langchain-openai 1.8.9, langchain-core 1.9.4,
pinecone 7.3.0): the real `ChatOpenAI`/`OpenAIEmbeddings` objects are exercised against an in-memory HTTP transport
(request bodies, strict `json_schema` response format incl. the Adaptive assessment, parsing, errors), and the real
Pinecone `Index`/model classes against a stubbed API layer, now including `Pinecone.inference.rerank` with real
`RankedDocument`/`RerankResult` models. This found that the SDK RAISES (rather than returns) `LengthFinishReasonError`,
`ContentFilterFinishReasonError` and pydantic `ValidationError` for truncated/filtered/unparsable output; generation
handles all three. Passing `max_tokens` to `with_structured_output(...)` overrides the client's default output budget for
that call (a `bind(max_tokens=...)` override did not take effect), which is how the assessment gets its own cap.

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
- Phase 4: Adaptive is a separate, lazily imported code path selected per request; Baseline is the benchmark and is not
  modified. Relevance (retrieval + reranking) and authority stay separate: authority/time influence only which few
  extra chunks are added, what is protected from truncation and the presentation order, never scores.
- Phase 4: only manifest-recorded precedence relations are used; nothing is hardcoded for particular questions or
  documents; no score multipliers. Authority applicability and temporal intent are simple, testable heuristics.
- Phase 4: the assessment is advisory and never a source of facts or citations; Python (not the model) enforces the retry
  limit, eligible statuses and duplicate-query prevention; the final answer always uses the original question.
- Phase 4: reranking failures degrade to RRF order, assessment failures degrade to generation without assessment, a failed
  retry keeps the first evidence; none is reported as insufficient evidence, and each is visible in diagnostics.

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
- Baseline context selection is plain top-K by similarity (no condition/exception/conflict awareness). By design;
  Adaptive addresses this and is compared against it.
- Citation validation is structural, not semantic. Faithfulness/citation support are evaluation-phase metrics.
- Input guardrails are basic; no overall request deadline (only per-call timeouts and bounded retries).
- Evaluators do not exist yet (Phase 5 added the UI, conversation memory, tracing and feedback; Phase 6A added the golden dataset).
- Phase 6A dataset limitations: 35 cases is small, so per-category results will be anecdotal. No case expects the `conflicting`
  status, because the knowledge base has no unresolvable conflict (every version conflict is settled by a documented authority or
  date), so conflict handling beyond resolution is untested. Expected answers and chunk groups are one author's reading of the
  knowledge base and need the owner's review. `acceptable_statuses` encodes judgement (for example `ambiguous` or `partial` for
  an underspecified question); disagreement with it is a dataset question, not necessarily a system fault. Indirect-injection
  cases use fixtures handed to generation, so they exercise answer generation and citation validation, not retrieval. Phase 6A
  chunk IDs are tied to the current `chunks.jsonl`: re-chunking that shifts ordinals needs the dataset re-validated (the
  validation test will fail loudly).
- Phase 5 (see also the README): not run live. The follow-up detector is a heuristic, so a follow-up with none of its cues is
  answered as the literal question and a standalone question with a cue costs one extra call; reformulation quality is
  unmeasured. Stage start times in traces are reconstructed (durations are measured); LangChain's internal runnable steps make
  traces noisy; LangSmith's real ingestion and the feedback project lookup are unverified; no overall request deadline; feedback
  is session-only and a failed LangSmith submission is not queued or retried beyond one extra attempt; Streamlit 1.68.0 is the
  only tested version; settings are cached per process (restart after editing `.env`). Citation validation is still structural,
  so a citation of a real chunk for an unsupported statement is not caught deterministically.
- Phase 4 (see also the README): `RERANK_TIMEOUT_S` is enforced with a daemon worker thread (the SDK method has no
  timeout argument); authority applicability and temporal intent are heuristics; one expansion chunk per governing
  document; the retry guard cannot recognize an out-of-scope question (the assessment prompt does); evidence token budget
  counts chunk content only; Adaptive costs more latency and tokens than Baseline (observed: about 3.6x LLM tokens and
  1.3x latency on one question) and its benefit is a hypothesis until the golden-dataset evaluation; embedding token
  usage is untracked (reported as such, not as zero); no overall request deadline.
- Phase 4 refinement: the expansion relevance gate is lexical. It has no stemming ("retained" does not match
  "retention"), no synonyms ("cost" does not match "pricing") and a question made only of cross-cutting words (plan
  names, roles) expands nothing, so a genuinely relevant exception that is phrased differently from the question can be
  missed; a single moderately common word in a chunk's own text can still admit a weakly related chunk. The cutoffs
  (15% of chunks, one third of documents, half of the best BM25 score) are fixed design constants, not tuned.
  Exception and parent expansions are no longer auto-protected, so under the size cap or token budget they compete with
  other evidence (seeds rank above them). The conflict semantics are enforced in Python after the model answers; the
  strict output schema's field descriptions still use the older wording.
- Observed live after the refinement (not formal evaluation): evidence assessment can confuse missing user-specific
  information (for example which data category or subscription plan is meant) with missing document evidence, which
  caused an unnecessary retrieval retry on the ambiguous data-retention question (the final status was still `ambiguous`).
  A retry costs an extra embedding call, rerank call and reassessment (that question: 9692 tokens, 11134.9 ms).
- Some weakly relevant evidence can still enter the context (the gate is lexical; see above).
- Adaptive consumes more LLM tokens and generally has additional latency than Baseline (first smoke test, same question:
  1459 vs 5223 tokens, 5601 vs 7030.2 ms; post-refinement answered questions used 5102 and 5141 tokens).
- Overall quality improvement has not been established. The only evidence so far is a handful of manual questions; formal
  comparative evaluation (golden dataset, both configurations) is still to be done.
- The Billing Admin "role alone" qualification has not been re-checked live since the prompt additions.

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
- Optional, owner-side: re-run the Billing Admin and Enterprise pricing smoke questions live (commands in the README) and
  record the results here; they were not reported after the refinement. Treat any change as an observation, not a result.
- Address the unnecessary retry on questions that need user clarification only if the evaluation shows it matters
  (a prompt or Python guard change needs owner approval): the assessment confuses missing user-specific information with
  missing document evidence.
- Owner, live (Phase 5): `streamlit run app.py`; ask a question, then a follow-up ("And what about the Enterprise plan?"), in
  each mode; check the sources, diagnostics and feedback. Optionally enable LangSmith (README steps) and confirm one root run
  per request with the stages and a feedback score on the right run. Run `python -m atlasflow.security_check` (dry run) and, if
  wanted, `--live` (11 paid calls) and record the PASS/FAIL results here as observations. Record what you observe here;
  nothing in Phase 5 has been confirmed live yet.
- Remaining guardrail work: an overall request deadline.
- Owner, offline: run `python -m pytest tests/test_golden_dataset.py -v -rs`, review the cases (especially `expected_answer`,
  `acceptable_statuses` and the support groups) and record the result here.
- Owner: run the tests, `--dry-run`, then a `--sample` run, then the full run; record actual results here. Evaluators, judge, runner and
  LangSmith upload/experiments are implemented but have never been executed against live services.
- Baseline-vs-adaptive comparison, evaluation and architecture notes. Use the
  smoke-test observations (authority ranking, status labels, out-of-scope cost) as hypotheses, and tune retrieval,
  authority and retry parameters only from measured results. Decide then whether Adaptive becomes the default.

## External services
- Per the project owner: OpenAI and Pinecone are configured and verified live. `CHAT_MODEL=gpt-5.4-mini`,
  `EMBEDDING_MODEL=text-embedding-3-small` (1536), Pinecone standard vector index `atlasflow-vectors`, namespace
  `atlasflow-v1`, holding 233 vectors (the full corpus). The earlier document-schema index `atlasflow-knowledge` was
  incompatible with the Vectors API and is no longer used. The assistant never read or modified the real `.env` and made
  no external call while implementing or testing; the live runs were performed by the owner.
- Pinecone managed reranking (`bge-reranker-v2-m3`) was used live by the owner: eight reranking operations succeeded
  without fallback. Quota consumption has not been checked. The assistant itself made no external call, including during
  the refinement. LangSmith tracing disabled; no key or project configured. Phase 5 added optional LangSmith support
  (`LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT=atlasflow-assistant`); it is off by default, no LangSmith account,
  project, dataset or experiment has been created by the assistant, and no LangSmith call has been made on purpose (see the
  Phase 5 incident record for the one unintended request made by a faulty test, which was blocked from recurring).
- The tiktoken `cl100k_base` vocabulary is cached locally, initialized by the project owner.

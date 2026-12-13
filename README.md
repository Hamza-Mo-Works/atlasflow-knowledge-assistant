# AtlasFlow Grounded Knowledge Assistant

A small retrieval-augmented generation (RAG) application that answers questions using only the supplied AtlasFlow product, policy, support and technical documentation. It returns supporting source excerpts and explicitly distinguishes answered, partial, insufficient, ambiguous and conflicting responses. Two independently selectable pipelines (Baseline and Adaptive) make the quality/efficiency trade-off measurable.

![Solution architecture](docs/atlasflow-architecture-detailed.png)

Design decisions and trade-offs: [architecture note](docs/ARCHITECTURE.pdf) · Method, results and failure modes: [evaluation note](docs/EVALUATION.pdf)

## Quick start

**Requirements:** Python 3.11, the supplied AtlasFlow knowledge base (28 Markdown documents), OpenAI and Pinecone credentials, and a standard Pinecone vector index. LangSmith is optional. Commands below use PowerShell from the repository root.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

On Linux/macOS, activate with `source .venv/bin/activate` and use `cp .env.example .env` instead.

Extract the supplied knowledge base zip at the repository root. It creates `atlasflow_knowledge_base/` with the original Markdown filenames directly inside it (or configure `KB_DIR`). Do not rename or modify the documents. The corpus and generated artifacts are excluded from Git by default; obtain the assessment materials separately.

### Review without API keys

You can review most of the system without OpenAI or Pinecone credentials:

```powershell
# Offline regression suite
python -m pytest -q -rs
# Cache the tokenizer vocabulary once while online
python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
# Generate the canonical chunks locally (needs the knowledge base; tokenizer cached once while online)
python -m atlasflow.ingestion.pipeline
# Preview the golden evaluation without network calls
python -m atlasflow.evaluation.runner run --dry-run
```

The final measured results, their denominators and the failure analysis are in the [evaluation note](docs/EVALUATION.pdf).

### Configure services

Fill `.env` with your own credentials and index details. The following settings reproduce the evaluated configuration (replace the example key values and use your own index/namespace):

```dotenv
OPENAI_API_KEY=<your key>
PINECONE_API_KEY=<your key>
CHAT_MODEL=gpt-5.4-mini
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=1536
PINECONE_INDEX_NAME=atlasflow-vectors
PINECONE_NAMESPACE=atlasflow-v1
PINECONE_METRIC=cosine
RERANKER_MODEL=bge-reranker-v2-m3
RAG_MODE=baseline
LANGSMITH_TRACING=false
```

Create a **standard dense vector index** in Pinecone with 1536 dimensions and cosine similarity (not a document-schema index). Use a dedicated namespace for this corpus. The application does not create or delete indexes. If you use a different chat model, it must support native structured output; evaluation results apply only to the tested configuration.

### Ingest and index

```powershell
# Cache the tokenizer vocabulary once while online
python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
# Generate the canonical chunks locally
python -m atlasflow.ingestion.pipeline
# Preview index changes; reads Pinecone but does not embed or write
python -m atlasflow.indexing.pipeline --dry-run
# Embed and upsert new/changed chunks
python -m atlasflow.indexing.pipeline
```

Expected corpus: **28 documents, 233 chunks**. Ingestion validates the curated manifest and writes `artifacts/chunks.jsonl` and `artifacts/ingestion_report.json`. Indexing checks hashes and index configuration, skips unchanged vectors, and writes `artifacts/indexing_report.json`. It reports stale vectors rather than deleting them automatically; use `--delete-stale` only after reviewing the dry run in your dedicated namespace. Indexing and live questions incur API usage.

### Run the application

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501. Choose Baseline or Adaptive, submit a question, expand **Supporting sources** to inspect the original text, filename, section and line range, and optionally enable technical diagnostics. Clear the conversation between unrelated questions. The LangSmith toggle controls tracing for new requests in the current session; changes to `.env` require a restart.

CLI alternative:

```powershell
python -m atlasflow.cli ask "What is the current Growth plan API rate limit?" --mode baseline
python -m atlasflow.cli ask "What is the current Growth plan API rate limit?" --mode adaptive --debug
python -m atlasflow.cli retrieve "How long are audit logs retained?" --mode adaptive
```

The Python entry point is `atlasflow.rag.pipeline.answer_question(question, mode="adaptive")`; `atlasflow.chat.answer_turn` adds conversational query resolution.

### Example questions

| Question | Expected behaviour |
|---|---|
| What is the current Growth API rate limit? | 180 requests/minute, grounded in current policy. |
| What was the Growth API rate limit in October 2025? | 120 requests/minute, using historical evidence. |
| What is my API rate limit? | Explain plan-dependent defaults and request clarification rather than assume a plan. *Known issue: sometimes labelled `answered` instead of `ambiguous`; see the evaluation note.* |
| What is the monthly Enterprise price? | State that exact pricing is unavailable and contract-based. |
| Are annual subscriptions always non-refundable after 30 days? | Preserve documented legal and contractual exceptions. |

## Design in brief

| Stage | Baseline | Adaptive |
|---|---|---|
| Retrieval | Dense top 15 | Dense top 15 + local BM25 top 15 |
| Ranking | Cosine similarity | Reciprocal Rank Fusion (k=60), top 20; Pinecone reranking |
| Evidence | Top 6 chunks | 6 seeds + up to 4 relevant expansions; maximum 10 chunks / 3,000 content tokens |
| Assessment | None | Structured evidence sufficiency assessment; at most one targeted retrieval retry |
| Generation | Shared grounding prompt | Shared prompt + authority/temporal guidance and advisory assessment |
| Validation | Structured output and deterministic citation checks | Same |

Both modes use the same canonical corpus and models. Adaptive prioritises applicable governing sources, preserves historical evidence and expands related exceptions. If reranking fails, it falls back to RRF ordering; if the assessment fails, generation runs without it. The final answer uses the original information need, not a retrieval rewrite. Conversation history (up to four completed exchanges / 4,000 characters) is used only to resolve references, never as factual evidence.

## Response classification

The assistant does not assume every question can be answered. Both modes share the same classification and grounding rules; Adaptive also assesses the evidence before generating.

| Response status | UI label | When it is used | Example |
|---|---|---|---|
| `answered` | Answered | Evidence addresses the question, including applicable conditions, exceptions and contractual overrides. A supported negative answer is also complete. | Current Growth API rate limit → 180 requests/minute. |
| `partial` | Partially answered | Some parts are supported, but material information is missing or the evidence is weak. | Growth API limit *and* the exact Enterprise price. |
| `insufficient` | Not enough information | The question is clear, but the evidence cannot establish the answer. | Monthly Enterprise price (contract-based, not documented). |
| `ambiguous` | Needs clarification | Essential user-specific context is missing and different readings would change the answer. | "How many API requests per minute can I make?" (plan unknown). |
| `conflicting` | Conflicting sources | Relevant sources contradict each other and no precedence can be established. | Tested with synthetic contradictory evidence only. |

Every structured factual claim must cite valid evidence chunk IDs. Source titles, filenames, section paths, line ranges and excerpts come from canonical metadata. Invalid citations and malformed responses are rejected rather than shown as reliable answers, and technical failures are reported separately from missing knowledge. Statuses are model-generated, not calibrated confidence scores. Structural citation checks do not guarantee semantic entailment.

## Evaluation and tests

```powershell
# Offline regression suite
python -m pytest -q -rs
# Preview the golden evaluation without network calls
python -m atlasflow.evaluation.runner run --dry-run
# Full local evaluation (35 questions x 2 modes; live API calls)
python -m atlasflow.evaluation.runner run --mode both
# Additional live checks
python manual_validation.py
python manual_conflict_validation.py
```

Set `LANGSMITH_TRACING=false` before local evaluation. The golden runner supports `--sample 11`, `--category ambiguous`, `--case-id ambiguous-01`, `--no-judge` and `--judge-model` for smaller or alternative experiments. Reports are written under `artifacts/evaluation/<run_id>/` (`results.json`, `per_case.csv`, `summary.csv`, `comparison.csv`). The manual scripts write separate reports under `artifacts/manual_validation/` and `artifacts/conflict_validation/`; the latter exercises generation and citation validation using synthetic evidence, not retrieval.

Final measured run: `20261213T151352Z` (35 cases per mode).

| Metric | Baseline | Adaptive |
|---|---:|---:|
| Status accuracy | 91.43% | 97.14% |
| Mean reference-claim correctness | 96.00% | 96.67% |
| Faithfulness (scored structured claims) | 100% | 100% |
| Citation support | 100% | 98.48% |
| Context recall | 90.00% | 93.33% |
| Retrieval recall | 96.67% | 98.33% |
| Abstention accuracy | 80% | 90% |
| Mean latency | 1.80 s | 3.61 s |
| Mean application LLM tokens | 2,004 | 5,628 |

Both modes passed all six synthetic conflict scenarios. See the [evaluation note](docs/EVALUATION.pdf) for failure analysis, denominators and limitations. These scores are observations from a single run, not guarantees of correctness or security.

### Optional LangSmith

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT=atlasflow-assistant`. For an EU workspace use `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`. The UI can override tracing per session. With tracing enabled, a request has a root trace, live model spans and diagnostic-derived stage spans (reconstructed start offsets). Questions, history, evidence, prompts, outputs and feedback can be transmitted; enable only with permission.

Optional hosted experiments (requires permission to upload assessment-derived data):

```powershell
python -m atlasflow.evaluation.runner upload-dataset --dry-run
python -m atlasflow.evaluation.runner upload-dataset
python -m atlasflow.evaluation.runner run --mode both --langsmith
```

## Assumptions, shortcuts and deployment

I prioritised grounded answers, honest handling of uncertainty and a measurable Baseline vs Adaptive comparison over production features.

- The supplied Markdown corpus is the factual authority; the model has no web search, account lookup or external knowledge tools. Contract-specific facts absent from the corpus cannot be verified.
- Metadata is manually curated and validated against the documents. Source applicability, temporal intent and expansion relevance use bounded heuristics rather than a learned policy engine.
- Citation checks verify IDs and required cited claims, not semantic entailment. Uncertainty, conditions and injection resistance still depend partly on model behaviour.
- Baseline is the default for this small corpus; Adaptive is available for more demanding questions. Not implemented: automatic routing, durable chat storage, an overall request deadline and production authentication.
- Dependency versions are not pinned with a lock file.
- For a hosted deployment, configure credentials as environment
  variables or platform secrets and provision the matching
  `artifacts/chunks.jsonl` and `artifacts/ingestion_report.json`
  through an authorised private mechanism. A remote Pinecone
  index alone is insufficient. An existing matching namespace
  can be reused without re-embedding the corpus.
- Never commit `.env`, API keys, Streamlit secrets, original assessment materials or raw evaluation artifacts without authorisation.

## Repository map

```text
app.py                          Streamlit interface
src/atlasflow/                  Configuration, chat, tracing and CLI
  ingestion/                    Markdown ingestion and metadata
  indexing/                     Incremental vector indexing
  retrieval/                    Dense, BM25, fusion and reranking
  rag/                          Prompts, assessment, generation, citations
  evaluation/                   Dataset, execution, metrics and reports
config/document_manifest.json   Curated source metadata
evaluation/golden_dataset.jsonl 35 reference cases
tests/                          Offline regression tests
manual_validation.py            Additional behavioural tests
manual_conflict_validation.py   Controlled conflict fixtures
docs/                           Architecture and evaluation notes, diagram
```

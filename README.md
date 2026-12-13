# AtlasFlow Grounded Knowledge Assistant

A small retrieval-augmented generation (RAG) application that answers questions using only the supplied AtlasFlow product, policy, support and technical documentation. It returns supporting source excerpts and explicitly distinguishes answered, partial, insufficient, ambiguous and conflicting responses. Two independently selectable pipelines (Baseline and Adaptive) make the quality/efficiency trade-off measurable.

![Solution architecture](docs/atlasflow-architecture-detailed.svg)

Design decisions and trade-offs: [architecture note](docs/ARCHITECTURE.pdf) · Method, results and failure modes: [evaluation note](docs/EVALUATION.pdf)

## Live working Url

[Atlasflow Knowledge Assistant](https://atlasflow-knowledge-assistant.streamlit.app/){:target="_blank"}

## Quick Start

The repository includes the complete AtlasFlow knowledge base
(28 Markdown documents). No additional dataset download is required.

### Prerequisites

- Python 3.11
- Git
- OpenAI API key
- Pinecone API key

LangSmith is optional and disabled by default.
All other configuration values are preconfigured in `.env.example`.

### Step 1 — Clone and install

```powershell
git clone https://github.com/Hamza-Mo-Works/atlasflow-knowledge-assistant.git
cd atlasflow-knowledge-assistant

python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install -e ".[dev]"

Copy-Item .env.example .env
```

For Linux/macOS, replace the activation and copy commands with:

```bash
source .venv/bin/activate
cp .env.example .env
```

### Step 2 — Configure API credentials

Open `.env` and provide your own API keys:

```dotenv
OPENAI_API_KEY=your-openai-api-key
PINECONE_API_KEY=your-pinecone-api-key
```

All remaining settings are preconfigured, including the models,
Pinecone index name, namespace and retrieval parameters.

Never commit the `.env` file.

### Step 3 — Prepare the knowledge base

Run the following commands from the repository root:

```powershell
python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

python -m atlasflow.ingestion.pipeline
```

Expected output: 28 documents processed and 233 canonical chunks.

The ingestion pipeline generates:

- `artifacts/chunks.jsonl`
- `artifacts/ingestion_report.json`

No OpenAI or Pinecone credentials are needed for ingestion.

### Step 4 — Create the Pinecone vector index

Run the following command to create the configured index
if it does not already exist:

```powershell
python -c "from atlasflow.config import get_settings; from pinecone import Pinecone, ServerlessSpec; s=get_settings(); pc=Pinecone(api_key=s.pinecone_api_key.get_secret_value()); name=s.pinecone_index_name; pc.create_index(name=name, dimension=s.embedding_dimensions, metric=s.pinecone_metric, spec=ServerlessSpec(cloud=s.pinecone_cloud, region=s.pinecone_region), deletion_protection='enabled', timeout=120) if not pc.has_index(name) else None; print(pc.describe_index(name))"
```

The default index configuration is:

| Setting | Value |
|---|---|
| Index name | atlasflow-vectors |
| Namespace | atlasflow-v1 |
| Vector type | Dense |
| Dimensions | 1536 |
| Similarity metric | Cosine |
| Cloud | AWS |
| Region | us-east-1 |
| Embedding model | text-embedding-3-small |

If the index already exists, it is reused.
An incompatible index must be corrected manually or replaced
with a new index name in `.env`.

The existing indexing pipeline validates index compatibility
before generating embeddings.

### Step 5 — Generate embeddings and index documents

```powershell
python -m atlasflow.indexing.pipeline --dry-run

python -m atlasflow.indexing.pipeline
```

Expected result: 233 vectors indexed in the configured namespace.

The indexing pipeline is incremental and idempotent.
Running it again skips unchanged chunks rather than creating
duplicate vectors.

Indexing generates `artifacts/indexing_report.json`.

### Step 6 — Launch the application

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501.

Select Baseline or Adaptive RAG from the sidebar and submit
a question.

Expand Supporting sources to inspect the evidence, document
references, section paths and source line ranges.

Enable technical diagnostics to inspect retrieval rankings,
evidence assessment, token usage and latency.

LangSmith tracing can optionally be enabled for the current
session when credentials are configured.

### Run the application again

After the initial setup, there is no need to regenerate
embeddings unless the knowledge base or embedding
configuration changes.

```powershell
.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

### CLI alternative

```powershell
python -m atlasflow.cli ask "What is the current Growth plan API rate limit?" --mode baseline

python -m atlasflow.cli ask "What is the current Growth plan API rate limit?" --mode adaptive --debug
```

### Review without API keys

The offline regression suite, local ingestion and evaluation
dry run can be executed without OpenAI or Pinecone credentials.

```powershell
python -m pytest -q -rs

python -m atlasflow.ingestion.pipeline

python -m atlasflow.evaluation.runner run --dry-run
```

Initialize the tokenizer vocabulary first as described in Step 3.

Live indexing, question answering and semantic evaluation
require valid API credentials and incur API usage.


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
atlasflow_knowledge_base/       28 original Markdown documents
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

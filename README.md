# AtlasFlow Grounded Knowledge Assistant

Evidence-grounded RAG assistant over the AtlasFlow knowledge base, with a
Baseline and an Adaptive configuration. **Status: Phase 1 (project
initialization) only. No RAG functionality is implemented yet.**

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
- Authority is topic-specific (`authoritative_for`), and `historical` status
  flags documents whose statements may be superseded; it does not make every
  fact in them invalid, and they stay retrievable.

## Configuration

All settings live in `src/atlasflow/config.py` (`Settings`) and are overridable
through environment variables; see `.env.example`.

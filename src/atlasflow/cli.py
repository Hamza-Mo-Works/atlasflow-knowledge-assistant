"""Command-line interface (manual validation; the Streamlit UI comes later).

    python -m atlasflow.cli retrieve "How long are audit logs kept?" [--mode baseline|adaptive]
    python -m atlasflow.cli ask "How long are audit logs kept?" [--mode baseline|adaptive] [--debug]

``--mode`` defaults to ``RAG_MODE`` (``baseline`` unless configured otherwise); an explicit
``--mode`` always wins.

What each command runs:
- ``ask --mode baseline``: dense retrieval, grounded generation, citation validation.
- ``ask --mode adaptive``: dense + BM25 retrieval, RRF, Pinecone reranking (RRF fallback), source
  authority and expansion, evidence assessment (one optional retry), grounded generation, citation
  validation.
- ``retrieve --mode baseline``: dense retrieval only.
- ``retrieve --mode adaptive``: dense + BM25, RRF, reranking, authority/expansion selection only.
  It does NOT run evidence assessment, query rewriting or retry, or answer generation.

Every command calls OpenAI and/or Pinecone, so they are run manually by the project owner.
"""

import argparse
import logging
import sys
from typing import TYPE_CHECKING

from pydantic import ValidationError

from atlasflow.config import ConfigError, get_settings
from atlasflow.errors import AtlasFlowError
from atlasflow.logging_setup import configure_logging
from atlasflow.rag.guardrails import InputValidationError, validate_question
from atlasflow.schemas import AdaptiveDiagnostics, AnswerResult, RetrievedChunk

if TYPE_CHECKING:
    from atlasflow.rag.adaptive import AdaptiveRetrieval

logger = logging.getLogger(__name__)

_SNIPPET_CHARS = 160


def _location(hit: RetrievedChunk) -> str:
    chunk = hit.chunk
    return f"{chunk.doc_title} > {' > '.join(chunk.section_path)}"


def format_retrieval(hits: list[RetrievedChunk], *, full_text: bool = False, stale: int = 0) -> str:
    lines = [f"Retrieved {len(hits)} chunk(s) (scores are raw similarity, not confidence):"]
    for hit in hits:
        chunk = hit.chunk
        lines.append(
            f"{hit.rank:>3}. score={hit.score:.4f}  {chunk.chunk_id}  [{chunk.status}]  "
            f"{_location(hit)}  (lines {chunk.line_start}-{chunk.line_end})"
        )
        body = chunk.text if full_text else chunk.text.replace("\n", " ")[:_SNIPPET_CHARS]
        lines.append("     " + body.replace("\n", "\n     "))
    if stale:
        lines.append(f"{stale} stale or unknown vector(s) were excluded; re-run indexing.")
    return "\n".join(lines)


def _score(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _pair(rank: int | None, score: float | None) -> str:
    return "-" if rank is None else f"{rank}/{score:.3f}"


def format_diagnostics(diagnostics: AdaptiveDiagnostics, timings: dict[str, float] | None = None) -> list[str]:
    """Human-readable Adaptive diagnostics (shown only with ``--debug``)."""
    lines = ["--- Adaptive debug ---"]
    in_context = {entry.chunk_id for entry in diagnostics.context}
    for number, attempt in enumerate(diagnostics.attempts, start=1):
        lines.append(f'Search {number} ({attempt.kind}): "{attempt.query}"')
        lines.append(
            f"  dense={len(attempt.dense)} bm25={len(attempt.bm25)} fused={len(attempt.fused)} "
            f"temporal_intent(heuristic)={attempt.temporal_intent}"
        )
        rerank = attempt.rerank
        if rerank is not None and rerank.fallback:
            lines.append(
                f"  Reranking: FALLBACK to RRF order (reason: {rerank.failure_category}); model={rerank.model}"
            )
        elif rerank is not None and rerank.used:
            units = "not reported" if rerank.rerank_units is None else rerank.rerank_units
            lines.append(f"  Reranking: used {rerank.model} on {rerank.candidate_count} candidates (units: {units})")
        else:
            lines.append("  Reranking: not attempted")
        reranked = {r.chunk_id: r for r in (rerank.results if rerank else [])}
        lines.append("  rrf  chunk_id  rrf_score  dense(rank/cos)  bm25(rank/score)  rerank(rank/score)")
        for cand in attempt.fused:
            marker = "*" if cand.chunk_id in in_context else " "
            rr = reranked.get(cand.chunk_id)
            lines.append(
                f"{marker}{cand.rrf_rank:>3}  {cand.chunk_id}  {cand.rrf_score:.5f}  "
                f"{_pair(cand.dense_rank, cand.dense_score)}  {_pair(cand.bm25_rank, cand.bm25_score)}  "
                f"{_pair(rr.rank if rr else None, rr.score if rr else None)}"
            )
        for decision in attempt.expansion_decisions:
            state = "added" if decision.admitted else "not added"
            target = decision.chunk_id or decision.doc_id
            lines.append(f"  expansion [{decision.kind}] {state}: {target} - {decision.detail}")
    lines.append(f"Final context ({len(diagnostics.context)} chunks; * above):")
    for entry in diagnostics.context:
        flags = ", ".join(
            f for f in (
                "protected" if entry.protected else "",
                "authoritative for this question" if entry.authoritative_for_question else "",
            ) if f
        )
        lines.append(
            f"  {entry.chunk_id} [{entry.origin}] rrf={_pair(entry.rrf_rank, entry.rrf_score)} "
            f"rerank={_pair(entry.rerank_rank, entry.rerank_score)}"
            + (f" ({flags})" if flags else "")
            + f" - {'; '.join(entry.reasons)}"
        )
    if diagnostics.dropped_chunk_ids:
        lines.append("Dropped for budget: " + ", ".join(diagnostics.dropped_chunk_ids))
    for record in diagnostics.assessments:
        if record.assessment is None:
            lines.append(f"Assessment ({record.stage}): UNAVAILABLE ({record.failure})")
            continue
        a = record.assessment
        lines.append(
            f"Assessment ({record.stage}): status={a.evidence_status} temporal={a.temporal_intent} "
            f"conflict_resolved={a.conflict_resolved} needs_retry={a.needs_retry}"
        )
        lines.append(f"  relevant: {a.relevant_chunk_ids or '-'}  conflicting: {a.conflicting_chunk_ids or '-'}")
        if a.missing_information:
            lines.append("  missing: " + "; ".join(a.missing_information))
        if a.clarification_question:
            lines.append(f"  clarification: {a.clarification_question}")
        lines.append(f"  rationale: {a.rationale}")
        if record.retry_decision:
            lines.append(f"  retry: {record.retry_decision}")
    lines.append(f"Retries: {diagnostics.retry_count}" + (f'  rewritten query: "{diagnostics.rewritten_query}"' if diagnostics.rewritten_query else ""))
    if diagnostics.degraded:
        lines.append("Degraded paths: " + ", ".join(diagnostics.degraded))
    for stage, usage in diagnostics.token_usage_by_stage.items():
        lines.append(
            f"Tokens [{stage}]: input={usage.input_tokens} output={usage.output_tokens} total={usage.total_tokens}"
        )
    if not diagnostics.token_usage_complete:
        lines.append("Token usage is incomplete: at least one model call reported no usage.")
    lines.append("Embedding token usage is not reported by the embeddings client (not tracked).")
    if timings:
        lines.append("Timings (ms): " + ", ".join(f"{k}={v}" for k, v in timings.items()))
    return lines


def format_adaptive_retrieval(result: "AdaptiveRetrieval", *, full_text: bool = False) -> str:
    lines = [
        "Adaptive retrieval only. Stages run: dense, BM25, RRF, reranking (RRF fallback), "
        "authority/expansion selection.",
        "Stages NOT run: evidence assessment, query rewriting/retry, answer generation.",
    ]
    lines += format_diagnostics(result.diagnostics, result.timings_ms)
    lines.append("")
    lines.append(f"Evidence that would be assessed ({len(result.context)} chunk(s)):")
    for hit in result.context:
        chunk = hit.chunk
        lines.append(f"{hit.rank:>3}. {chunk.chunk_id}  [{chunk.status}]  {_location(hit)}  (lines {chunk.line_start}-{chunk.line_end})")
        body = chunk.text if full_text else chunk.text.replace("\n", " ")[:_SNIPPET_CHARS]
        lines.append("     " + body.replace("\n", "\n     "))
    lines.extend(f"Warning: {warning}" for warning in result.warnings)
    return "\n".join(lines)


def format_answer(result: AnswerResult, *, debug: bool = False) -> str:
    lines = [f"Question: {result.question}"]
    if result.error is not None:
        lines.append(f"Error [{result.error.kind}]: {result.error.message}")
        if debug and result.error.details:
            lines.extend(f"  - {detail}" for detail in result.error.details)
    else:
        lines += [f"Status: {result.status}", "Answer:", f"  {result.answer}"]
        if result.conflict_resolved:
            lines.append("Conflict: sources disagreed; the evidence resolved it (see answer).")
        if result.sources:
            lines.append("Sources:")
            for number, source in enumerate(result.sources, start=1):
                lines.append(
                    f"  [{number}] {source.doc_title} ({source.filename}) > "
                    f"{' > '.join(source.section_path)}, lines {source.line_start}-{source.line_end}"
                    f"  <{source.chunk_id}>"
                )
        if result.limitations:
            lines.append("Limitations:")
            lines.extend(f"  - {item}" for item in result.limitations)
    for warning in result.warnings:
        lines.append(f"Warning: {warning}")

    if debug and result.diagnostics is not None:
        lines.append("")
        lines.append(f"Mode: {result.mode}")
        if result.claims:
            lines.append("Claims:")
            lines.extend(f"  - {claim.text} {claim.chunk_ids}" for claim in result.claims)
        lines.extend(format_diagnostics(result.diagnostics, result.timings_ms))
    elif debug:
        context = set(result.context_chunk_ids)
        lines.append("")
        lines.append(
            f"--- Retrieval debug: {len(result.retrieved)} retrieved, "
            f"{len(result.context_chunk_ids)} given to the model ---"
        )
        for hit in result.retrieved:
            marker = "*" if hit.chunk_id in context else " "
            lines.append(f"{marker}{hit.rank:>3}. score={hit.score:.4f}  {hit.chunk_id}  {_location(hit)}")
        if result.claims:
            lines.append("Claims:")
            lines.extend(f"  - {claim.text} {claim.chunk_ids}" for claim in result.claims)
        if result.token_usage:
            usage = result.token_usage
            lines.append(
                f"Tokens: input={usage.input_tokens} output={usage.output_tokens} total={usage.total_tokens}"
            )
        lines.append("Timings (ms): " + ", ".join(f"{k}={v}" for k, v in result.timings_ms.items()))
    return "\n".join(lines)


def _run_ask(args: argparse.Namespace) -> int:
    from atlasflow.rag.pipeline import answer_question  # imported lazily: pulls in LangChain

    result = answer_question(args.question, mode=_resolve_mode(args))
    print(format_answer(result, debug=args.debug))
    return 1 if result.error else 0


def _resolve_mode(args: argparse.Namespace) -> str:
    """An explicit ``--mode`` wins; otherwise use the configured ``RAG_MODE``."""
    return args.mode if args.mode else get_settings().rag_mode


def _run_retrieve(args: argparse.Namespace) -> int:
    settings = get_settings()
    try:
        question = validate_question(args.question, settings.max_query_chars)
    except InputValidationError as exc:
        print(f"Error [invalid_input]: {exc}")
        return 1
    if _resolve_mode(args) == "adaptive":
        from atlasflow.rag.adaptive import retrieve_adaptive  # imported lazily: pulls in BM25

        print(format_adaptive_retrieval(retrieve_adaptive(question, settings), full_text=args.full_text))
        return 0
    from atlasflow.retrieval.dense import retrieve_dense

    retrieval = retrieve_dense(question, settings)
    print(format_retrieval(retrieval.hits, full_text=args.full_text, stale=len(retrieval.stale_chunk_ids)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m atlasflow.cli", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    mode_help = "RAG configuration; defaults to the RAG_MODE setting (baseline unless configured otherwise)."
    ask = commands.add_parser("ask", help="Answer a question with grounded citations.")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=["baseline", "adaptive"], default=None, help=mode_help)
    ask.add_argument(
        "--debug", action="store_true", help="Show retrieval stages, claims, tokens and timings."
    )
    ask.set_defaults(handler=_run_ask)

    retrieve = commands.add_parser(
        "retrieve",
        help="Show retrieval results only (no generation). Adaptive mode skips assessment, retry and generation.",
    )
    retrieve.add_argument("question")
    retrieve.add_argument("--mode", choices=["baseline", "adaptive"], default=None, help=mode_help)
    retrieve.add_argument("--full-text", action="store_true", help="Print full chunk text.")
    retrieve.set_defaults(handler=_run_retrieve)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        settings = get_settings()
    except ValidationError as exc:
        fields = ", ".join(".".join(str(part) for part in e["loc"]) for e in exc.errors())
        print(f"Invalid configuration: check {fields}", file=sys.stderr)
        return 2
    configure_logging(settings.log_level)
    try:
        return args.handler(args)
    except (ConfigError, AtlasFlowError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line interface (manual validation; the Streamlit UI comes later).

    python -m atlasflow.cli retrieve "How long are audit logs kept?"
    python -m atlasflow.cli ask "How long are audit logs kept?" [--debug]

Both commands call OpenAI (and Pinecone), so they are run manually by the project owner.
"""

import argparse
import logging
import sys

from pydantic import ValidationError

from atlasflow.config import ConfigError, get_settings
from atlasflow.errors import AtlasFlowError
from atlasflow.logging_setup import configure_logging
from atlasflow.rag.guardrails import InputValidationError, validate_question
from atlasflow.schemas import AnswerResult, RetrievedChunk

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

    if debug:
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

    result = answer_question(args.question, mode=args.mode)
    print(format_answer(result, debug=args.debug))
    return 1 if result.error else 0


def _run_retrieve(args: argparse.Namespace) -> int:
    from atlasflow.retrieval.dense import retrieve_dense

    settings = get_settings()
    try:
        question = validate_question(args.question, settings.max_query_chars)
    except InputValidationError as exc:
        print(f"Error [invalid_input]: {exc}")
        return 1
    retrieval = retrieve_dense(question, settings)
    print(format_retrieval(retrieval.hits, full_text=args.full_text, stale=len(retrieval.stale_chunk_ids)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m atlasflow.cli", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="Answer a question with grounded citations (Baseline RAG).")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=["baseline"], default="baseline")
    ask.add_argument("--debug", action="store_true", help="Show retrieved chunks, claims, tokens and timings.")
    ask.set_defaults(handler=_run_ask)

    retrieve = commands.add_parser("retrieve", help="Show dense retrieval results only (no generation).")
    retrieve.add_argument("question")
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

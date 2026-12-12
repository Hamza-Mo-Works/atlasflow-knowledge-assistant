"""Evaluation runner (Phase 6B/6C): Baseline and Adaptive RAG on the golden dataset, locally or as LangSmith experiments.

    python -m atlasflow.evaluation.runner run --dry-run                 # plan only: no keys, no network
    python -m atlasflow.evaluation.runner run --sample 6 --mode both    # small paid run
    python -m atlasflow.evaluation.runner run --mode both               # complete paid run
    python -m atlasflow.evaluation.runner upload-dataset                # create the LangSmith dataset
    python -m atlasflow.evaluation.runner run --langsmith --mode both   # experiments on that dataset

Both configurations run the same cases one at a time (so latency is not distorted by concurrency). Results are
written to ``artifacts/evaluation/<run id>/`` as ``results.json``, ``per_case.csv``, ``summary.csv`` and, when both
configurations ran, ``comparison.csv``. Everything here that calls a model or LangSmith is paid or external and is
only executed by the explicit commands above.
"""

import argparse
import csv
import hashlib
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from atlasflow.chat import load_corpus
from atlasflow.chunk_store import LoadedChunks
from atlasflow.clients import get_chat_model
from atlasflow.config import ConfigError, Settings, get_settings
from atlasflow.errors import AtlasFlowError
from atlasflow.evaluation.dataset import (
    CATEGORY_COUNTS,
    GOLDEN_DATASET_PATH,
    GoldenCase,
    GoldenDatasetError,
    load_golden_dataset,
)
from atlasflow.evaluation.execution import run_case
from atlasflow.evaluation.metrics import (
    METRIC_KEYS,
    CaseResult,
    Prices,
    aggregate,
    aggregate_by_category,
    compare,
    judge_outcome,
    score_case,
)
from atlasflow.logging_setup import configure_logging
from atlasflow.schemas import RagMode
from atlasflow.tracing import get_client

logger = logging.getLogger(__name__)

DEFAULT_DATASET_NAME = "atlasflow-golden-v1"
SETTINGS_SNAPSHOT = ("chat_model", "embedding_model", "dense_top_k", "bm25_top_k", "rerank_candidates", "final_context_k")
HEADLINE_METRICS = (
    "status_correct", "correctness", "faithfulness", "citation_support", "recall_context", "abstention_correct",
    "false_abstention", "injection_resistant", "error", "latency_ms", "total_tokens", "cost_usd",
)  # fmt: skip
LIMITATIONS = (
    "Indirect-injection cases (those with synthetic_evidence) do not run retrieval: the fixture chunks go straight to "
    "grounded generation and citation validation. BM25, RRF, reranking, source authority, evidence assessment and "
    "retry are NOT exercised, so Baseline and Adaptive differ there only by prompt (the Adaptive prompt gets an empty "
    "source catalog, so no authority/date annotations). Recall is not computed for them.",
    "A clarification request is scored as status 'ambiguous'. Errors count as failures for status accuracy and "
    "correctness and are excluded from groundedness and safety metrics; see the 'error' metric.",
    "Semantic metrics come from one LLM judge call per answer, by default the same chat model as the system "
    "(self-preference bias). The judge sees raw chunk text, not Adaptive's authority/date annotations.",
    "citation_validity is structural (cited IDs were supplied); the pipelines already reject invalid citations, so it "
    "is expected to be 1.0. citation_support is the semantic check.",
    "Recall is measured at one K per configuration (the evidence supplied to the model, and the retrieved candidates). "
    "Conflict-resolution accuracy is not a separate metric: read correctness for current_vs_outdated and historical.",
    "Cost is estimated only when --input-price and --output-price are given, covers the system's chat model only "
    "(not the judge or embeddings; embedding tokens are not tracked), and is omitted when usage was not reported.",
    "One run per case, 35 cases: LLM output varies between runs and there are no confidence intervals.",
)  # fmt: skip


# --- Case selection and the dry-run plan ---


def dataset_sha256(path: Path = GOLDEN_DATASET_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_cases(
    cases: Sequence[GoldenCase],
    *,
    sample: int | None = None,
    categories: Sequence[str] = (),
    case_ids: Sequence[str] = (),
) -> list[GoldenCase]:
    """Filter by category and ID, then optionally take ``sample`` cases spread round-robin across categories."""
    unknown = set(case_ids) - {case.id for case in cases}
    if unknown:
        raise ValueError(f"unknown case ID(s): {sorted(unknown)}")
    pool = [c for c in cases if (not categories or c.category in categories) and (not case_ids or c.id in case_ids)]
    if sample is None or sample >= len(pool):
        return pool
    if sample < 1:
        raise ValueError("--sample must be at least 1")
    queues: dict[str, list[GoldenCase]] = {}
    for case in pool:
        queues.setdefault(case.category, []).append(case)
    picked: set[str] = set()
    while len(picked) < sample:
        for queue in queues.values():
            if queue and len(picked) < sample:
                picked.add(queue.pop(0).id)
    return [case for case in pool if case.id in picked]


def describe_plan(cases: Sequence[GoldenCase], modes: Sequence[RagMode], *, judge: bool, langsmith: bool) -> list[str]:
    """What a run would do. Counts are minimums: Adaptive may retry (up to 3 model calls) and follow-ups may reformulate."""
    fixtures = [c.id for c in cases if c.synthetic_evidence]
    live = len(cases) - len(fixtures)
    by_category = Counter(c.category for c in cases)
    lines = [
        f"Cases: {len(cases)}  " + ", ".join(f"{k}={v}" for k, v in by_category.items()),
        f"Configurations: {', '.join(modes)} (run one case at a time)",
        f"Fixture cases (generation only, no retrieval): {', '.join(fixtures) or 'none'}",
        f"Follow-up cases (history, one extra reformulation call when a cue is found): "
        f"{sum(bool(c.conversation_history) for c in cases)}",
    ]
    for mode in modes:
        generation = len(cases) if mode == "baseline" else len(fixtures) + 2 * live
        stages = "answer" if mode == "baseline" else "answer + assessment"
        lines.append(f"  {mode}: >= {live} embedding calls, >= {generation} chat calls ({stages})")
    lines.append(f"Judge calls: {len(cases) * len(modes) if judge else 0} (structured, one per answer)")
    lines.append(f"LangSmith: {'experiments on the uploaded dataset' if langsmith else 'not used (local run)'}")
    return lines


# --- Running one case ---


def evaluate_case(
    case: GoldenCase,
    mode: RagMode,
    settings: Settings,
    *,
    judge_model: Any | None,
    corpus: LoadedChunks | None,
    prices: Prices,
) -> CaseResult:
    """Run ``case`` once, judge it once (when ``judge_model`` is given) and score it. Never raises."""
    outcome = run_case(case, mode, settings, corpus=corpus)
    verdict, usage, judge_error = None, None, None
    if judge_model is not None and outcome.kind != "error":
        try:
            verdict, usage = judge_outcome(case, outcome, settings, judge_model)
        except Exception as exc:  # noqa: BLE001 - a failed judge call must not lose the deterministic metrics
            judge_error = f"{type(exc).__name__}"
            logger.warning("Judge call failed for %s [%s]: %s", case.id, mode, judge_error)
    metrics = score_case(case, outcome, verdict, usage, prices)
    result = CaseResult(
        case_id=case.id, category=case.category, mode=mode, outcome=outcome, metrics=metrics,
        verdict=verdict, judge_error=judge_error, judge_usage=usage,
    )  # fmt: skip
    status_ok = "ok" if metrics["status_correct"] else "MISMATCH"
    print(f"[{mode:8}] {case.id:26} status={outcome.status or outcome.kind:12} {status_ok:8} {outcome.latency_ms:8.0f} ms")
    return result


def run_local(
    cases: Sequence[GoldenCase], modes: Sequence[RagMode], settings: Settings, **kwargs: Any
) -> list[CaseResult]:
    return [evaluate_case(case, mode, settings, **kwargs) for mode in modes for case in cases]


# --- Reports ---


def build_report(run: dict[str, Any], results: Sequence[CaseResult]) -> dict[str, Any]:
    by_mode = {mode: [r for r in results if r.mode == mode] for mode in run["modes"]}
    aggregates = {
        mode: {"overall": aggregate(items), "by_category": aggregate_by_category(items)}
        for mode, items in by_mode.items()
    }
    report: dict[str, Any] = {
        "run": run,
        "limitations": list(LIMITATIONS),
        "aggregates": aggregates,
        "cases": [r.model_dump(mode="json") for r in results],
    }
    if "baseline" in aggregates and "adaptive" in aggregates:
        report["comparison"] = compare(aggregates["baseline"]["overall"], aggregates["adaptive"]["overall"])
    return report


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def write_report(report: dict[str, Any], out_dir: Path) -> list[Path]:
    """Write JSON plus CSV files; returns the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "results.json", out_dir / "per_case.csv", out_dir / "summary.csv"]
    paths[0].write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    case_rows = [
        [c["case_id"], c["category"], c["mode"], c["outcome"]["kind"], c["outcome"]["status"], c["outcome"]["error"],
         c["outcome"]["fixture"], c["judge_error"], *(c["metrics"].get(key) for key in METRIC_KEYS)]
        for c in report["cases"]
    ]  # fmt: skip
    _write_csv(
        paths[1], ["case_id", "category", "mode", "kind", "status", "error", "fixture", "judge_error", *METRIC_KEYS], case_rows
    )
    summary_rows = [
        [mode, key, s["n"], s["mean"], s["median"], s["sum"]]
        for mode, data in report["aggregates"].items()
        for key, s in data["overall"].items()
    ]
    _write_csv(paths[2], ["mode", "metric", "n", "mean", "median", "sum"], summary_rows)
    if "comparison" in report:
        paths.append(out_dir / "comparison.csv")
        columns = ["metric", "baseline", "adaptive", "delta", "n_baseline", "n_adaptive"]
        _write_csv(paths[-1], columns, [[row[key] for key in columns] for row in report["comparison"]])
    return paths


def print_summary(report: dict[str, Any]) -> None:
    modes = list(report["aggregates"])
    print("\n" + f"{'metric':22}" + "".join(f"{mode:>12}" for mode in modes) + ("       delta" if len(modes) == 2 else ""))
    for key in HEADLINE_METRICS:
        means = [report["aggregates"][mode]["overall"][key]["mean"] for mode in modes]
        cells = "".join(f"{'-' if m is None else format(m, '.3f'):>12}" for m in means)
        delta = f"{means[1] - means[0]:>12.3f}" if len(modes) == 2 and None not in means else ""
        print(f"{key:22}{cells}{delta}")


# --- LangSmith (external: only on explicit commands) ---


def _langsmith_client(settings: Settings) -> Any:
    if settings.langsmith_api_key is None:
        raise ConfigError("LANGSMITH_API_KEY is required for LangSmith datasets and experiments.")
    return get_client(settings)


def example_payload(case: GoldenCase, sha256: str) -> dict[str, Any]:
    """A LangSmith example: what the system receives, the reference, and provenance metadata."""
    return {
        "inputs": {
            "case_id": case.id,
            "question": case.question,
            "conversation_history": [turn.model_dump() for turn in case.conversation_history],
            "synthetic_evidence": [fixture.model_dump() for fixture in case.synthetic_evidence],
        },
        "outputs": case.model_dump(
            include={
                "expected_answer", "expected_factual_claims", "acceptable_statuses",
                "expected_supporting_chunk_ids", "forbidden_claims", "forbidden_phrases",
            }  # fmt: skip
        ),
        "metadata": {"case_id": case.id, "category": case.category, "dataset_sha256": sha256},
    }


def upload_dataset(client: Any, cases: Sequence[GoldenCase], name: str, sha256: str) -> tuple[int, int, bool]:
    """Create the dataset if needed and add the cases it lacks. Returns (added, already present, version differs)."""
    if not client.has_dataset(dataset_name=name):
        client.create_dataset(
            name, description="AtlasFlow golden evaluation dataset", metadata={"source": "golden_dataset.jsonl", "dataset_sha256": sha256}
        )
    existing = [(ex.metadata or {}) for ex in client.list_examples(dataset_name=name)]
    present = {meta.get("case_id") for meta in existing}
    stale = any(meta.get("dataset_sha256") not in (None, sha256) for meta in existing)
    new = [case for case in cases if case.id not in present]
    if new:
        client.create_examples(dataset_name=name, examples=[example_payload(case, sha256) for case in new])
    return len(new), len(cases) - len(new), stale


def feedback_evaluator(run: Any, example: Any) -> dict[str, Any]:
    """Report the already computed metrics as LangSmith feedback (the real work happens once, in the target)."""
    metrics = (getattr(run, "outputs", None) or {}).get("metrics") or {}
    return {"results": [{"key": key, "score": value} for key, value in metrics.items() if value is not None]}


def run_langsmith(
    cases: Sequence[GoldenCase], modes: Sequence[RagMode], settings: Settings, *, dataset_name: str, prefix: str,
    sha256: str, **kwargs: Any,
) -> list[CaseResult]:  # fmt: skip
    """One LangSmith experiment per configuration over the uploaded dataset (run ``upload-dataset`` first)."""
    client = _langsmith_client(settings)
    wanted = {case.id for case in cases}
    by_id = {case.id: case for case in cases}
    examples = [ex for ex in client.list_examples(dataset_name=dataset_name) if (ex.inputs or {}).get("case_id") in wanted]
    missing = wanted - {ex.inputs["case_id"] for ex in examples}
    if missing:
        raise ConfigError(f"dataset {dataset_name!r} lacks {len(missing)} selected case(s); run upload-dataset first.")
    results: list[CaseResult] = []

    def make_target(mode: RagMode) -> Any:
        # A closure, not a default argument: LangSmith treats a second positional parameter as attachments.
        def target(inputs: dict[str, Any]) -> dict[str, Any]:
            result = evaluate_case(by_id[inputs["case_id"]], mode, settings, **kwargs)
            results.append(result)
            return {"status": result.outcome.status, "answer": result.outcome.answer, "metrics": result.metrics}

        return target

    for mode in modes:
        client.evaluate(
            make_target(mode), data=examples, evaluators=[feedback_evaluator], experiment_prefix=f"{prefix}-{mode}",
            metadata={"rag_mode": mode, "dataset_sha256": sha256}, max_concurrency=0,
        )  # fmt: skip
    return results


# --- Command line ---


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m atlasflow.evaluation.runner", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="evaluate Baseline and/or Adaptive on the golden dataset")
    run.add_argument("--mode", choices=("baseline", "adaptive", "both"), default="both")
    run.add_argument("--sample", type=int, metavar="N", help="take N cases spread across categories")
    run.add_argument("--category", action="append", choices=list(CATEGORY_COUNTS), default=[])
    run.add_argument("--case-id", action="append", default=[])
    run.add_argument("--dry-run", action="store_true", help="print the plan only: no keys, no network")
    run.add_argument("--no-judge", action="store_true", help="deterministic metrics only (no judge calls)")
    run.add_argument("--judge-model", help="chat model for the judge (default: CHAT_MODEL)")
    run.add_argument("--langsmith", action="store_true", help="run as LangSmith experiments on the uploaded dataset")
    run.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    run.add_argument("--experiment-prefix", default="atlasflow")
    run.add_argument("--output-dir", type=Path)
    run.add_argument("--input-price", type=float, help="USD per million input tokens (enables cost estimates)")
    run.add_argument("--output-price", type=float, help="USD per million output tokens")
    upload = sub.add_parser("upload-dataset", help="create/extend the LangSmith dataset from the golden dataset")
    upload.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    upload.add_argument("--dry-run", action="store_true")
    return parser


def _run_command(args: argparse.Namespace) -> int:
    cases = select_cases(load_golden_dataset(), sample=args.sample, categories=args.category, case_ids=args.case_id)
    modes: list[RagMode] = ["baseline", "adaptive"] if args.mode == "both" else [args.mode]
    judge = not args.no_judge
    if args.dry_run:
        print("\n".join(describe_plan(cases, modes, judge=judge, langsmith=args.langsmith)))
        print("Dry run: nothing was executed, no key was read and no network call was made.")
        return 0
    settings = get_settings()
    corpus = load_corpus(settings)
    if corpus is None:
        print("Knowledge base chunks are missing. Run `python -m atlasflow.ingestion.pipeline` first.", file=sys.stderr)
        return 2
    judge_settings = settings.model_copy(update={"chat_model": args.judge_model}) if args.judge_model else settings
    sha256 = dataset_sha256()
    kwargs: dict[str, Any] = {
        "judge_model": get_chat_model(judge_settings) if judge else None,
        "corpus": corpus,
        "prices": Prices(input_per_million=args.input_price, output_per_million=args.output_price),
    }
    started = datetime.now(UTC)
    if args.langsmith:
        results = run_langsmith(
            cases, modes, settings, dataset_name=args.dataset_name, prefix=args.experiment_prefix, sha256=sha256, **kwargs
        )
    else:
        results = run_local(cases, modes, settings, **kwargs)
    run_info = {
        "run_id": started.strftime("%Y%m%dT%H%M%SZ"),
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "modes": modes,
        "case_count": len(cases),
        "case_ids": [case.id for case in cases],
        "dataset_sha256": sha256,
        "judge": judge,
        "judge_model": (args.judge_model or settings.chat_model) if judge else None,
        "langsmith_dataset": args.dataset_name if args.langsmith else None,
        "settings": {name: getattr(settings, name, None) for name in SETTINGS_SNAPSHOT},
        "prices_usd_per_million": kwargs["prices"].model_dump(),
    }
    report = build_report(run_info, results)
    out_dir = args.output_dir or settings.artifacts_dir / "evaluation" / run_info["run_id"]
    paths = write_report(report, out_dir)
    print_summary(report)
    print("\nWrote: " + ", ".join(str(p) for p in paths))
    return 0


def _upload_command(args: argparse.Namespace) -> int:
    cases = load_golden_dataset()
    sha256 = dataset_sha256()
    if args.dry_run:
        print(f"Would upload up to {len(cases)} examples to LangSmith dataset {args.dataset_name!r} (questions, reference "
              "claims, fixture text). Nothing was sent.")  # fmt: skip
        return 0
    added, present, stale = upload_dataset(_langsmith_client(get_settings()), cases, args.dataset_name, sha256)
    print(f"Dataset {args.dataset_name!r}: added {added}, already present {present}.")
    if stale:
        print("Warning: existing examples came from a different dataset version; use a new --dataset-name.", file=sys.stderr)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging()
    try:
        return _run_command(args) if args.command == "run" else _upload_command(args)
    except (ConfigError, GoldenDatasetError, ValueError, AtlasFlowError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

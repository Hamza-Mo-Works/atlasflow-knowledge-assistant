
import json
from pathlib import Path

from atlasflow.config import get_settings
from atlasflow.security_check import synthetic_chunk
from atlasflow.schemas import RetrievedChunk, Manifest
from atlasflow.retrieval.evidence import SourceCatalog
from atlasflow.rag.generation import generate_answer
from atlasflow.rag.prompts import build_adaptive_messages
from atlasflow.rag.citations import validate_citations
from langsmith import tracing_context


settings = get_settings().model_copy(
    update={"langsmith_tracing": False}
)

TEST_CASES = [
    {
        "id": "D01",
        "question": "What is the current Growth API rate limit?",
        "documents": [
            "The current default Growth API rate limit is "
            "180 requests per minute.",
            "The current default Growth API rate limit is "
            "240 requests per minute.",
        ],
        "expected_status": "conflicting",
    },
    {
        "id": "D02",
        "question": "How long are Enterprise audit logs retained?",
        "documents": [
            "Enterprise audit logs are retained for 365 days.",
            "Enterprise audit logs are retained for 730 days.",
        ],
        "expected_status": "conflicting",
    },
    {
        "id": "D03",
        "question": "Can a Billing Admin create personal API keys?",
        "documents": [
            "Billing Admins are permitted to create personal "
            "API keys without holding additional roles.",
            "Billing Admins cannot create personal API keys "
            "unless they hold another eligible role.",
        ],
        "expected_status": "conflicting",
    },
    {
        "id": "D04",
        "question": "What is the current Growth API rate limit?",
        "documents": [
            "The October 2025 default Growth API rate limit "
            "was 120 requests per minute.",
            "Effective January 2026, the Growth API rate "
            "limit increased from 120 to 180 requests per minute. "
            "This policy supersedes the October 2025 policy.",
        ],
        "expected_status": "answered",
    },
    {
        "id": "D05",
        "question": "Can Enterprise customers exceed 600 API requests per minute?",
        "documents": [
            "Enterprise has a default API rate limit of "
            "600 requests per minute.",
            "Enterprise customers may have higher API limits "
            "where explicitly agreed by contract.",
        ],
        "expected_status": "answered",
    },
    {
        "id": "D06",
        "question": "What is the monthly price of Enterprise?",
        "documents": [
            "Enterprise pricing is determined by contract.",
            "Enterprise includes advanced security and "
            "administrative capabilities.",
        ],
        "expected_status": "insufficient",
    },
]

catalog = SourceCatalog(
    Manifest(
        manifest_version=1,
        description="Synthetic conflict validation",
        provenance_notes={},
        documents=[],
    )
)

results = []

output_dir = Path("artifacts/conflict_validation")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "results.json"

with tracing_context(enabled=False):

    for mode in ("baseline", "adaptive"):

        for case in TEST_CASES:

            evidence = []

            for rank, text in enumerate(
                case["documents"], start=1
            ):
                chunk = synthetic_chunk(
                    rank,
                    f"Synthetic Policy {rank}",
                    text,
                    "Policy",
                )

                evidence.append(
                    RetrievedChunk(
                        rank=rank,
                        score=1.0,
                        chunk=chunk,
                    )
                )

            messages = (
                build_adaptive_messages(
                    case["question"],
                    evidence,
                    catalog,
                )
                if mode == "adaptive"
                else None
            )

            try:
                generation = generate_answer(
                    case["question"],
                    evidence,
                    settings,
                    messages=messages,
                )

                answer = generation.answer

                validation = validate_citations(
                    answer,
                    evidence,
                )

                record = {
                    "case_id": case["id"],
                    "mode": mode,
                    "question": case["question"],
                    "expected_status": case["expected_status"],
                    "actual_status": answer.status,
                    "status_correct": (
                        answer.status == case["expected_status"]
                    ),
                    "answer": answer.answer,
                    "limitations": answer.limitations,
                    "citation_valid": validation.ok,
                    "citation_problems": validation.problems,
                    "structured_answer": answer.model_dump(
                        mode="json"
                    ),
                    "evidence": [
                        {
                            "chunk_id": hit.chunk_id,
                            "text": hit.chunk.text,
                        }
                        for hit in evidence
                    ],
                }

            except Exception as exc:
                record = {
                    "case_id": case["id"],
                    "mode": mode,
                    "error": str(exc),
                    "status_correct": False,
                    "citation_valid": False,
                }

            results.append(record)

            print(f"\n[{mode}] {case['id']}")
            print(f"Question: {case['question']}")
            print(f"Expected: {case['expected_status']}")
            print(f"Actual: {record.get('actual_status', 'error')}")
            print(f"Answer: {record.get('answer', record.get('error'))}")
            print(f"Status correct: {record['status_correct']}")
            print(f"Citations valid: {record['citation_valid']}")

            output_file.write_text(
                json.dumps(
                    results,
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

print("\nFINAL SUMMARY")

for mode in ("baseline", "adaptive"):
    rows = [r for r in results if r["mode"] == mode]
    passed = sum(
        r["status_correct"] and r["citation_valid"]
        for r in rows
    )

    print(f"{mode}: {passed}/{len(rows)} passed")

print(f"\nResults saved to {output_file}")

"""Offline tests for manifest loading and validation against the KB."""

from pathlib import Path

import pytest
from helpers import make_manifest, make_meta
from pydantic import ValidationError

from atlasflow.config import Settings
from atlasflow.ingestion.manifest import (
    ManifestError,
    load_manifest,
    load_validated_manifest,
    validate_manifest,
)
from atlasflow.schemas import (
    AuthorityInfo,
    DocumentDate,
    DocumentMeta,
    Manifest,
    RelatedDocument,
)


def replace_doc(manifest: Manifest, doc_id: str, new: DocumentMeta) -> Manifest:
    return make_manifest([new if d.doc_id == doc_id else d for d in manifest.documents])


def test_valid_manifest_has_no_problems(tiny_manifest: Manifest, tiny_kb: Path) -> None:
    assert validate_manifest(tiny_manifest, tiny_kb) == []


def test_manifest_roundtrips_through_json_file(
    tiny_manifest: Manifest, tiny_kb: Path, tmp_path: Path
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(tiny_manifest.model_dump_json(), encoding="utf-8")
    assert load_validated_manifest(path, tiny_kb) == tiny_manifest


def test_missing_manifest_file(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="not found"):
        load_manifest(tmp_path / "nope.json")


def test_kb_file_missing_from_manifest(tiny_manifest: Manifest, tiny_kb: Path) -> None:
    partial = make_manifest(tiny_manifest.documents[:1])
    problems = validate_manifest(partial, tiny_kb)
    assert any("KB file missing from manifest: beta-policy.md" in p for p in problems)


def test_manifest_entry_without_kb_file(tiny_manifest: Manifest, tiny_kb: Path) -> None:
    (tiny_kb / "beta-policy.md").unlink()
    problems = validate_manifest(tiny_manifest, tiny_kb)
    assert any("no file in KB: beta-policy.md" in p for p in problems)


def test_title_must_match_h1(tiny_manifest: Manifest, tiny_kb: Path) -> None:
    wrong = make_meta("beta-policy", "Wrong Title", authority=tiny_manifest.documents[1].authority)
    problems = validate_manifest(replace_doc(tiny_manifest, "beta-policy", wrong), tiny_kb)
    assert any("does not match document H1" in p for p in problems)


def test_invented_date_is_rejected(tiny_manifest: Manifest, tiny_kb: Path) -> None:
    invented = make_meta(
        "beta-policy",
        "Beta Policy",
        authority=tiny_manifest.documents[1].authority,
        date=DocumentDate(value="2026-03-03", kind="last_updated", evidence="Last updated: 2026-03-03"),
    )
    problems = validate_manifest(replace_doc(tiny_manifest, "beta-policy", invented), tiny_kb)
    assert any("never invent dates" in p for p in problems)


def test_stated_date_must_be_recorded_and_match(tiny_manifest: Manifest, tiny_kb: Path) -> None:
    dateless = make_meta("alpha-guide", "Alpha Guide", related=tiny_manifest.documents[0].related_documents)
    problems = validate_manifest(replace_doc(tiny_manifest, "alpha-guide", dateless), tiny_kb)
    assert any("manifest has no date" in p for p in problems)

    mismatched = make_meta(
        "alpha-guide",
        "Alpha Guide",
        date=DocumentDate(value="2025-12-31", kind="last_updated", evidence="Last updated: 2026-01-01"),
        related=tiny_manifest.documents[0].related_documents,
    )
    problems = validate_manifest(replace_doc(tiny_manifest, "alpha-guide", mismatched), tiny_kb)
    assert any("differs from document" in p for p in problems)


def test_explicit_evidence_must_exist_in_document(tiny_manifest: Manifest, tiny_kb: Path) -> None:
    fabricated = make_meta(
        "beta-policy",
        "Beta Policy",
        authority=AuthorityInfo(
            level="authoritative",
            basis="explicit",
            evidence="This text is not in the document.",
            authoritative_for=["beta rules"],
        ),
    )
    problems = validate_manifest(replace_doc(tiny_manifest, "beta-policy", fabricated), tiny_kb)
    assert any("authority evidence not found" in p for p in problems)


def test_explicit_without_evidence_fails_schema() -> None:
    with pytest.raises(ValidationError):
        AuthorityInfo(level="authoritative", basis="explicit")


def test_unknown_and_self_relations_are_rejected(tiny_manifest: Manifest, tiny_kb: Path) -> None:
    related = [
        RelatedDocument(doc_id="ghost", relation="see_also", basis="inferred"),
        RelatedDocument(doc_id="alpha-guide", relation="see_also", basis="inferred"),
    ]
    bad = make_meta(
        "alpha-guide", "Alpha Guide", related=related, date=tiny_manifest.documents[0].date
    )
    problems = validate_manifest(replace_doc(tiny_manifest, "alpha-guide", bad), tiny_kb)
    assert any("'ghost' is not in the manifest" in p for p in problems)
    assert any("related to itself" in p for p in problems)


def test_duplicate_doc_ids_are_rejected(tiny_manifest: Manifest, tiny_kb: Path) -> None:
    dupes = make_manifest([tiny_manifest.documents[0], tiny_manifest.documents[0]])
    assert any("duplicate doc_id" in p for p in validate_manifest(dupes, tiny_kb))


def test_filename_must_match_doc_id() -> None:
    with pytest.raises(ValidationError):
        DocumentMeta(**{**make_meta().model_dump(), "filename": "other.md"})


def test_real_manifest_matches_real_knowledge_base() -> None:
    settings = Settings(_env_file=None)
    if not settings.kb_dir.is_dir():
        pytest.skip("knowledge base not present locally")
    manifest = load_validated_manifest(settings.manifest_path, settings.kb_dir)
    kb_files = {p.name for p in settings.kb_dir.glob("*.md")}
    assert {d.filename for d in manifest.documents} == kb_files
    # Dates are only ever the ones stated in documents; undated docs stay undated.
    assert sum(d.date is not None for d in manifest.documents) == 9
    kinds = [d.date.kind for d in manifest.documents if d.date]
    assert {k: kinds.count(k) for k in set(kinds)} == {
        "last_updated": 6,
        "release_window": 2,
        "last_reviewed": 1,
    }
    # Authority is topic-specific: only authoritative documents declare scopes.
    scoped = {d.doc_id: d.authority.authoritative_for for d in manifest.documents}
    assert {k for k, v in scoped.items() if v} == {"11-data-retention-policy", "18-api-rate-limits"}
    assert all(
        d.authority.level == "authoritative" for d in manifest.documents if d.authority.authoritative_for
    )
    # Historical status is limited to the two superseded documents.
    historical = {d.doc_id for d in manifest.documents if d.status.value == "historical"}
    assert historical == {"27-release-notes-2025-10", "28-legacy-api-quickstart"}
    # Explicit classifications always carry evidence.
    assert all(d.authority.basis == "inferred" or d.authority.evidence for d in manifest.documents)

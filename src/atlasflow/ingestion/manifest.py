"""Load and validate the curated document metadata manifest.

The manifest is hand-curated and version-controlled. Validation checks it
against the knowledge base so that nothing marked explicit can be invented:
- every KB document has exactly one manifest entry (and vice versa);
- titles equal the document's H1;
- dates equal the date line stated in the document (and exist only if stated);
- every explicit evidence quote appears verbatim in the source document.
"""

import re
from pathlib import Path

from pydantic import ValidationError

from atlasflow.ingestion.chunking import extract_title
from atlasflow.schemas import DocumentMeta, Manifest

_DATE_LINE_RE = re.compile(
    r"^_(Last updated|Release window|Last reviewed):\s*(\d{4}-\d{2}(?:-\d{2})?)_\s*$",
    re.MULTILINE,
)
_DATE_KINDS = {
    "Last updated": "last_updated",
    "Release window": "release_window",
    "Last reviewed": "last_reviewed",
}
_QUOTE_TRANSLATION = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


class ManifestError(ValueError):
    """Raised when the manifest is malformed or inconsistent with the KB."""


def load_manifest(path: Path) -> Manifest:
    """Parse the manifest file (schema validation only)."""
    try:
        return Manifest.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ManifestError(f"Manifest not found: {path}") from exc
    except ValidationError as exc:
        raise ManifestError(f"Manifest schema errors:\n{exc}") from exc


def _normalize(text: str) -> str:
    """Normalize text so quotes can be matched despite markdown emphasis."""
    text = text.translate(_QUOTE_TRANSLATION)
    text = re.sub(r"[*_`]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _quote_in(quote: str, text: str) -> bool:
    return _normalize(quote) in _normalize(text)


def _check_document(meta: DocumentMeta, text: str) -> list[str]:
    problems: list[str] = []
    label = meta.doc_id

    h1 = extract_title(text)
    if h1 != meta.title:
        problems.append(f"{label}: title {meta.title!r} does not match document H1 {h1!r}")

    match = _DATE_LINE_RE.search(text)
    if match:
        file_kind, file_value = _DATE_KINDS[match.group(1)], match.group(2)
        if meta.date is None:
            problems.append(f"{label}: document states {file_value} but manifest has no date")
        elif (meta.date.kind, meta.date.value) != (file_kind, file_value):
            problems.append(
                f"{label}: manifest date {meta.date.kind}={meta.date.value} differs from "
                f"document {file_kind}={file_value}"
            )
    elif meta.date is not None:
        problems.append(f"{label}: manifest date is not stated in the document (never invent dates)")
    if meta.date is not None and not _quote_in(meta.date.evidence, text):
        problems.append(f"{label}: date evidence not found in document")

    quoted = [("authority", meta.authority.evidence), ("status", meta.status.evidence)]
    quoted += [(f"relation->{rel.doc_id}", rel.evidence) for rel in meta.related_documents]
    for field, quote in quoted:
        if quote and not _quote_in(quote, text):
            problems.append(f"{label}: {field} evidence not found in document: {quote!r}")
    return problems


def validate_manifest(manifest: Manifest, kb_dir: Path) -> list[str]:
    """Return a list of problems (empty when the manifest is consistent)."""
    problems: list[str] = []
    kb_files = {p.name: p for p in kb_dir.glob("*.md")}
    entries = {doc.filename: doc for doc in manifest.documents}

    ids = [doc.doc_id for doc in manifest.documents]
    problems += [f"duplicate doc_id: {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    problems += [f"manifest entry has no file in KB: {n}" for n in sorted(set(entries) - set(kb_files))]
    problems += [f"KB file missing from manifest: {n}" for n in sorted(set(kb_files) - set(entries))]

    known_ids = set(ids)
    for filename in sorted(set(entries) & set(kb_files)):
        meta = entries[filename]
        text = kb_files[filename].read_text(encoding="utf-8")
        problems += _check_document(meta, text)
        for rel in meta.related_documents:
            if rel.doc_id not in known_ids:
                problems.append(f"{meta.doc_id}: related doc {rel.doc_id!r} is not in the manifest")
            elif rel.doc_id == meta.doc_id:
                problems.append(f"{meta.doc_id}: document is related to itself")
    return problems


def load_validated_manifest(path: Path, kb_dir: Path) -> Manifest:
    """Load the manifest and verify it against the knowledge base."""
    manifest = load_manifest(path)
    problems = validate_manifest(manifest, kb_dir)
    if problems:
        raise ManifestError("Manifest validation failed:\n- " + "\n- ".join(problems))
    return manifest

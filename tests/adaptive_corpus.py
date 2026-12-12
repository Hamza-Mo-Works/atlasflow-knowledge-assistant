"""A small corpus that mirrors the shapes found in the real knowledge base (not its content):
a historical release-notes document superseded by an authoritative reference, a summary page that
defers to an authoritative policy, nested sections, exception sections, and unrelated filler so
document frequencies behave like they do in a larger corpus."""

from atlasflow.chunk_store import LoadedChunks
from atlasflow.retrieval.evidence import SourceCatalog
from atlasflow.schemas import AuthorityInfo, Chunk, RelatedDocument
from helpers import make_chunk, make_manifest, make_meta

OLD_RELEASE = "doc-01:c000"  # historical: Growth limit was 120
LIMITS_INTRO = "doc-02:c000"  # authoritative reference, intro
LIMITS_DEFAULTS = "doc-02:c001"  # Growth 180 / Enterprise 600
LIMITS_GROWTH = "doc-02:c002"  # H3 under "Default limits by plan"
LIMITS_NOTES = "doc-02:c003"  # contractual overrides / exceptions
PRICING_AUDIT = "doc-03:c000"  # summary page that defers to the retention policy
RETENTION_AUDIT = "doc-04:c000"  # authoritative for audit retention
RETENTION_OVERRIDES = "doc-04:c001"
SLACK = "doc-05:c000"
SSO = "doc-06:c000"
REFUNDS = "doc-07:c000"
WEBHOOKS = "doc-08:c000"

LIMITS_SCOPE = "current default API rate limits by plan"
RETENTION_SCOPE = "audit event history retention"


def build_chunks() -> list[Chunk]:
    chunks = [
        make_chunk(
            1, 0, title="Release Notes October 2025", status="historical", authority_level="historical",
            doc_date="2025-10-07", section_path=["Release Notes October 2025", "API limit update"],
            text="The Growth plan API rate limit is 120 requests per minute.",
        ),
        make_chunk(
            2, 0, title="API Rate Limits", authority_level="authoritative", authoritative_for=[LIMITS_SCOPE],
            doc_date="2026-01-15", section_path=["API Rate Limits"],
            text="This page is the authoritative source for current API rate limits unless a contract states otherwise.",
        ),
        make_chunk(
            2, 1, title="API Rate Limits", authority_level="authoritative", authoritative_for=[LIMITS_SCOPE],
            doc_date="2026-01-15", section_path=["API Rate Limits", "Default limits by plan"],
            text="The Growth plan default API rate limit is 180 requests per minute. "
            "The Enterprise plan default is 600 requests per minute.",
        ),
        make_chunk(
            2, 2, title="API Rate Limits", authority_level="authoritative", authoritative_for=[LIMITS_SCOPE],
            doc_date="2026-01-15", section_path=["API Rate Limits", "Default limits by plan", "Growth"],
            text="Growth burst allowance is 30 requests per second.",
        ),
        make_chunk(
            2, 3, title="API Rate Limits", authority_level="authoritative", authoritative_for=[LIMITS_SCOPE],
            doc_date="2026-01-15", section_path=["API Rate Limits", "Notes"],
            text="Contractual overrides can change these API rate limits unless the contract states otherwise.",
        ),
        make_chunk(
            3, 0, title="Plans and Pricing", authority_level="summary",
            section_path=["Plans and Pricing", "Audit history"],
            text="Enterprise includes extended audit history. Use the retention policy for exact periods.",
        ),
        make_chunk(
            4, 0, title="Data Retention Policy", authority_level="authoritative",
            authoritative_for=[RETENTION_SCOPE], doc_date="2026-02-03",
            section_path=["Data Retention Policy", "Audit event history"],
            text="Audit event history is retained for 365 days on Enterprise plans.",
        ),
        make_chunk(
            4, 1, title="Data Retention Policy", authority_level="authoritative",
            authoritative_for=[RETENTION_SCOPE], doc_date="2026-02-03",
            section_path=["Data Retention Policy", "Contractual overrides"],
            text="Enterprise contracts may override audit retention periods.",
        ),
        make_chunk(5, 0, text="Slack notifications can be sent to any public channel.", title="Slack Integration"),
        make_chunk(6, 0, text="Single sign-on supports SAML and OpenID Connect providers.", title="Single Sign On"),
        make_chunk(7, 0, text="Refunds are available within 14 days of purchase.", title="Refund Policy"),
        make_chunk(8, 0, text="Webhooks are retried five times with exponential backoff.", title="Webhooks"),
    ]
    # Unrelated filler so rare terms are "distinctive" and common ones ("plan", "api") are generic,
    # as in the real corpus.
    chunks += [
        make_chunk(20 + i // 10, i % 10, text=f"Unrelated filler paragraph number {i} about the plan and the API.", title=f"Filler {i // 10}")
        for i in range(60)
    ]
    return chunks


def build_catalog() -> SourceCatalog:
    limits = AuthorityInfo(
        level="authoritative", basis="explicit", evidence="This page is the authoritative source.",
        authoritative_for=[LIMITS_SCOPE],
    )
    retention = AuthorityInfo(
        level="authoritative", basis="explicit", evidence="This section is the authoritative source.",
        authoritative_for=[RETENTION_SCOPE],
    )
    return SourceCatalog(
        make_manifest(
            [
                make_meta(
                    "doc-01", "Release Notes October 2025", status="historical",
                    related=[RelatedDocument(doc_id="doc-02", relation="superseded_by", basis="inferred")],
                ),
                make_meta(
                    "doc-02", "API Rate Limits", authority=limits,
                    related=[
                        RelatedDocument(
                            doc_id="doc-01", relation="authoritative_over", basis="explicit", evidence="x"
                        )
                    ],
                ),
                make_meta(
                    "doc-03", "Plans and Pricing",
                    related=[
                        RelatedDocument(doc_id="doc-04", relation="defers_to", basis="inferred"),
                        RelatedDocument(doc_id="doc-05", relation="see_also", basis="inferred"),
                    ],
                ),
                make_meta(
                    "doc-04", "Data Retention Policy", authority=retention,
                    related=[RelatedDocument(doc_id="doc-03", relation="authoritative_over", basis="inferred")],
                ),
                make_meta("doc-05", "Slack Integration"),
            ]
        )
    )


def loaded(chunks: list[Chunk]) -> LoadedChunks:
    return LoadedChunks(chunks, "test-hash", None, {c.chunk_id: c for c in chunks})

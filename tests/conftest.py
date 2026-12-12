"""Shared offline test fixtures (no network, no real .env)."""

from collections.abc import Callable
from pathlib import Path

import pytest
from helpers import ALPHA_MD, BETA_MD, make_manifest, make_meta

from atlasflow.config import Settings
from atlasflow.schemas import AuthorityInfo, DocumentDate, Manifest, RelatedDocument


@pytest.fixture
def tiny_kb(tmp_path: Path) -> Path:
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "alpha-guide.md").write_text(ALPHA_MD, encoding="utf-8")
    (kb / "beta-policy.md").write_text(BETA_MD, encoding="utf-8")
    return kb


@pytest.fixture
def tiny_manifest() -> Manifest:
    return make_manifest(
        [
            make_meta(
                date=DocumentDate(
                    value="2026-01-01", kind="last_updated", evidence="Last updated: 2026-01-01"
                ),
                related=[
                    RelatedDocument(doc_id="beta-policy", relation="see_also", basis="inferred")
                ],
            ),
            make_meta(
                "beta-policy",
                "Beta Policy",
                authority=AuthorityInfo(
                    level="authoritative",
                    basis="explicit",
                    evidence="This page is the authoritative source for beta rules.",
                    authoritative_for=["beta rules"],
                ),
            ),
        ]
    )


@pytest.fixture
def settings_factory(tmp_path: Path) -> Callable[..., Settings]:
    def factory(**overrides: object) -> Settings:
        values: dict[str, object] = {
            "artifacts_dir": tmp_path / "artifacts",
            "tokenizer": "approx",
        }
        values.update(overrides)
        return Settings(_env_file=None, **values)  # type: ignore[arg-type]

    return factory

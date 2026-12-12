"""Offline tests for Reciprocal Rank Fusion."""

import pytest
from helpers import make_chunk

from atlasflow.retrieval.fusion import reciprocal_rank_fusion
from atlasflow.schemas import RetrievedChunk


def hits(*ids: str, scores: list[float] | None = None) -> list[RetrievedChunk]:
    scores = scores or [1.0 - 0.1 * i for i in range(len(ids))]
    return [
        RetrievedChunk(rank=i + 1, score=scores[i], chunk=make_chunk(int(cid), 0)) for i, cid in enumerate(ids)
    ]


def cid(number: int) -> str:
    return f"doc-{number:02d}:c000"


def test_rrf_score_is_sum_of_reciprocal_ranks_across_lists() -> None:
    fused = reciprocal_rank_fusion(hits("1", "2"), hits("2", "3"), rrf_k=60)
    by_id = {c.chunk_id: c for c in fused}
    assert by_id[cid(1)].rrf_score == pytest.approx(1 / 61)
    assert by_id[cid(2)].rrf_score == pytest.approx(1 / 62 + 1 / 61)  # dense rank 2, bm25 rank 1
    assert by_id[cid(3)].rrf_score == pytest.approx(1 / 62)
    assert [c.chunk_id for c in fused] == [cid(2), cid(1), cid(3)]
    assert [c.rrf_rank for c in fused] == [1, 2, 3]  # one-based


def test_candidates_are_deduplicated_and_keep_each_retrievers_rank_and_raw_score() -> None:
    fused = reciprocal_rank_fusion(hits("1", "2", scores=[0.91, 0.52]), hits("2", scores=[17.5]), rrf_k=60)
    assert len(fused) == 2
    two = next(c for c in fused if c.chunk_id == cid(2))
    assert (two.dense_rank, two.dense_score) == (2, 0.52)
    assert (two.bm25_rank, two.bm25_score) == (1, 17.5)
    one = next(c for c in fused if c.chunk_id == cid(1))
    assert one.bm25_rank is None and one.bm25_score is None


def test_raw_scores_never_influence_the_fused_score() -> None:
    huge = hits("1", "2", scores=[1e9, 1e-9])
    tiny = hits("1", "2", scores=[0.0, 0.0])
    assert [c.rrf_score for c in reciprocal_rank_fusion(huge, [], rrf_k=60)] == [
        c.rrf_score for c in reciprocal_rank_fusion(tiny, [], rrf_k=60)
    ]


def test_empty_lists_are_handled() -> None:
    assert reciprocal_rank_fusion([], [], rrf_k=60) == []
    only_dense = reciprocal_rank_fusion(hits("1", "2"), [], rrf_k=60)
    assert [c.chunk_id for c in only_dense] == [cid(1), cid(2)] and only_dense[0].bm25_rank is None
    only_sparse = reciprocal_rank_fusion([], hits("2", "1"), rrf_k=60)
    assert [c.chunk_id for c in only_sparse] == [cid(2), cid(1)] and only_sparse[0].dense_rank is None


def test_limit_truncates_after_fusion_and_ranks_stay_contiguous() -> None:
    fused = reciprocal_rank_fusion(hits("1", "2", "3"), hits("4", "5", "6"), rrf_k=60, limit=4)
    assert len(fused) == 4 and [c.rrf_rank for c in fused] == [1, 2, 3, 4]


def test_ties_are_broken_deterministically() -> None:
    # 1 and 2 swap ranks across the lists, so their fused scores are identical.
    first = reciprocal_rank_fusion(hits("1", "2"), hits("2", "1"), rrf_k=60)
    second = reciprocal_rank_fusion(hits("1", "2"), hits("2", "1"), rrf_k=60)
    assert first[0].rrf_score == first[1].rrf_score
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second] == [cid(1), cid(2)]  # better dense rank first


def test_duplicate_ids_within_one_list_use_the_first_occurrence() -> None:
    duplicated = hits("1", "1", "2")
    fused = reciprocal_rank_fusion(duplicated, [], rrf_k=60)
    assert [c.chunk_id for c in fused] == [cid(1), cid(2)]
    assert fused[1].dense_rank == 2 and fused[0].rrf_score == pytest.approx(1 / 61)


def test_rrf_k_changes_scores_and_must_be_positive() -> None:
    low = reciprocal_rank_fusion(hits("1"), [], rrf_k=1)[0].rrf_score
    high = reciprocal_rank_fusion(hits("1"), [], rrf_k=100)[0].rrf_score
    assert low == pytest.approx(1 / 2) and high == pytest.approx(1 / 101)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(hits("1"), [], rrf_k=0)

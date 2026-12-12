"""Reciprocal Rank Fusion of the dense and BM25 rankings.

    RRF score = sum over retrieval lists of 1 / (RRF_K + rank)     (rank is 1-based)

Only ranks enter the score, never the raw dense (cosine) or BM25 scores: those are on
incompatible scales. The raw scores and per-retriever ranks are kept on each candidate for
debugging. Candidates are deduplicated by canonical chunk ID, and ordering is deterministic.
"""

from collections.abc import Sequence

from atlasflow.schemas import FusedCandidate, RetrievedChunk


def _positions(hits: Sequence[RetrievedChunk]) -> dict[str, tuple[int, float]]:
    """chunk_id -> (1-based rank, raw score); the first occurrence of an ID wins."""
    positions: dict[str, tuple[int, float]] = {}
    for hit in hits:
        positions.setdefault(hit.chunk_id, (len(positions) + 1, hit.score))
    return positions


def reciprocal_rank_fusion(
    dense: Sequence[RetrievedChunk],
    sparse: Sequence[RetrievedChunk],
    *,
    rrf_k: int,
    limit: int | None = None,
) -> list[FusedCandidate]:
    """Fuse two best-first rankings; return up to ``limit`` candidates, best first.

    Either list may be empty. Ties in the fused score are broken by the better of the two
    retriever ranks, then the dense rank, then the chunk ID, so the order is reproducible.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    dense_pos, sparse_pos = _positions(dense), _positions(sparse)

    fused: list[FusedCandidate] = []
    for chunk_id in dict.fromkeys([*dense_pos, *sparse_pos]):
        dense_rank, dense_score = dense_pos.get(chunk_id, (None, None))
        sparse_rank, sparse_score = sparse_pos.get(chunk_id, (None, None))
        score = sum(1.0 / (rrf_k + rank) for rank in (dense_rank, sparse_rank) if rank is not None)
        fused.append(
            FusedCandidate(
                chunk_id=chunk_id,
                rrf_rank=0,  # assigned after sorting
                rrf_score=score,
                dense_rank=dense_rank,
                dense_score=dense_score,
                bm25_rank=sparse_rank,
                bm25_score=sparse_score,
            )
        )

    def order(candidate: FusedCandidate) -> tuple[float, int, int, str]:
        ranks = [r for r in (candidate.dense_rank, candidate.bm25_rank) if r is not None]
        dense_first = candidate.dense_rank if candidate.dense_rank is not None else 10**9
        return (-candidate.rrf_score, min(ranks), dense_first, candidate.chunk_id)

    fused.sort(key=order)
    kept = fused if limit is None else fused[:limit]
    return [candidate.model_copy(update={"rrf_rank": rank}) for rank, candidate in enumerate(kept, start=1)]

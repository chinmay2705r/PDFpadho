from __future__ import annotations

from dataclasses import dataclass

from src.config import MIN_SCORE, TOP_K
from src.splitter import Chunk
from src.vector_db import SearchResult, VectorDB, VectorDBError

STATUS_OK = "ok"
STATUS_NOT_FOUND = "not_found"
STATUS_EMPTY_QUERY = "empty_query"
STATUS_NO_INDEX = "no_index"
STATUS_ERROR = "error"


@dataclass
class RetrievalResult:
    """Outcome of a retrieval call, including status, message, and matched passages."""

    query: str
    status: str
    message: str
    results: list[SearchResult]
    best_score: float | None


def format_citation(chunk: Chunk) -> str:
    """Format a chunk's source reference as '(file_name, p. N)'."""
    return f"({chunk.file_name}, p. {chunk.page_number})"


def retrieve(
    db: VectorDB,
    query: str,
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
) -> RetrievalResult:
    """Search the vector index and return a status-tagged result without raising."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return RetrievalResult(
            query=query,
            status=STATUS_EMPTY_QUERY,
            message="Please type a question first.",
            results=[],
            best_score=None,
        )

    if not db.is_ready:
        return RetrievalResult(
            query=cleaned_query,
            status=STATUS_NO_INDEX,
            message="Please upload and index at least one PDF first.",
            results=[],
            best_score=None,
        )

    try:
        raw_results = db.search(cleaned_query, top_k)
    except VectorDBError as exc:
        return RetrievalResult(
            query=cleaned_query,
            status=STATUS_ERROR,
            message=str(exc),
            results=[],
            best_score=None,
        )

    best_score = max((item.score for item in raw_results), default=None)
    # Keep results in the highest-first order returned by VectorDB.search.
    kept = [item for item in raw_results if item.score >= min_score]

    if not kept:
        # Preserve best_score even when nothing clears the threshold so the UI can report it.
        return RetrievalResult(
            query=cleaned_query,
            status=STATUS_NOT_FOUND,
            message="I couldn't find this in the uploaded documents.",
            results=[],
            best_score=best_score,
        )

    return RetrievalResult(
        query=cleaned_query,
        status=STATUS_OK,
        message=f"Found {len(kept)} relevant passage(s).",
        results=kept,
        best_score=best_score,
    )

from __future__ import annotations

from dataclasses import dataclass

from src.pdf_loader import load_pdfs
from src.splitter import split_pages
from src.vector_db import SearchResult, VectorDB, VectorDBError


@dataclass
class IndexSummary:
    """Counts and warning messages produced when building a search index."""

    file_count: int
    page_count: int
    chunk_count: int
    skipped: list[str]


@dataclass
class PageGroup:
    """Search matches grouped under one PDF page, ordered for reading."""

    file_name: str
    page_number: int
    best_score: float
    results: list[SearchResult]


def build_index(files: list[tuple[str, object]], db: VectorDB) -> IndexSummary:
    """Load PDFs, split them into chunks, build the vector index, and save it."""
    pages, skipped = load_pdfs(files)
    if not pages:
        raise VectorDBError(
            "No readable text was found in the uploaded PDFs. "
            "Scanned PDFs need OCR, which this app does not support yet."
        )

    chunks = split_pages(pages)
    if not chunks:
        raise VectorDBError(
            "No searchable passages were found in the uploaded PDFs. "
            "The pages may contain too little text to index."
        )

    db.build(chunks)
    db.save()

    distinct_files = {page.file_name for page in pages}
    return IndexSummary(
        file_count=len(distinct_files),
        page_count=len(pages),
        chunk_count=len(chunks),
        skipped=skipped,
    )


def group_results_by_page(results: list[SearchResult]) -> list[PageGroup]:
    """Group matches by PDF page, best page first and chunks in reading order."""
    grouped: dict[tuple[str, int], list[SearchResult]] = {}
    for item in results:
        key = (item.chunk.file_name, item.chunk.page_number)
        grouped.setdefault(key, []).append(item)

    page_groups: list[PageGroup] = []
    for (file_name, page_number), items in grouped.items():
        # Sort by chunk_id inside each page so multiple passages read top to bottom.
        ordered_items = sorted(items, key=lambda entry: entry.chunk.chunk_id)
        best_score = max(entry.score for entry in ordered_items)
        page_groups.append(
            PageGroup(
                file_name=file_name,
                page_number=page_number,
                best_score=best_score,
                results=ordered_items,
            )
        )

    page_groups.sort(key=lambda group: group.best_score, reverse=True)
    return page_groups

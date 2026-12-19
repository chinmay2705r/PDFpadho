from __future__ import annotations

from dataclasses import dataclass
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.pdf_loader import PageText

# Drop very short fragments so headings or stray symbols do not pollute search results.
MIN_CHUNK_CHARS = 30


@dataclass
class Chunk:
    """One searchable text chunk tied to a single source file and PDF page."""

    chunk_id: int
    file_name: str
    page_number: int
    text: str


def clean_text(text: str) -> str:
    """Normalize extra whitespace in extracted PDF text."""
    # PDF text often has extra spaces and many blank lines that waste chunk space.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"^ +| +$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_pages(
    pages: list[PageText],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split each PDF page into overlapping chunks while preserving citation metadata."""
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})."
        )

    if not pages:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks: list[Chunk] = []
    next_chunk_id = 0

    # Split one page at a time so a chunk never mixes two pages and keeps an exact page_number.
    for page in pages:
        cleaned = clean_text(page.text)
        if not cleaned:
            continue

        for piece in splitter.split_text(cleaned):
            chunk_text = piece.strip()
            if len(chunk_text) < MIN_CHUNK_CHARS:
                continue

            chunks.append(
                Chunk(
                    chunk_id=next_chunk_id,
                    file_name=page.file_name,
                    page_number=page.page_number,
                    text=chunk_text,
                )
            )
            next_chunk_id += 1

    return chunks

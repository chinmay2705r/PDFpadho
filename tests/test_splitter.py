from __future__ import annotations

import pytest

from src.pdf_loader import PageText
from src.splitter import Chunk, MIN_CHUNK_CHARS, clean_text, split_pages


def _make_long_page_text(word_count: int = 500) -> str:
    """Build ~3000 characters of unique numbered words."""
    return " ".join(f"w{i:04d}" for i in range(1, word_count + 1))


def test_short_page_gives_one_chunk() -> None:
    text = "Short textbook paragraph. " * 8
    text = text[:200]
    page = PageText(file_name="physics.pdf", page_number=3, text=text)

    chunks = split_pages([page])

    assert len(chunks) == 1
    assert isinstance(chunks[0], Chunk)
    assert chunks[0].chunk_id == 0
    assert chunks[0].file_name == "physics.pdf"
    assert chunks[0].page_number == 3
    assert chunks[0].text == clean_text(text)


def test_long_page_is_split_within_size() -> None:
    long_text = _make_long_page_text(500)
    assert len(long_text) >= 2900
    page = PageText(file_name="algorithms.pdf", page_number=7, text=long_text)

    chunks = split_pages([page])

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 1000 for chunk in chunks)
    assert all(chunk.page_number == 7 for chunk in chunks)
    assert all(chunk.file_name == "algorithms.pdf" for chunk in chunks)


def test_chunks_overlap() -> None:
    page = PageText(
        file_name="algorithms.pdf",
        page_number=7,
        text=_make_long_page_text(500),
    )

    chunks = split_pages([page])

    assert len(chunks) >= 2
    last_word_of_first = chunks[0].text.split()[-1]
    assert last_word_of_first in chunks[1].text.split()


def test_clean_text_tidies_spacing() -> None:
    cleaned = clean_text("COMPUTER  NETWORKS\n\n\n\n\nLecture   Notes")

    assert "  " not in cleaned
    assert "\n\n\n" not in cleaned
    assert "COMPUTER NETWORKS" in cleaned
    assert "Lecture Notes" in cleaned


def test_empty_page_gives_no_chunks() -> None:
    blank_page = PageText(file_name="empty.pdf", page_number=1, text="   \n\n\t  \n  ")

    assert split_pages([blank_page]) == []
    assert split_pages([]) == []


def test_pages_keep_their_own_numbers_and_ids() -> None:
    pages = [
        PageText(
            file_name="book_a.pdf",
            page_number=1,
            text=" ".join(f"p1w{i:03d}" for i in range(40)),
        ),
        PageText(
            file_name="book_a.pdf",
            page_number=2,
            text=" ".join(f"p2w{i:03d}" for i in range(250)),
        ),
        PageText(
            file_name="book_b.pdf",
            page_number=5,
            text=" ".join(f"p5w{i:03d}" for i in range(40)),
        ),
    ]

    chunks = split_pages(pages)

    assert len(chunks) >= 4
    assert [chunk.chunk_id for chunk in chunks] == list(range(len(chunks)))

    for chunk in chunks:
        if "p1w" in chunk.text:
            assert chunk.file_name == "book_a.pdf"
            assert chunk.page_number == 1
        elif "p2w" in chunk.text:
            assert chunk.file_name == "book_a.pdf"
            assert chunk.page_number == 2
        elif "p5w" in chunk.text:
            assert chunk.file_name == "book_b.pdf"
            assert chunk.page_number == 5
        else:
            pytest.fail(f"Unexpected chunk content: {chunk.text!r}")


def test_tiny_chunks_are_dropped() -> None:
    tiny_text = "x" * (MIN_CHUNK_CHARS - 1)
    page = PageText(file_name="notes.pdf", page_number=1, text=tiny_text)

    assert split_pages([page]) == []


def test_bad_overlap_raises() -> None:
    page = PageText(file_name="notes.pdf", page_number=1, text="word " * 100)

    with pytest.raises(ValueError):
        split_pages([page], chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError):
        split_pages([page], chunk_size=100, chunk_overlap=120)

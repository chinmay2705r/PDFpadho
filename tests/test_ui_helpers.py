from __future__ import annotations

import io
from pathlib import Path
import re
import zlib

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.splitter import Chunk
from src.ui_helpers import IndexSummary, build_index, group_results_by_page
from src.vector_db import SearchResult, VectorDB, VectorDBError
from tests.test_pdf_loader import make_text_pdf

_FAKE_DIM = 64


def fake_embedder(texts: list[str]) -> np.ndarray:
    """Hash lowercase words into a 64-D L2-normalized float32 bag-of-words vector."""
    matrix = np.zeros((len(texts), _FAKE_DIM), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = zlib.crc32(word.encode("utf-8")) % _FAKE_DIM
            matrix[row_idx, bucket] += 1.0
        norm = float(np.linalg.norm(matrix[row_idx]))
        if norm > 0.0:
            matrix[row_idx] /= norm
    return np.ascontiguousarray(matrix, dtype=np.float32)


def _make_db(tmp_path: Path) -> VectorDB:
    return VectorDB(
        index_dir=str(tmp_path / "index"),
        model_name="fake-model",
        embedder=fake_embedder,
    )


def test_group_results_by_page_orders_groups_by_best_score() -> None:
    results = [
        SearchResult(
            chunk=Chunk(chunk_id=0, file_name="a.pdf", page_number=1, text="Page one."),
            score=0.40,
        ),
        SearchResult(
            chunk=Chunk(chunk_id=1, file_name="b.pdf", page_number=2, text="Page two."),
            score=0.85,
        ),
        SearchResult(
            chunk=Chunk(chunk_id=2, file_name="a.pdf", page_number=3, text="Page three first."),
            score=0.62,
        ),
        SearchResult(
            chunk=Chunk(chunk_id=3, file_name="a.pdf", page_number=3, text="Page three second."),
            score=0.30,
        ),
    ]

    groups = group_results_by_page(results)

    assert [(g.file_name, g.page_number) for g in groups] == [
        ("b.pdf", 2),
        ("a.pdf", 3),
        ("a.pdf", 1),
    ]
    assert [g.best_score for g in groups] == [0.85, 0.62, 0.40]


def test_group_keeps_reading_order_inside_page() -> None:
    results = [
        SearchResult(
            chunk=Chunk(chunk_id=5, file_name="notes.pdf", page_number=4, text="Later chunk."),
            score=0.80,
        ),
        SearchResult(
            chunk=Chunk(chunk_id=3, file_name="notes.pdf", page_number=4, text="Earlier chunk."),
            score=0.60,
        ),
    ]

    groups = group_results_by_page(results)

    assert len(groups) == 1
    assert [item.chunk.chunk_id for item in groups[0].results] == [3, 5]
    assert groups[0].best_score == 0.80


def test_build_index_counts_and_saves(tmp_path: Path) -> None:
    pdf_one = make_text_pdf(
        [
            "Unit one introduces photosynthesis using sunlight, water, and carbon dioxide.",
            "Unit two explains enzyme kinetics, active sites, and substrate binding.",
        ]
    )
    pdf_two = make_text_pdf(
        [
            "Chapter one covers TCP handshakes, packet headers, and reliable delivery.",
            "Chapter two explains DNS lookup, domain names, and recursive resolvers.",
            "Chapter three discusses HTTP requests, status codes, and caching rules.",
        ]
    )
    db = _make_db(tmp_path)

    summary = build_index(
        [
            ("biology.pdf", io.BytesIO(pdf_one)),
            ("networks.pdf", io.BytesIO(pdf_two)),
        ],
        db,
    )

    assert isinstance(summary, IndexSummary)
    assert summary.file_count == 2
    assert summary.page_count == 5
    assert summary.chunk_count >= 5
    assert summary.skipped == []
    assert (tmp_path / "index" / "index.faiss").exists()
    assert (tmp_path / "index" / "chunks.json").exists()


def test_build_index_reports_skipped_file(tmp_path: Path) -> None:
    good_pdf = make_text_pdf(
        ["Chapter one covers TCP handshakes, packet headers, and reliable delivery."]
    )
    db = _make_db(tmp_path)

    summary = build_index(
        [
            ("good.pdf", io.BytesIO(good_pdf)),
            ("corrupt.pdf", io.BytesIO(b"not a pdf")),
        ],
        db,
    )

    assert summary.file_count == 1
    assert len(summary.skipped) == 1
    assert "corrupt.pdf" in summary.skipped[0]


def test_build_index_all_bad_raises_vectordberror(tmp_path: Path) -> None:
    db = _make_db(tmp_path)

    with pytest.raises(VectorDBError):
        build_index([("corrupt.pdf", io.BytesIO(b"not a pdf"))], db)


def test_app_starts_without_error() -> None:
    APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()

    assert not at.exception
    assert any(title.value == "pdfpadho" for title in at.title)

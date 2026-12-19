from __future__ import annotations

from pathlib import Path
import re
import zlib

import numpy as np

from src.qa import (
    STATUS_EMPTY_QUERY,
    STATUS_ERROR,
    STATUS_NOT_FOUND,
    STATUS_NO_INDEX,
    STATUS_OK,
    format_citation,
    retrieve,
)
from src.splitter import Chunk
from src.vector_db import VectorDB

_FAKE_DIM = 64


class _CountingFakeEmbedder:
    """Hash lowercase words into a 64-D L2-normalized float32 vector and count calls."""

    def __init__(self, fail_after_calls: int | None = None) -> None:
        self.call_count = 0
        self.fail_after_calls = fail_after_calls

    def __call__(self, texts: list[str]) -> np.ndarray:
        self.call_count += 1
        if (
            self.fail_after_calls is not None
            and self.call_count > self.fail_after_calls
        ):
            raise RuntimeError("Simulated embedder failure.")

        matrix = np.zeros((len(texts), _FAKE_DIM), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                bucket = zlib.crc32(word.encode("utf-8")) % _FAKE_DIM
                matrix[row_idx, bucket] += 1.0
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0.0:
                matrix[row_idx] /= norm
        return np.ascontiguousarray(matrix, dtype=np.float32)


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id=0,
            file_name="network_notes.pdf",
            page_number=4,
            text="TCP handshake uses SYN and ACK packets to open a connection.",
        ),
        Chunk(
            chunk_id=1,
            file_name="dns_guide.pdf",
            page_number=12,
            text="DNS lookup maps domain names to IP addresses via resolvers.",
        ),
        Chunk(
            chunk_id=2,
            file_name="biology.pdf",
            page_number=23,
            text="Photosynthesis turns sunlight, water, and carbon dioxide into glucose.",
        ),
        Chunk(
            chunk_id=3,
            file_name="biochem.pdf",
            page_number=8,
            text="Enzyme kinetics models reaction rates using substrate concentration.",
        ),
    ]


def _build_db(
    tmp_path: Path, embedder: _CountingFakeEmbedder | None = None
) -> tuple[VectorDB, _CountingFakeEmbedder]:
    fake = embedder if embedder is not None else _CountingFakeEmbedder()
    db = VectorDB(
        index_dir=str(tmp_path / "index"),
        model_name="fake-model",
        embedder=fake,
    )
    db.build(_sample_chunks())
    return db, fake


def test_relevant_question_returns_cited_passages(tmp_path: Path) -> None:
    db, _ = _build_db(tmp_path)

    result = retrieve(db, "tcp handshake")

    assert result.status == STATUS_OK
    assert len(result.results) >= 1
    assert "TCP handshake" in result.results[0].chunk.text
    assert result.best_score == result.results[0].score


def test_unrelated_question_is_not_found(tmp_path: Path) -> None:
    db, _ = _build_db(tmp_path)

    result = retrieve(
        db, "xylophone giraffe volcano marmalade trombone penguin", min_score=0.5
    )

    assert result.status == STATUS_NOT_FOUND
    assert result.results == []
    assert result.message == "I couldn't find this in the uploaded documents."


def test_results_below_threshold_are_dropped(tmp_path: Path) -> None:
    db, _ = _build_db(tmp_path)

    baseline = retrieve(db, "tcp handshake", top_k=4, min_score=0.0)
    assert len(baseline.results) >= 2
    top_score = baseline.results[0].score
    second_score = baseline.results[1].score
    assert top_score > second_score

    threshold = (top_score + second_score) / 2.0
    filtered = retrieve(db, "tcp handshake", top_k=4, min_score=threshold)

    assert filtered.status == STATUS_OK
    assert len(filtered.results) == 1
    assert filtered.results[0].score >= threshold


def test_top_k_is_respected(tmp_path: Path) -> None:
    db, _ = _build_db(tmp_path)

    result = retrieve(db, "tcp handshake", top_k=2, min_score=0.0)

    assert result.status == STATUS_OK
    assert len(result.results) <= 2


def test_empty_query_status(tmp_path: Path) -> None:
    db, fake = _build_db(tmp_path)
    calls_before = fake.call_count

    result = retrieve(db, "   ")

    assert result.status == STATUS_EMPTY_QUERY
    assert result.results == []
    assert result.best_score is None
    assert fake.call_count == calls_before


def test_no_index_status(tmp_path: Path) -> None:
    db = VectorDB(
        index_dir=str(tmp_path / "index"),
        model_name="fake-model",
        embedder=_CountingFakeEmbedder(),
    )

    result = retrieve(db, "tcp handshake")

    assert result.status == STATUS_NO_INDEX
    assert result.results == []
    assert result.best_score is None


def test_search_error_is_reported(tmp_path: Path) -> None:
    db, _ = _build_db(tmp_path, embedder=_CountingFakeEmbedder(fail_after_calls=1))

    result = retrieve(db, "tcp handshake")

    assert result.status == STATUS_ERROR
    assert result.results == []
    assert result.best_score is None
    assert result.message


def test_format_citation() -> None:
    chunk = Chunk(chunk_id=0, file_name="file.pdf", page_number=7, text="Sample text.")
    assert format_citation(chunk) == "(file.pdf, p. 7)"

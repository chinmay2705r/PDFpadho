from __future__ import annotations

import io
from pathlib import Path
import re
import zlib

import numpy as np

from src.qa import STATUS_NOT_FOUND, STATUS_OK, format_citation, retrieve
from src.ui_helpers import build_index
from src.vector_db import VectorDB
from tests.test_pdf_loader import make_text_pdf

_FAKE_DIM = 256


def fake_embedder(texts: list[str]) -> np.ndarray:
    """Hash lowercase words into a 256-D L2-normalized float32 bag-of-words vector."""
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


def _networks_pdf() -> bytes:
    return make_text_pdf(
        [
            "TCP uses a three-way handshake with SYN, SYN-ACK, and ACK packets to open a reliable connection.",
            "DNS name resolution handles domain lookup by translating hostnames into numeric IP addresses.",
            "IP address classes organize routing ranges by separating the network prefix from the host part.",
        ]
    )


def _biology_pdf() -> bytes:
    return make_text_pdf(
        [
            "Photosynthesis uses chlorophyll to absorb sunlight and convert water and carbon dioxide into glucose.",
            "Enzyme kinetics studies how reaction speed changes with substrate concentration and temperature.",
        ]
    )


def test_question_returns_right_file_and_page(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    build_index(
        [
            ("networks.pdf", io.BytesIO(_networks_pdf())),
            ("biology.pdf", io.BytesIO(_biology_pdf())),
        ],
        db,
    )

    tcp_result = retrieve(db, "tcp handshake syn ack", min_score=0.2)
    assert tcp_result.status == STATUS_OK
    assert format_citation(tcp_result.results[0].chunk) == "(networks.pdf, p. 1)"

    bio_result = retrieve(db, "photosynthesis chlorophyll sunlight", min_score=0.2)
    assert bio_result.status == STATUS_OK
    assert format_citation(bio_result.results[0].chunk) == "(biology.pdf, p. 1)"


def test_citation_matches_pdf_page_position(tmp_path: Path) -> None:
    pdf_bytes = make_text_pdf(
        [
            "Introduction discusses general syllabus goals, grading policies, and weekly office hours.",
            "Background reviews basic definitions, historical context, and suggested textbook chapters.",
            "The zeppelin airship relies on hydrogen gas for buoyancy and steady vertical lift in flight.",
            "Summary recaps key formulas, practice exercises, and reading suggestions for next lecture.",
        ]
    )
    db = _make_db(tmp_path)
    build_index([("aviation.pdf", io.BytesIO(pdf_bytes))], db)

    result = retrieve(db, "zeppelin airship hydrogen buoyancy lift", min_score=0.2)
    assert result.status == STATUS_OK
    assert result.results[0].chunk.page_number == 3
    assert format_citation(result.results[0].chunk) == "(aviation.pdf, p. 3)"


def test_unrelated_question_is_not_found(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    build_index(
        [
            ("networks.pdf", io.BytesIO(_networks_pdf())),
            ("biology.pdf", io.BytesIO(_biology_pdf())),
        ],
        db,
    )

    result = retrieve(db, "zebra giraffe volcano glacier", min_score=0.2)
    assert result.status == STATUS_NOT_FOUND
    assert result.results == []


def test_index_survives_restart(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    build_index(
        [
            ("networks.pdf", io.BytesIO(_networks_pdf())),
            ("biology.pdf", io.BytesIO(_biology_pdf())),
        ],
        db,
    )
    before = retrieve(db, "tcp handshake syn ack", min_score=0.2)
    assert before.status == STATUS_OK

    # Simulate an app restart with a fresh VectorDB pointing at the saved folder.
    restarted_db = _make_db(tmp_path)
    restarted_db.load()
    after = retrieve(restarted_db, "tcp handshake syn ack", min_score=0.2)

    assert after.status == STATUS_OK
    assert format_citation(after.results[0].chunk) == format_citation(
        before.results[0].chunk
    )


def test_rebuild_replaces_old_index(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    build_index([("biology.pdf", io.BytesIO(_biology_pdf()))], db)

    bio_before = retrieve(db, "photosynthesis chlorophyll sunlight", min_score=0.2)
    assert bio_before.status == STATUS_OK
    assert bio_before.results[0].chunk.file_name == "biology.pdf"

    build_index([("networks.pdf", io.BytesIO(_networks_pdf()))], db)

    bio_after = retrieve(db, "photosynthesis chlorophyll sunlight", min_score=0.2)
    assert all(item.chunk.file_name != "biology.pdf" for item in bio_after.results)

    tcp_after = retrieve(db, "tcp handshake syn ack", min_score=0.2)
    assert tcp_after.status == STATUS_OK
    assert tcp_after.results[0].chunk.file_name == "networks.pdf"


def test_bad_file_does_not_block_good_file(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    summary = build_index(
        [
            ("networks.pdf", io.BytesIO(_networks_pdf())),
            ("broken.pdf", io.BytesIO(b"not a pdf")),
        ],
        db,
    )

    assert len(summary.skipped) == 1
    assert "broken.pdf" in summary.skipped[0]

    result = retrieve(db, "tcp handshake syn ack", min_score=0.2)
    assert result.status == STATUS_OK

from __future__ import annotations

from pathlib import Path
import re
import zlib

import numpy as np
import pytest

from src.splitter import Chunk
from src.vector_db import SearchResult, VectorDB, VectorDBError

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


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id=0,
            file_name="network_notes.pdf",
            page_number=4,
            text="TCP handshake establishes a reliable connection using SYN, SYN-ACK, and ACK packets.",
        ),
        Chunk(
            chunk_id=1,
            file_name="network_notes.pdf",
            page_number=12,
            text="DNS lookup translates domain names into IP addresses through recursive resolvers.",
        ),
        Chunk(
            chunk_id=2,
            file_name="biology.pdf",
            page_number=23,
            text="Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.",
        ),
        Chunk(
            chunk_id=3,
            file_name="biochem.pdf",
            page_number=8,
            text="Enzyme kinetics describes reaction rates using substrate concentration and Michaelis constants.",
        ),
    ]


def _make_db(tmp_path: Path, model_name: str = "fake-model") -> VectorDB:
    return VectorDB(
        index_dir=str(tmp_path / "index"),
        model_name=model_name,
        embedder=fake_embedder,
    )


def test_search_finds_most_similar_chunk(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    db.build(_sample_chunks())

    results = db.search("tcp handshake", top_k=2)

    assert len(results) == 2
    assert isinstance(results[0], SearchResult)
    assert "TCP handshake" in results[0].chunk.text
    assert results[0].chunk.file_name == "network_notes.pdf"
    assert results[0].chunk.page_number == 4
    assert isinstance(results[0].score, float)


def test_scores_sorted_and_top_k_respected(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    db.build(_sample_chunks())

    top_two = db.search("tcp handshake dns", top_k=2)
    assert len(top_two) == 2
    assert top_two[0].score >= top_two[1].score

    all_results = db.search("tcp handshake dns", top_k=50)
    assert len(all_results) == 4
    scores = [item.score for item in all_results]
    assert scores == sorted(scores, reverse=True)


def test_identical_text_scores_near_one(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    db = _make_db(tmp_path)
    db.build(chunks)

    target = chunks[2]
    results = db.search(target.text, top_k=1)

    assert len(results) == 1
    assert results[0].chunk.chunk_id == target.chunk_id
    assert abs(results[0].score - 1.0) <= 0.001


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    db.build(_sample_chunks())
    db.save()

    reloaded = _make_db(tmp_path)
    assert not reloaded.is_ready
    reloaded.load()

    assert reloaded.is_ready
    assert len(reloaded) == 4
    results = reloaded.search("dns lookup", top_k=1)
    assert results[0].chunk.file_name == "network_notes.pdf"
    assert results[0].chunk.page_number == 12


def test_load_missing_files_raises(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    with pytest.raises(VectorDBError):
        db.load()


def test_corrupted_chunks_file_raises(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    db.build(_sample_chunks())
    db.save()

    (tmp_path / "index" / "chunks.json").write_text("not json", encoding="utf-8")

    reloaded = _make_db(tmp_path)
    with pytest.raises(VectorDBError):
        reloaded.load()


def test_load_wrong_model_raises(tmp_path: Path) -> None:
    db = _make_db(tmp_path, model_name="model-a")
    db.build(_sample_chunks())
    db.save()

    other_db = _make_db(tmp_path, model_name="model-b")
    with pytest.raises(VectorDBError) as exc_info:
        other_db.load()

    assert "model" in str(exc_info.value).lower()


def test_build_empty_chunks_raises(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    with pytest.raises(VectorDBError):
        db.build([])


def test_search_empty_query_or_no_index_raises(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    with pytest.raises(VectorDBError):
        db.search("tcp handshake")

    db.build(_sample_chunks())
    with pytest.raises(VectorDBError):
        db.search("   ")


def test_clear_resets_index(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    db.build(_sample_chunks())
    assert db.is_ready
    assert len(db) == 4

    db.clear()
    assert not db.is_ready
    assert len(db) == 0

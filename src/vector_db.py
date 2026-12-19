from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path

import faiss
import numpy as np

from src.config import EMBEDDING_MODEL, INDEX_DIR, TOP_K
from src.splitter import Chunk

# Cache loaded SentenceTransformer models so each model is loaded only once per process.
_MODEL_CACHE: dict[str, object] = {}

_BUILD_BATCH_SIZE = 256
_INDEX_FILE = "index.faiss"
_METADATA_FILE = "chunks.json"
_REQUIRED_CHUNK_KEYS = ("chunk_id", "file_name", "page_number", "text")


class VectorDBError(Exception):
    """Raised when building, saving, loading, or searching the vector index fails."""


@dataclass
class SearchResult:
    """One search hit with its cosine similarity score (1.0 means identical)."""

    chunk: Chunk
    score: float


def get_default_embedder(model_name: str) -> Callable[[list[str]], np.ndarray]:
    """Return a function that embeds texts into L2-normalized float32 vectors."""

    def embed(texts: list[str]) -> np.ndarray:
        if model_name not in _MODEL_CACHE:
            # Import lazily so tests and callers with a fake embedder do not load the real model.
            from sentence_transformers import SentenceTransformer

            _MODEL_CACHE[model_name] = SentenceTransformer(model_name)

        model = _MODEL_CACHE[model_name]
        # Use a small batch size to keep memory usage low on laptops with limited RAM.
        # Normalizing vectors lets inner product (IndexFlatIP) equal cosine similarity.
        vectors = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(vectors, dtype=np.float32)

    return embed


class VectorDB:
    """Local FAISS vector store holding chunk embeddings and citation metadata."""

    def __init__(
        self,
        index_dir: str = INDEX_DIR,
        model_name: str = EMBEDDING_MODEL,
        embedder: Callable[[list[str]], np.ndarray] | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self._embedder = (
            embedder if embedder is not None else get_default_embedder(model_name)
        )
        self._index: faiss.Index | None = None
        self._chunks: list[Chunk] = []

    @property
    def is_ready(self) -> bool:
        """Return True when an index is loaded in memory."""
        return self._index is not None

    def __len__(self) -> int:
        return len(self._chunks) if self._index is not None else 0

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        try:
            vectors = np.ascontiguousarray(self._embedder(texts), dtype=np.float32)
        except VectorDBError:
            raise
        except Exception as exc:
            raise VectorDBError(f"Could not create text embeddings: {exc}") from exc

        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] == 0:
            raise VectorDBError("Embedding model returned an unexpected vector shape.")
        return vectors

    def build(self, chunks: list[Chunk]) -> None:
        """Embed chunks in batches and replace any in-memory FAISS index."""
        if not chunks:
            raise VectorDBError(
                "Cannot build the search index because no text chunks were provided."
            )

        index: faiss.IndexFlatIP | None = None
        for start in range(0, len(chunks), _BUILD_BATCH_SIZE):
            batch_texts = [
                chunk.text for chunk in chunks[start : start + _BUILD_BATCH_SIZE]
            ]
            vectors = self._embed_batch(batch_texts)
            if index is None:
                # Because vectors are L2-normalized, inner product equals cosine similarity.
                index = faiss.IndexFlatIP(vectors.shape[1])
            elif vectors.shape[1] != index.d:
                raise VectorDBError("Embedding vector size changed between batches.")
            index.add(vectors)

        self._index = index
        self._chunks = list(chunks)

    def save(self) -> None:
        """Save the FAISS index and chunk metadata to index_dir."""
        if self._index is None:
            raise VectorDBError(
                "There is no search index to save. Please build or load one first."
            )

        self.index_dir.mkdir(parents=True, exist_ok=True)
        index_path = self.index_dir / _INDEX_FILE
        meta_path = self.index_dir / _METADATA_FILE

        try:
            faiss.write_index(self._index, str(index_path))
        except Exception as exc:
            raise VectorDBError(f"Could not save the search index file: {exc}") from exc

        payload = {
            "embedding_model": self.model_name,
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "file_name": chunk.file_name,
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                }
                for chunk in self._chunks
            ],
        }
        try:
            with meta_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
        except OSError as exc:
            raise VectorDBError(f"Could not save chunk metadata: {exc}") from exc

    def load(self) -> None:
        """Load the FAISS index and chunk metadata from index_dir."""
        index_path = self.index_dir / _INDEX_FILE
        meta_path = self.index_dir / _METADATA_FILE

        if not self.index_dir.exists():
            raise VectorDBError(
                f"The index folder '{self.index_dir}' does not exist yet."
            )
        if not index_path.exists():
            raise VectorDBError(
                f"The saved index file '{_INDEX_FILE}' is missing."
            )
        if not meta_path.exists():
            raise VectorDBError(
                f"The saved metadata file '{_METADATA_FILE}' is missing."
            )

        try:
            with meta_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise VectorDBError(
                f"Could not read '{_METADATA_FILE}'. The file may be corrupted or invalid JSON."
            ) from exc

        if (
            not isinstance(data, dict)
            or "embedding_model" not in data
            or "chunks" not in data
            or not isinstance(data["embedding_model"], str)
            or not isinstance(data["chunks"], list)
        ):
            raise VectorDBError(
                f"'{_METADATA_FILE}' is missing required fields or has an invalid format."
            )

        saved_model = data["embedding_model"]
        if saved_model != self.model_name:
            raise VectorDBError(
                f"This index was built with a different embedding model ('{saved_model}') "
                f"and must be rebuilt for '{self.model_name}'."
            )

        loaded_chunks: list[Chunk] = []
        for item in data["chunks"]:
            if not isinstance(item, dict) or not all(
                key in item for key in _REQUIRED_CHUNK_KEYS
            ):
                raise VectorDBError(
                    f"'{_METADATA_FILE}' contains a chunk entry with missing fields."
                )
            loaded_chunks.append(
                Chunk(
                    chunk_id=item["chunk_id"],
                    file_name=item["file_name"],
                    page_number=item["page_number"],
                    text=item["text"],
                )
            )

        try:
            index = faiss.read_index(str(index_path))
        except Exception as exc:
            raise VectorDBError(
                f"Could not read the saved search index file '{_INDEX_FILE}'."
            ) from exc

        if index.ntotal != len(loaded_chunks):
            raise VectorDBError(
                "The saved search index and chunk metadata do not match in length."
            )

        self._index = index
        self._chunks = loaded_chunks

    def search(self, query: str, top_k: int = TOP_K) -> list[SearchResult]:
        """Return the top matching chunks sorted from highest to lowest similarity."""
        if self._index is None:
            raise VectorDBError(
                "No search index is ready. Please build or load an index first."
            )
        if not query or not query.strip():
            raise VectorDBError("Please enter a non-empty question to search.")
        if not self._chunks:
            return []

        k = max(1, min(top_k, len(self._chunks)))
        query_vector = self._embed_batch([query])
        if query_vector.shape[1] != self._index.d:
            raise VectorDBError(
                "The query embedding size does not match the saved search index."
            )

        scores, indices = self._index.search(query_vector, k)
        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(
                SearchResult(chunk=self._chunks[int(idx)], score=float(score))
            )

        results.sort(key=lambda item: item.score, reverse=True)
        return results

    def clear(self) -> None:
        """Forget the in-memory search index and chunk metadata."""
        self._index = None
        self._chunks = []

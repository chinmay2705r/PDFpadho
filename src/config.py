from __future__ import annotations

# Maximum number of characters in each text chunk
CHUNK_SIZE = 1000

# Number of overlapping characters between consecutive text chunks
CHUNK_OVERLAP = 150

# Number of top matching chunks to retrieve for each question
TOP_K = 5

# Name of the Sentence Transformers model used to create text embeddings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Folder path where the local FAISS vector index is saved
INDEX_DIR = "faiss_index"

# Passages with a similarity score below this are treated as "not found"
MIN_SCORE = 0.30

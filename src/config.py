import os

from dotenv import load_dotenv

load_dotenv()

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

# Name of the Claude model used to answer questions (can be overridden in .env)
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

# Maximum number of tokens allowed in Claude's answer
MAX_ANSWER_TOKENS = 1000


def get_api_key() -> str | None:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key and api_key != "your_key_here":
        return api_key
    return None

"""Neural embeddings for semantic search (sentence-transformers, runs locally on the CPU).

Each passage becomes a vector of numbers that captures its meaning, so a question can match a
passage that uses different words ("get" vs. "obtained", "ascend" vs. "Ascension"). The vectors
are stored as a plain NumPy array: with a few thousand passages, comparing a question against
every passage takes about a millisecond and is exact, so a vector database isn't needed.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

INDEX_DIR = Path(__file__).resolve().parent.parent / "data" / "index"
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npz"

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

# Some models are trained to expect an instruction in front of search queries (not passages).
QUERY_PREFIX = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


@lru_cache(maxsize=2)
def get_model(name: str):
    from sentence_transformers import SentenceTransformer  # slow import, so only when needed
    return SentenceTransformer(name, device="cpu")


def embed_passages(texts: list[str], model_name: str = DEFAULT_MODEL) -> np.ndarray:
    vectors = get_model(model_name).encode(
        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    return vectors.astype(np.float32)


def embed_query(query: str, model_name: str) -> np.ndarray:
    text = QUERY_PREFIX.get(model_name, "") + query
    return get_model(model_name).encode([text], normalize_embeddings=True)[0].astype(np.float32)


def save(vectors: np.ndarray, chunk_ids: list[str], model_name: str) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(EMBEDDINGS_PATH, vectors=vectors, ids=np.array(chunk_ids), model=model_name)


def load(chunks: list[dict]) -> tuple[np.ndarray, str]:
    """Load the stored vectors and check they line up with the current chunks."""
    if not EMBEDDINGS_PATH.exists():
        raise SystemExit("No embeddings found. Run src/build_index.py first.")
    data = np.load(EMBEDDINGS_PATH)
    if list(data["ids"]) != [c["id"] for c in chunks]:
        raise SystemExit("Embeddings are out of date with the index. Run src/build_index.py again.")
    return data["vectors"], str(data["model"])

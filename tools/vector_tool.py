"""
vector_tool.py - ChromaDB search tool:  search_diabetes_docs(query, top_k=3)

Always returns a JSON string: {"status", "tool", "data", "error"} and never raises.
Test from the project root:
    python tools/vector_tool.py "What A1C range means prediabetes?" --top_k 3
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TOOL = "search_diabetes_docs"
DB_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "chroma_db"
COLLECTION = "diabetes_docs"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_collection = None  # cached so the embedding model loads only once


def get_client():
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(path=str(DB_DIR), settings=Settings(anonymized_telemetry=False))


def get_embedder():
    from chromadb.utils import embedding_functions

    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL)


def _reply(status, data=None, error=None) -> str:
    return json.dumps({"status": status, "tool": TOOL, "data": data, "error": error}, ensure_ascii=False)


def search_diabetes_docs(query: str, top_k: int = 3) -> str:
    """Semantic search over the WHO/CDC/NIDDK diabetes PDFs.

    query: natural-language question. top_k: passages to return (1-5, default 3).
    On success `data` is a list of {content, source, topic, page, distance};
    lower distance = more similar.
    """
    global _collection
    if not isinstance(query, str) or not query.strip():
        return _reply("error", error="query must be a non-empty string.")
    try:
        top_k = max(1, min(int(top_k), 5))
    except (TypeError, ValueError):
        top_k = 3

    try:
        if _collection is None:
            if not DB_DIR.exists():
                raise FileNotFoundError("ChromaDB folder not found. Run: python tools/build_chroma.py")
            _collection = get_client().get_collection(COLLECTION, embedding_function=get_embedder())
        r = _collection.query(
            query_texts=[query.strip()[:500]],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        return _reply("error", error=f"Vector search failed: {type(exc).__name__}: {exc}")

    data = [
        {"content": d, "source": m["source_file"], "topic": m["topic"], "page": m["page"], "distance": round(x, 4)}
        for d, m, x in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])
    ]
    return _reply("success", data=data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Test the ChromaDB search tool.")
    ap.add_argument("query")
    ap.add_argument("--top_k", type=int, default=3)
    a = ap.parse_args()
    print(json.dumps(json.loads(search_diabetes_docs(a.query, a.top_k)), indent=2, ensure_ascii=False))

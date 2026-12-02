"""Member 3: ingest documents, chunk, embed, and persist ChromaDB."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data/docs"
CHROMA_DIR = ROOT / "artifacts/chroma_db"

def build_vector_database():
    """TODO: index .md/.txt documents in a persistent Chroma collection."""
    raise NotImplementedError("Implement ChromaDB ingestion.")

if __name__ == "__main__":
    build_vector_database()

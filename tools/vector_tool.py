"""Member 3: standalone semantic search function."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = ROOT / "artifacts/chroma_db"

def search_health_documents(query: str, top_k: int = 4) -> dict:
    """TODO: retrieve relevant passages; return status/tool/data/error envelope."""
    if not CHROMA_DIR.exists():
        return {"status":"error","tool":"search_health_documents","data":None,"error":"ChromaDB missing; build it first."}
    raise NotImplementedError("Implement semantic retrieval.")

"""Member 4: standalone parameterized Neo4j query."""
import os
from dotenv import load_dotenv
load_dotenv()

def query_knowledge_graph(entity: str) -> dict:
    """TODO: connect with env credentials, run parameterized Cypher, close driver."""
    required = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD")
    if not all(os.getenv(k) for k in required):
        return {"status":"error","tool":"query_knowledge_graph","data":None,"error":"Configure Neo4j credentials in .env."}
    raise NotImplementedError("Implement Neo4j query.")

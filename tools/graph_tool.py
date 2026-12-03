import os
import json

from neo4j import GraphDatabase
from dotenv import load_dotenv


# =========================================================
# 1. Environment Configuration
# =========================================================

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE")


if not all([
    NEO4J_URI,
    NEO4J_USERNAME,
    NEO4J_PASSWORD,
    NEO4J_DATABASE
]):
    raise ValueError("Missing Neo4j environment variables")


# =========================================================
# 2. Neo4j Driver
# =========================================================

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)


# =========================================================
# 3. Predefined Cypher Queries
# =========================================================

QUERY_TEMPLATES = {

    "symptoms_of": """
        MATCH (c:Condition)-[:HAS_SYMPTOM]->(s:Symptom)
        WHERE toLower(c.name) = toLower($entity_name)
        RETURN
            c.name AS condition,
            collect(DISTINCT s.name) AS results
    """,

    "risk_factors_for": """
        MATCH (r:RiskFactor)-[:INCREASES_RISK_OF]->(c:Condition)
        WHERE toLower(c.name) = toLower($entity_name)
        RETURN
            c.name AS condition,
            collect(DISTINCT r.name) AS results
    """,

    "screening_tests_for": """
        MATCH (c:Condition)-[:SCREENED_BY]->(t:ScreeningTest)
        WHERE toLower(c.name) = toLower($entity_name)
        RETURN
            c.name AS condition,
            collect(DISTINCT t.name) AS results
    """,

    "prevention_for": """
        MATCH (p:PreventionAction)-[:REDUCES_RISK_OF]->(c:Condition)
        WHERE toLower(c.name) = toLower($entity_name)
        RETURN
            c.name AS condition,
            collect(DISTINCT p.name) AS results
    """,

    "entity_neighbors": """
        MATCH (entity)-[r]-(neighbor)
        WHERE toLower(entity.name) = toLower($entity_name)

        RETURN
            entity.name AS entity,
            labels(entity) AS entity_labels,
            type(r) AS relationship,
            neighbor.name AS neighbor,
            labels(neighbor) AS neighbor_labels,
            startNode(r).name AS relationship_start,
            endNode(r).name AS relationship_end

        ORDER BY relationship, neighbor
    """
}


# =========================================================
# 4. Shared JSON Response
# =========================================================

def create_response(status, tool, data=None, error=None):

    response = {
        "status": status,
        "tool": tool,
        "data": data,
        "error": error
    }

    return json.dumps(response, ensure_ascii=False)


# =========================================================
# 5. Main Graph Query Function
# =========================================================

def query_medical_graph(query_type: str, entity_name: str) -> str:
    """
    Query the diabetes medical knowledge graph.

    Supported query types:
    - symptoms_of
    - risk_factors_for
    - screening_tests_for
    - prevention_for
    - entity_neighbors
    """

    tool_name = "query_medical_graph"

    # Validate query type
    if not isinstance(query_type, str) or query_type not in QUERY_TEMPLATES:
        return create_response(
            status="error",
            tool=tool_name,
            error=f"Unsupported query_type: {query_type}"
        )

    # Validate entity name
    if not isinstance(entity_name, str) or not entity_name.strip():
        return create_response(
            status="error",
            tool=tool_name,
            error="entity_name must be a non-empty string"
        )

    try:
        query = QUERY_TEMPLATES[query_type]

        with driver.session(database=NEO4J_DATABASE) as session:
            result = session.run(
                query,
                entity_name=entity_name.strip()
            )

            data = [record.data() for record in result]

        return create_response(
            status="success",
            tool=tool_name,
            data=data,
            error=None
        )

    except Exception as e:
        return create_response(
            status="error",
            tool=tool_name,
            error=str(e)
        )


# =========================================================
# 6. Connection Test
# =========================================================

def test_connection():

    try:
        driver.verify_connectivity()

        print("Connected to Neo4j successfully!")

        with driver.session(database=NEO4J_DATABASE) as session:
            result = session.run(
                "MATCH (n) RETURN count(n) AS total_nodes"
            )

            total_nodes = result.single()["total_nodes"]

            print("Total Nodes:", total_nodes)

        return True

    except Exception as e:
        print("Connection failed:", e)
        return False


# =========================================================
# 7. Local Execution
# =========================================================

if __name__ == "__main__":

    try:
        if test_connection():

            test_cases = [
                ("symptoms_of", "Type 2 Diabetes"),
                ("risk_factors_for", "Type 2 Diabetes"),
                ("screening_tests_for", "Type 2 Diabetes"),
                ("prevention_for", "Type 2 Diabetes"),
                ("entity_neighbors", "Type 2 Diabetes")
            ]

            # Test all supported queries
            for query_type, entity_name in test_cases:

                print(f"\nTesting: {query_type}")

                result = query_medical_graph(
                    query_type,
                    entity_name
                )

                print(json.dumps(
                    json.loads(result),
                    indent=4,
                    ensure_ascii=False
                ))

            # Test invalid query type
            print("\nTesting invalid query type:")

            print(query_medical_graph(
                "invalid_query",
                "Type 2 Diabetes"
            ))

            # Test unknown entity
            print("\nTesting unknown entity:")

            print(query_medical_graph(
                "symptoms_of",
                "Unknown Disease"
            ))

    finally:
        driver.close()
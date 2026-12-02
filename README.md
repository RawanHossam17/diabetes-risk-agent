# Diabetes Risk Assessment Assistant

Educational LLM-powered assistant using LangGraph, ML classification, ChromaDB RAG, and Neo4j. This is not a clinical diagnosis or treatment tool.

## Setup
1. Create/activate a virtual environment.
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and fill in credentials.
4. Add the selected CSV dataset to `data/raw/diabetes_prediction_dataset.csv`.
5. Add 8–12 trusted educational `.md`/`.txt` files to `data/docs/`.
6. Configure Neo4j and run `artifacts/seed_neo4j.cypher`.
7. Build artifacts: `python -m tools.train_ml` and `python -m tools.build_chroma`.
8. Run app: `python -m ui.app`; tests: `python -m tests.run_test_scenarios`.

Starter modules contain TODOs; each tool should work independently before LangGraph integration.

## Team roles
| Member | Role | Main files |
|---|---|---|
| 1 | Project Lead & LangGraph Architect | `agent/state.py`, `agent/graph.py` |
| 2 | ML Classification Engineer | `tools/train_ml.py`, `tools/ml_tool.py` |
| 3 | Vector RAG / ChromaDB Engineer | `tools/build_chroma.py`, `tools/vector_tool.py`, `data/docs/` |
| 4 | Knowledge Graph / Neo4j Engineer | `tools/graph_tool.py`, `artifacts/seed_neo4j.cypher` |
| 5 | Tool Wrappers, Prompts & Error Lead | `tools/tool_registry.py`, `agent/prompts.py` |
| 6 | UI & Execution Logging Lead | `ui/app.py`, `agent/logger.py` |
| 7 | QA Testing & Documentation Lead | `tests/run_test_scenarios.py`, `logs/test_logs.json`, `docs/architecture_diagram.png`, `README.md` |

## Agent acceptance criteria
Dynamic tool selection; state tracks messages, results, and iteration count; maximum five iterations; early stopping; clarification for missing input; error handling; grounded final answer; per-iteration logs.

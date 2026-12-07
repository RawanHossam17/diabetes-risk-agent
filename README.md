# Diabetes Risk Assessment Assistant

Educational LLM-powered assistant using LangGraph, ML classification, ChromaDB RAG, and Neo4j. This is not a clinical diagnosis or treatment tool.

## Setup
1. Create/activate a virtual environment.
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and fill in credentials.
4. The six-feature diabetes prediction dataset is included at `data/raw/diabetes_prediction_dataset.csv`.
5. Add 8–12 trusted educational `.md`/`.txt` files to `data/docs/`.
6. Configure Neo4j and run `artifacts/seed_neo4j.cypher`.
7. Train and save the ML model from the included CSV with `python -m tools.train_ml`.
   Build the vector index with `python -m tools.build_chroma`.
8. Run the app: `python -m ui.app` (Streamlit chat) or `python -m ui.app --cli` (terminal).
   Run the QA scenarios: `python -m tests.run_test_scenarios` (see *Running the app and tests* below).

## Running the app and tests

| Command | What it does |
|---|---|
| `python -m ui.app` | Streamlit chat; every answer has an expandable per-iteration "Agent steps" log |
| `python -m ui.app --cli` | Terminal chat (`/new`, `/log`, `/quit`) |
| `python -m tests.run_test_scenarios` | **Live** run of the five required scenarios with the real LLM and tools (needs `OPENAI_API_KEY`, Neo4j, Chroma). Writes `logs/test_logs.json`; exit code 1 on any failure |
| `python -m tests.run_test_scenarios --mock` | Offline run with a scripted LLM and stub Chroma/Neo4j (real ML tool). Writes `logs/test_logs_mock.json` |
| `python -m pytest tests` | Offline unit tests: scenario checks (including that they fail on bad behaviour), runner, logger, UI |

Chat sessions are logged to `logs/session_logs.json`, which is git-ignored because it contains the health values users type in.
TC05 depends on the model choosing to keep calling tools; if the agent finishes early the runner passes it with a note that the limit was not reached.

## ML tool input

`tools.ml_tool.predict_diabetes_risk(features)` expects all six required features:
`age`, `bmi`, `HbA1c_level`, `blood_glucose_level`, `hypertension`, and
`heart_disease`. The function returns the project's structured
`status/tool/data/error` response, including a probability-based educational risk
category. Retrain the model after changing the CSV so its artifact matches the data.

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

## Vector Database Tool (RAG with ChromaDB)

The tool `search_diabetes_docs` takes a natural-language query, finds the most similar passages in the source PDFs, and returns them with their source file, topic, and page number so answers can be cited without inventing sources.

### Components

| Path | Purpose |
|---|---|
| `data/docs/*.pdf` | Source documents, used as-is (NIDDK, CDC, WHO, ADA) |
| `tools/build_chroma.py` | Ingestion: PDF → clean text → chunks → embeddings → database |
| `tools/vector_tool.py` | Standalone search function `search_diabetes_docs(query, top_k)` |
| `artifacts/chroma_db/` | Persisted ChromaDB collection (`diabetes_docs`), created by the build |

PDFs whose name contains `walkthrough` or `guideline` are skipped automatically (project instructions, not health content).

### Build and test

Requires `chromadb`, `sentence-transformers`, `langchain-text-splitters`, and `pymupdf`. Run from the project root:

```bash
python tools/build_chroma.py --dry-run                         # check extraction and chunking (no database)
python tools/build_chroma.py --dry-run --grep "126 mg/dL"      # inspect specific chunks, e.g. the threshold table
python tools/build_chroma.py --verify                          # build the database + 3 sanity queries
python tools/vector_tool.py "What A1C range means prediabetes?" --top_k 3   # test the tool alone
```

The first build downloads the `all-MiniLM-L6-v2` model (~90 MB, internet needed once). The build is idempotent: it recreates the collection each time. Commit `artifacts/chroma_db/` so others don't need to rebuild.

### Tool contract

`search_diabetes_docs(query: str, top_k: int = 3) -> str`: `query` is a non-empty string (max 500 characters); `top_k` is clamped to 1–5. It returns a JSON string in the project's shared envelope:

```json
{
  "status": "success",
  "tool": "search_diabetes_docs",
  "data": [
    {
      "content": "Diagnosis: Prediabetes; A1C: 5.7% to 6.4%; ...",
      "source": "Diabetes_Tests___Diagnosis_-_NIDDK.pdf",
      "topic": "screening",
      "page": 5,
      "distance": 0.21
    }
  ],
  "error": null
}
```

`distance` is cosine distance (lower = more similar). Failures (empty query, missing database, model error) return `"status": "error"` with a message; the tool never raises.

### How ingestion works

1. **Extract** page text blocks with PyMuPDF; rebuild tables as `Header: value` rows (falls back to plain text if detection fails).
2. **Clean** browser headers/footers, page counters, website menu text, and tracking parameters; rejoin hard-wrapped lines.
3. **Chunk** each page with `RecursiveCharacterTextSplitter` (450 characters, 60 overlap).
4. **Filter** fragments under 60 characters, mostly numeric chunks, and duplicates.
5. **Embed** with `all-MiniLM-L6-v2` and store with cosine distance.

Each chunk stores `source_file`, `topic` (`screening`, `symptoms`, `risk_factors`, `prevention`, `overview`, or `complications`, assigned per file), `page`, and `chunk_id`.

### Design decisions

- **450/60 chunks:** big enough for one idea (a threshold row or short paragraph), small enough not to dilute the embedding; the overlap keeps sentences cut at a boundary understandable.
- **Per-page chunking:** every result can cite a real page number.
- **Separate table extraction:** plain PDF text scrambles tables, and the diagnostic thresholds are the most important facts.
- **`all-MiniLM-L6-v2`:** free, CPU-only, no API key, so it runs the same on any machine.
- **Citations from metadata:** the agent can only cite documents and pages that exist.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the project environment. |
| `No health PDFs found` | Run from the project root; check `data/docs/`. |
| `ChromaDB folder not found` | Run `python tools/build_chroma.py` first. |
| Threshold table looks scrambled | Inspect with `--grep`, then adjust `table_rows` in `build_chroma.py`. |

Note: the sources report figures from different years (e.g. 25.8M, ~38M, and 40M+ US cases), so the agent should quote a passage with its source rather than combine numbers. Content is educational, not medical advice.


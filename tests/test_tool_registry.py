"""Member 5: independent tests for the tool wrappers (no LLM, no internet needed).

Run from the project root:  python -m pytest tests/test_tool_registry.py -v
Neo4j / Chroma tests are skipped automatically if those services are not available.
"""
import json
import os

import pytest

from tools.tool_registry import (
    ALL_TOOLS, predict_diabetes_risk_tool, query_medical_graph_tool, search_diabetes_docs_tool,
)

ENVELOPE_KEYS = {"status", "tool", "data", "error"}
VALID = dict(age=50, bmi=32, hba1c_level=6.9, blood_glucose_level=170, hypertension=1, heart_disease=0)


def call(tool_obj, **kwargs):
    out = tool_obj.invoke(kwargs)
    assert isinstance(out, str), "tool must return a JSON STRING"
    parsed = json.loads(out)
    assert ENVELOPE_KEYS <= parsed.keys()
    return parsed


def test_three_tools_registered_with_expected_names():
    assert [t.name for t in ALL_TOOLS] == ["predict_diabetes_risk", "search_diabetes_docs", "query_medical_graph"]
    assert all(t.description for t in ALL_TOOLS)


def test_ml_success():
    r = call(predict_diabetes_risk_tool, **VALID)
    assert r["status"] == "success"
    assert r["data"]["risk_category"] in {"Low", "Moderate", "High"}


def test_ml_invalid_bmi_returns_error_not_exception():
    r = call(predict_diabetes_risk_tool, **{**VALID, "bmi": -15})
    assert r["status"] == "error" and "bmi" in r["error"]


def test_ml_missing_value_returns_error_naming_field():
    r = call(predict_diabetes_risk_tool, age=50, bmi=32)
    assert r["status"] == "error" and "HbA1c_level" in r["error"]


@pytest.mark.parametrize("field", ["hypertension", "heart_disease"])
@pytest.mark.parametrize("value", [-1, 2])
def test_binary_risk_flags_reject_values_outside_zero_one(field, value):
    # Pydantic rejects invalid tool input before the underlying model is called.
    with pytest.raises(Exception):
        predict_diabetes_risk_tool.invoke({**VALID, field: value})


def test_binary_risk_flags_accept_zero_and_one():
    r = call(predict_diabetes_risk_tool, **VALID)
    assert r["status"] == "success"


def test_vector_empty_query_is_error():
    r = call(search_diabetes_docs_tool, query="   ")
    assert r["status"] == "error"


@pytest.mark.skipif(not os.path.isdir("artifacts/chroma_db"), reason="ChromaDB not built")
def test_vector_success():
    pytest.importorskip("chromadb")
    pytest.importorskip("sentence_transformers")
    r = call(search_diabetes_docs_tool, query="HbA1c range for prediabetes", top_k=2)
    assert r["status"] == "success" and r["data"] and "source" in r["data"][0]


def test_graph_unavailable_is_structured_error(monkeypatch):
    """Simulates Neo4j being down / env vars missing (Test Scenario 4)."""
    # graph_tool calls load_dotenv() at import time; disable it so the test's
    # deleted variables are not silently restored from the developer's .env.
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)
    for key in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE"):
        monkeypatch.delenv(key, raising=False)
    import sys
    sys.modules.pop("tools.graph_tool", None)
    r = call(query_medical_graph_tool, query_type="symptoms_of", entity_name="Type 2 Diabetes")
    assert r["status"] == "error"

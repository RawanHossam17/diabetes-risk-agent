"""Member 5: LangChain/LangGraph tool wrappers for the three standalone tools.

Why this file exists
--------------------
The three standalone functions (Members 2-4) are plain Python. The LLM cannot
use them directly. It needs, for each tool:
  1. a NAME and DESCRIPTION  -> tells the LLM WHEN to pick the tool
  2. an ARGUMENT SCHEMA      -> tells the LLM WHAT arguments to send
This file adds both, and also guarantees that every tool returns the SAME thing:
a JSON *string* shaped like {"status", "tool", "data", "error"} and never raises.
"""
import json
from typing import Any, Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

ML_TOOL = "predict_diabetes_risk"
VECTOR_TOOL = "search_diabetes_docs"
GRAPH_TOOL = "query_medical_graph"


# --------------------------------------------------------------------------
# Shared envelope helpers
# --------------------------------------------------------------------------
def _envelope(status: str, tool_name: str, data: Any = None, error: Optional[str] = None, **extra) -> str:
    """Build the shared response envelope as a JSON string."""
    body = {"status": status, "tool": tool_name, "data": data, "error": error}
    body.update(extra)
    return json.dumps(body, ensure_ascii=False, default=str)


def _normalize(result: Any, tool_name: str) -> str:
    """Turn whatever a standalone tool returned into a valid envelope string.

    ml_tool returns a dict, vector_tool and graph_tool return JSON strings,
    so we accept both and guarantee the four envelope keys exist.
    """
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
        if not isinstance(parsed, dict) or "status" not in parsed:
            return _envelope("error", tool_name, error="Tool returned an unexpected format.")
        parsed.setdefault("tool", tool_name)
        parsed.setdefault("data", None)
        parsed.setdefault("error", None)
        return json.dumps(parsed, ensure_ascii=False, default=str)
    except Exception as exc:  # malformed JSON, non-serialisable value, ...
        return _envelope("error", tool_name, error=f"Could not read tool output: {exc}")


# --------------------------------------------------------------------------
# Pydantic argument schemas (these descriptions are what the LLM reads)
# --------------------------------------------------------------------------
class PredictRiskInput(BaseModel):
    """Arguments for predict_diabetes_risk. ALL six values are required."""

    age: Optional[float] = Field(None, description="Age in years (valid range 1-120).")
    bmi: Optional[float] = Field(None, description="Body mass index in kg/m2 (valid range 10-70).")
    hba1c_level: Optional[float] = Field(None, description="HbA1c in percent (valid range 3.0-15.0).")
    blood_glucose_level: Optional[float] = Field(
        None, description="Blood glucose in mg/dL (valid range 50-400)."
    )
    hypertension: Optional[int] = Field(
        None, ge=0, le=1, description="High blood pressure: 1 = yes, 0 = no. Leave empty if the user did not say."
    )
    heart_disease: Optional[int] = Field(
        None, ge=0, le=1, description="Heart disease: 1 = yes, 0 = no. Leave empty if the user did not say."
    )


class SearchDocsInput(BaseModel):
    """Arguments for search_diabetes_docs."""

    query: str = Field(..., description="Natural-language question or keywords, e.g. 'HbA1c range for prediabetes'.")
    top_k: int = Field(3, description="Number of passages to return, from 1 to 5. Default 3.")


class GraphQueryInput(BaseModel):
    """Arguments for query_medical_graph."""

    query_type: Literal[
        "symptoms_of", "risk_factors_for", "screening_tests_for", "prevention_for", "entity_neighbors"
    ] = Field(
        ...,
        description=(
            "symptoms_of: symptoms of a condition. risk_factors_for: risk factors that raise a condition's risk. "
            "screening_tests_for: tests used to screen/diagnose a condition. prevention_for: actions that "
            "reduce a condition's risk. entity_neighbors: every direct relationship of any entity."
        ),
    )
    entity_name: str = Field(
        ...,
        description=(
            "Exact entity name. For the four query types use a condition: 'Type 2 Diabetes', 'Type 1 Diabetes', "
            "'Prediabetes' or 'Gestational Diabetes'. entity_neighbors also accepts symptoms, risk factors, "
            "tests or prevention actions, e.g. 'Physical Inactivity'."
        ),
    )


# Small synonym table so "T2D" or "type 2" still match the node name in Neo4j.
_ENTITY_ALIASES = {
    "type 2": "Type 2 Diabetes",
    "type ii": "Type 2 Diabetes",
    "type 2 diabetes mellitus": "Type 2 Diabetes",
    "t2d": "Type 2 Diabetes",
    "type 1": "Type 1 Diabetes",
    "type i": "Type 1 Diabetes",
    "t1d": "Type 1 Diabetes",
    "gdm": "Gestational Diabetes",
    "pre-diabetes": "Prediabetes",
    "pre diabetes": "Prediabetes",
}


# --------------------------------------------------------------------------
# Tool wrappers
# --------------------------------------------------------------------------
@tool(ML_TOOL, args_schema=PredictRiskInput)
def predict_diabetes_risk_tool(
    age: Optional[float] = None,
    bmi: Optional[float] = None,
    hba1c_level: Optional[float] = None,
    blood_glucose_level: Optional[float] = None,
    hypertension: Optional[int] = None,
    heart_disease: Optional[int] = None,
) -> str:
    """Estimate a person's diabetes risk (Low / Moderate / High) from six health values.

    Use ONLY when the user wants a personal risk estimate AND has given all six values:
    age, BMI, HbA1c, blood glucose, hypertension (yes/no), heart disease (yes/no).
    If any value is missing, DO NOT call this tool: ask the user for it instead.
    Do not use for general medical questions. Returns a probability and risk category.
    """
    try:
        raw = {
            "age": age, "bmi": bmi, "HbA1c_level": hba1c_level,
            "blood_glucose_level": blood_glucose_level,
            "hypertension": hypertension, "heart_disease": heart_disease,
        }
        features = {k: v for k, v in raw.items() if v is not None}  # missing -> reported by ml_tool
        from tools.ml_tool import predict_diabetes_risk  # lazy: a broken model file cannot break startup

        return _normalize(predict_diabetes_risk(features), ML_TOOL)
    except Exception as exc:
        return _envelope("error", ML_TOOL, error=f"{type(exc).__name__}: {exc}")


@tool(VECTOR_TOOL, args_schema=SearchDocsInput)
def search_diabetes_docs_tool(query: str, top_k: int = 3) -> str:
    """Search trusted diabetes education documents (CDC, NIDDK, WHO, ADA) by meaning.

    Use for explanations, definitions, thresholds (e.g. HbA1c cut-offs), lifestyle advice
    and statistics. Returns text passages with source file, page and topic so the answer
    can cite them. Do not use for personal risk prediction or for listing graph relationships.
    """
    try:
        from tools.vector_tool import search_diabetes_docs

        return _normalize(search_diabetes_docs(query, top_k), VECTOR_TOOL)
    except Exception as exc:
        return _envelope("error", VECTOR_TOOL, error=f"{type(exc).__name__}: {exc}")


@tool(GRAPH_TOOL, args_schema=GraphQueryInput)
def query_medical_graph_tool(query_type: str, entity_name: str) -> str:
    """Query the diabetes medical knowledge graph (Neo4j) for exact relationships.

    Use to LIST symptoms, risk factors, screening tests or prevention actions of a
    condition, or the neighbours of any entity. Returns structured facts, not explanations.
    Do not use for personal risk prediction or for long explanations (use search_diabetes_docs).
    """
    try:
        entity = _ENTITY_ALIASES.get(str(entity_name).strip().lower(), str(entity_name).strip())
        # Lazy import: graph_tool raises at import time if Neo4j env vars are missing.
        from tools.graph_tool import query_medical_graph

        result = _normalize(query_medical_graph(query_type, entity), GRAPH_TOOL)
        parsed = json.loads(result)
        if parsed["status"] == "success" and not parsed["data"]:
            parsed["note"] = (
                f"No graph match for '{entity}'. Do not invent facts; retry with an exact "
                "condition name (Type 2 Diabetes, Type 1 Diabetes, Prediabetes, Gestational Diabetes) "
                "or tell the user nothing was found."
            )
            return json.dumps(parsed, ensure_ascii=False)
        return result
    except Exception as exc:
        return _envelope("error", GRAPH_TOOL, error=f"Neo4j unavailable or query failed: {type(exc).__name__}: {exc}")


ALL_TOOLS = [predict_diabetes_risk_tool, search_diabetes_docs_tool, query_medical_graph_tool]

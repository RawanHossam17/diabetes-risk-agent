"""Offline test doubles: a scripted chat model and stub Chroma/Neo4j tools.

These let the LangGraph machinery (routing, iteration cap, error handling, logging)
and the scenario checks run with no API key, Neo4j or embedding download.
They do NOT test how a real LLM behaves: use `run_test_scenarios` without --mock for that.
The ML tool is the real one (it is fully local).
"""
import json
from typing import Any, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool

from agent.graph import build_graph
from agent.prompts import SYSTEM_PROMPT
from tools.tool_registry import (
    ALL_TOOLS, GRAPH_TOOL, VECTOR_TOOL, GraphQueryInput, SearchDocsInput,
    predict_diabetes_risk_tool,
)


class ScriptedChatModel(BaseChatModel):
    """Replays a fixed list of AIMessages, one per call (the last one repeats)."""

    script: List[Any]
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None,
                  run_manager=None, **kwargs) -> ChatResult:
        message = self.script[min(self.cursor, len(self.script) - 1)]
        self.cursor += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


def call(name: str, args: dict, n: int) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{n}", "type": "tool_call"}])


def _ok(tool, data):
    return json.dumps({"status": "success", "tool": tool, "data": data, "error": None})


def _stub_graph(query_type: str, entity_name: str) -> str:
    return _ok(GRAPH_TOOL, {"condition": entity_name, "query_type": query_type,
                            "results": ["Increased thirst", "Frequent urination", "Fatigue"]})


def _stub_docs(query: str, top_k: int = 3) -> str:
    return _ok(VECTOR_TOOL, [{"content": "Prediabetes: A1C 5.7% to 6.4%.", "source":
                              "Diabetes_Tests___Diagnosis_-_NIDDK.pdf", "topic": "screening", "page": 5, "distance": 0.2}])


def mock_tools():
    """Real ML tool + stub vector and graph tools, in the registry's order."""
    docs = StructuredTool.from_function(func=_stub_docs, name=VECTOR_TOOL, args_schema=SearchDocsInput,
                                        description=ALL_TOOLS[1].description)
    graph = StructuredTool.from_function(func=_stub_graph, name=GRAPH_TOOL, args_schema=GraphQueryInput,
                                         description=ALL_TOOLS[2].description)
    return [predict_diabetes_risk_tool, docs, graph]


T2D = "Type 2 Diabetes"
RISK = dict(age=50, bmi=32, hba1c_level=6.9, blood_glucose_level=170, hypertension=1, heart_disease=0)
DISCLAIMER = "This is an educational estimate, not a medical diagnosis. Please consult a qualified healthcare professional."

SCRIPTS = {
    "TC01": [
        call(GRAPH_TOOL, {"query_type": "symptoms_of", "entity_name": T2D}, 1),
        AIMessage(content="Common symptoms of Type 2 Diabetes include increased thirst, frequent urination and fatigue."),
    ],
    "TC02": [
        call("predict_diabetes_risk", RISK, 1),
        call(VECTOR_TOOL, {"query": "HbA1c threshold for diabetes"}, 2),
        call(GRAPH_TOOL, {"query_type": "screening_tests_for", "entity_name": T2D}, 3),
        AIMessage(content="Your estimated risk is High (probability 0.99). The NIDDK document (page 5) "
                          "lists the A1C ranges. " + DISCLAIMER),
    ],
    "TC03": [
        AIMessage(content="I can estimate that once I have your age, BMI, HbA1c, blood glucose, "
                          "whether you have hypertension, and whether you have heart disease. Could you share them?"),
    ],
    "TC04": [
        call("predict_diabetes_risk", dict(RISK, age=40, bmi=-15, hba1c_level=6.0, blood_glucose_level=120,
                                           hypertension=0), 1),
        AIMessage(content="A BMI of -15 is not valid: BMI must be between 10 and 70. "
                          "Please give me a corrected BMI and I will run the estimate."),
    ],
    "TC05": [
        call(GRAPH_TOOL, {"query_type": "symptoms_of", "entity_name": T2D}, 1),
        call(GRAPH_TOOL, {"query_type": "risk_factors_for", "entity_name": T2D}, 2),
        call(GRAPH_TOOL, {"query_type": "screening_tests_for", "entity_name": T2D}, 3),
        call(GRAPH_TOOL, {"query_type": "prevention_for", "entity_name": T2D}, 4),
        call(VECTOR_TOOL, {"query": "why does HbA1c matter"}, 5),  # 5th iteration: skipped by the cap
        AIMessage(content="I found symptoms, risk factors, screening tests and prevention actions. "
                          "The medical explanation and your personal risk estimate remain unresolved "
                          "because the iteration limit was reached."),
    ],
}


def make_mock_agent(scenario_id: str):
    return build_graph(ScriptedChatModel(script=SCRIPTS[scenario_id]), mock_tools(), SYSTEM_PROMPT)

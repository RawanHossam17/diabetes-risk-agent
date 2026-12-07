
"""Member 7: automated tests for the five required Agent scenarios."""

import json

import pytest
from langchain_core.messages import AIMessage

from agent.graph import build_graph, run_turn, MAX_ITERATIONS
from agent.logger import log_execution
from tests.test_scenarios import TEST_SCENARIOS


class FakeTool:
    """A predictable tool used to test Agent flow without external services."""

    def __init__(self, name):
        self.name = name

    def invoke(self, args):
        if self.name == "predict_diabetes_risk" and args.get("bmi", 0) < 0:
            result = {
                "status": "error",
                "tool": self.name,
                "data": None,
                "error": "bmi must be between 10 and 70.",
            }
        else:
            result = {
                "status": "success",
                "tool": self.name,
                "data": {
                    "mock_result": True,
                    "received_input": args,
                },
                "error": None,
            }

        return json.dumps(result)


class FakeLLM:
    """Returns predefined LLM responses in a predictable order."""

    def __init__(self, responses):
        self.responses = list(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if not self.responses:
            raise AssertionError("Unexpected extra LLM invocation.")

        return self.responses.pop(0)


def make_tool_call(name, args, number):
    """Create a simulated LLM tool call."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": f"qa-call-{number}",
                "type": "tool_call",
            }
        ],
    )


def make_final_answer(text):
    return AIMessage(content=text)


def make_tools():
    return [
        FakeTool("predict_diabetes_risk"),
        FakeTool("search_diabetes_docs"),
        FakeTool("query_medical_graph"),
    ]


VALID_ML_INPUT = {
    "age": 50,
    "bmi": 32,
    "hba1c_level": 6.9,
    "blood_glucose_level": 170,
    "hypertension": 1,
    "heart_disease": 0,
}


def execute_scenario(scenario):
    """Build and execute one scenario using a scripted LLM."""

    scenario_id = scenario["id"]

    if scenario_id == "TC01":
        responses = [
            make_tool_call(
                "query_medical_graph",
                {
                    "query_type": "symptoms_of",
                    "entity_name": "Type 2 Diabetes",
                },
                1,
            ),
            make_final_answer(
                "Mock answer: symptoms retrieved from the graph."
            ),
        ]

    elif scenario_id == "TC02":
        responses = [
            make_tool_call(
                "predict_diabetes_risk",
                VALID_ML_INPUT,
                1,
            ),
            make_tool_call(
                "search_diabetes_docs",
                {"query": "HbA1c threshold", "top_k": 3},
                2,
            ),
            make_tool_call(
                "query_medical_graph",
                {
                    "query_type": "screening_tests_for",
                    "entity_name": "Type 2 Diabetes",
                },
                3,
            ),
            make_final_answer(
                "Mock answer: results combined from all three tools."
            ),
        ]

    elif scenario_id == "TC03":
        responses = [
            make_final_answer(
                "Please provide age, BMI, HbA1c, blood glucose, "
                "hypertension, and heart disease information."
            ),
        ]

    elif scenario_id == "TC04":
        invalid_input = {
            **VALID_ML_INPUT,
            "age": 40,
            "bmi": -15,
            "hba1c_level": 6.0,
            "blood_glucose_level": 120,
            "hypertension": 0,
            "heart_disease": 0,
        }

        responses = [
            make_tool_call(
                "predict_diabetes_risk",
                invalid_input,
                1,
            ),
            make_final_answer(
                "The BMI value is invalid. Please provide a valid BMI."
            ),
        ]

    elif scenario_id == "TC05":
        # Five LLM tool requests: the fifth must not execute.
        responses = [
            make_tool_call(
                "query_medical_graph",
                {
                    "query_type": "symptoms_of",
                    "entity_name": "Type 2 Diabetes",
                },
                1,
            ),
            make_tool_call(
                "query_medical_graph",
                {
                    "query_type": "risk_factors_for",
                    "entity_name": "Type 2 Diabetes",
                },
                2,
            ),
            make_tool_call(
                "search_diabetes_docs",
                {"query": "Diabetes prevention", "top_k": 3},
                3,
            ),
            make_tool_call(
                "query_medical_graph",
                {
                    "query_type": "screening_tests_for",
                    "entity_name": "Type 2 Diabetes",
                },
                4,
            ),
            make_tool_call(
                "query_medical_graph",
                {
                    "query_type": "prevention_for",
                    "entity_name": "Type 2 Diabetes",
                },
                5,
            ),
            make_final_answer(
                "Mock fallback: previous results are available. "
                "The remaining request was not completed because "
                "the iteration limit was reached."
            ),
        ]

    else:
        raise ValueError(f"Unknown scenario ID: {scenario_id}")

    llm = FakeLLM(responses)
    app = build_graph(llm, make_tools(), "QA test system prompt")

    # Execute the scenario.
    thread_id = f"qa-{scenario_id}"

    answer, execution_log = run_turn(
        app,
        scenario["input"],
        thread_id=thread_id,
    )

    # Save the execution details in logs/test_logs.json.
    log_execution(
        execution_log,
        thread_id=thread_id,
        user_text=scenario["input"],
        reply=answer,
    )

    return answer, execution_log


@pytest.mark.parametrize(
    "scenario",
    TEST_SCENARIOS,
    ids=[scenario["id"] for scenario in TEST_SCENARIOS],
)
def test_required_agent_scenarios(scenario):
    """Run and verify all five mandatory Agent scenarios."""

    answer, log = execute_scenario(scenario)

    assert isinstance(answer, str)
    assert answer.strip(), "The Agent should return a non-empty answer."

    tool_entries = [
        entry for entry in log
        if entry.get("action") == "call_tool"
    ]

    if scenario["id"] == "TC01":
        assert len(tool_entries) == 1
        assert tool_entries[0]["tool_name"] == "query_medical_graph"

    elif scenario["id"] == "TC02":
        actual_tools = [
            entry["tool_name"] for entry in tool_entries
        ]

        assert actual_tools == [
            "predict_diabetes_risk",
            "search_diabetes_docs",
            "query_medical_graph",
        ]

    elif scenario["id"] == "TC03":
        assert len(tool_entries) == 0
        assert any(
            entry.get("action") == "finish_or_ask_user"
            for entry in log
        )

    elif scenario["id"] == "TC04":
        assert len(tool_entries) == 1

        output = tool_entries[0]["tool_output"]

        assert output["status"] == "error"
        assert "bmi" in output["error"].lower()

    elif scenario["id"] == "TC05":
        limit_entries = [
            entry for entry in log
            if entry.get("action") == "iteration_limit"
        ]

        assert len(limit_entries) == 1
        assert limit_entries[0]["iteration"] == MAX_ITERATIONS
        assert len(tool_entries) == MAX_ITERATIONS - 1

        # Verify that every executed tool call has input and output.
        for entry in tool_entries:
            assert "tool_input" in entry
            assert "tool_output" in entry



"""Member 7: implement and run the five required scenarios."""
import pytest

@pytest.mark.parametrize("scenario", [
    "ml_only_request",
    "educational_retrieval",
    "knowledge_graph_query",
    "multi_tool_request",
    "missing_information_or_tool_error",
])
def test_scenario_placeholder(scenario):
    pytest.skip(f"Implement scenario: {scenario}")

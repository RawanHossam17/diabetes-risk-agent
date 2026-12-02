"""Member 1: shared LangGraph state."""
from typing import TypedDict, Annotated, Any
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    tool_results: list[dict[str, Any]]
    iteration_count: int

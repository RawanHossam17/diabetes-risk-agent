from typing import Annotated, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    iteration_count: int           
    max_iterations: int         
    tool_results: list[dict]   
    execution_log: list[dict]      
    last_tool_error: Optional[str] 

"""Builds the compiled LangGraph agent (LLM + the three tools + system prompt).

Shared by the UI and the live test runner so both exercise the same agent.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

from agent.graph import build_graph
from agent.prompts import SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parents[1]


class AgentSetupError(RuntimeError):
    """Raised with a user-readable message when the agent cannot be created."""


def create_agent():
    load_dotenv(ROOT / ".env")  # never overrides variables already set in the shell
    if not os.getenv("OPENAI_API_KEY"):
        raise AgentSetupError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=os.getenv("LLM_MODEL", "gpt-4o-mini"), temperature=0)
        from tools.tool_registry import ALL_TOOLS
    except Exception as exc:
        raise AgentSetupError(f"Could not initialise the agent: {exc}") from exc
    return build_graph(llm, ALL_TOOLS, SYSTEM_PROMPT)

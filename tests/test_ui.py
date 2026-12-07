"""Offline UI tests: Streamlit via AppTest and the terminal chat, both with a scripted agent."""
import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import agent.factory
import ui.app as ui_app
from agent.factory import AgentSetupError
from agent.graph import build_graph
from agent.prompts import SYSTEM_PROMPT
from tests.mock_support import GRAPH_TOOL, T2D, ScriptedChatModel, call, mock_tools

APP = str(ui_app.ROOT / "ui" / "app.py")


@pytest.fixture(autouse=True)
def isolated_session_log(tmp_path, monkeypatch):
    import streamlit as st

    st.cache_resource.clear()  # the UI caches its agent; each test must build its own
    import agent.logger

    monkeypatch.setattr(agent.logger, "SESSION_LOG_PATH", tmp_path / "session.json")  # AppTest re-imports from here
    monkeypatch.setattr(ui_app, "SESSION_LOG_PATH", tmp_path / "session.json")


def scripted_agent(*messages):
    return build_graph(ScriptedChatModel(script=list(messages)), mock_tools(), SYSTEM_PROMPT)


def symptoms_agent():
    return scripted_agent(call(GRAPH_TOOL, {"query_type": "symptoms_of", "entity_name": T2D}, 1),
                          AIMessage(content="Symptoms include increased thirst."))


def test_streamlit_chat_shows_answer_and_steps(monkeypatch):
    monkeypatch.setattr(agent.factory, "create_agent", symptoms_agent)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.chat_input[0].set_value("What are the symptoms of Type 2 Diabetes?").run()
    assert not at.exception
    assert [m.markdown[0].value for m in at.chat_message][-1] == "Symptoms include increased thirst."
    assert any("Agent steps (2)" in e.label for e in at.expander)
    assert any("query_medical_graph" in m.value for m in at.markdown)


def test_streamlit_shows_setup_error_instead_of_crashing(monkeypatch):
    def broken():
        raise AgentSetupError("OPENAI_API_KEY is not set.")

    monkeypatch.setattr(agent.factory, "create_agent", broken)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("OPENAI_API_KEY" in e.value for e in at.error)


def test_streamlit_survives_agent_exception(monkeypatch):
    class Boom:
        def invoke(self, *a, **k):
            raise RuntimeError("llm exploded")

    monkeypatch.setattr(agent.factory, "create_agent", lambda: Boom())
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("hello").run()
    assert not at.exception
    assert "llm exploded" in at.chat_message[-1].markdown[0].value


def test_cli_chat_roundtrip_and_commands():
    inputs = iter(["", "What are the symptoms?", "/log", "/new", "/quit"])
    out = []
    code = ui_app.run_cli(agent=symptoms_agent(), input_fn=lambda _: next(inputs), print_fn=out.append)
    text = "\n".join(out)
    assert code == 0
    assert "Symptoms include increased thirst." in text
    assert "called `query_medical_graph`" in text
    assert "Started a new conversation." in text


def test_cli_reports_setup_problem(monkeypatch):
    def broken():
        raise AgentSetupError("no key")

    monkeypatch.setattr(agent.factory, "create_agent", broken)
    out = []
    assert ui_app.run_cli(input_fn=lambda _: "", print_fn=out.append) == 1
    assert "no key" in out[0]


def test_session_log_written_per_turn(tmp_path):
    ui_app.ask(symptoms_agent(), "symptoms?", "t1")
    import json
    rows = json.loads((tmp_path / "session.json").read_text())
    assert [r["action"] for r in rows] == ["call_tool", "finish_or_ask_user"]
    assert rows[0]["thread_id"] == "t1" and rows[0]["user_message"] == "symptoms?"

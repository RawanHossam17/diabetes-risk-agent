"""Member 6: Gradio chat UI showing the agent response and per-iteration logs.

Run from the project root:
    python -m ui.app
then open http://127.0.0.1:7860

Needs OPENAI_API_KEY (and LLM_MODEL) in .env. Neo4j / Chroma are only needed when the
agent actually calls those tools; if they are down, the agent reports the tool error
and the UI shows it in the log panel instead of crashing.
"""
import json
import os
import sys
import threading
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # lets `python ui/app.py` work as well as `python -m ui.app`
    sys.path.insert(0, str(ROOT))

import gradio as gr
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from agent.graph import MAX_ITERATIONS, build_graph, run_turn
from agent.logger import get_logger, log_execution
from agent.prompts import SYSTEM_PROMPT

log = get_logger("ui")

EXAMPLES = [
    "What are the common symptoms of Type 2 Diabetes?",
    "Age 50, BMI 32, HbA1c 6.9, glucose 170, hypertension yes, heart disease no. "
    "Assess my risk, explain the HbA1c threshold, and list screening tests.",
    "Can you calculate my diabetes risk right now?",
    "Assess my risk with age 40, BMI -15, HbA1c 6.0, glucose 120, hypertension no, heart disease no.",
]

DISCLAIMER = (
    "Educational tool only - **not** a medical diagnosis. "
    "Please consult a qualified healthcare professional."
)

TABLE_HEADERS = ["#", "Action", "Tool", "Status", "Input", "Output (preview)"]
STATUS_ICON = {"success": "✅ success", "error": "❌ error", "limit": "⚠️ limit"}

# --------------------------------------------------------------------------
# Agent (built once, on first message, so the UI always starts)
# --------------------------------------------------------------------------
_agent = None
_agent_lock = threading.Lock()


def get_agent():
    global _agent
    with _agent_lock:
        if _agent is None:
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is empty. Add a provider API key to the .env file and restart the app.")
            from langchain_openai import ChatOpenAI
            from tools.tool_registry import ALL_TOOLS

            model_name = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
            llm_options = {"temperature": 0}
            if api_key.startswith("gsk_"):
                # Groq accepts the OpenAI client protocol at this endpoint.
                # GPT-OSS 120B supports local tool calling on Groq.
                llm_options["base_url"] = "https://api.groq.com/openai/v1"
                if not model_name or model_name == "gpt-4o-mini":
                    model_name = "openai/gpt-oss-120b"
                log.info("Detected Groq API key; using the Groq OpenAI-compatible endpoint")
            llm = ChatOpenAI(
                model=model_name,
                api_key=api_key,
                **llm_options,
            )
            _agent = build_graph(llm, ALL_TOOLS, SYSTEM_PROMPT)
            log.info("Agent built (model=%s)", llm.model_name)
        return _agent


# --------------------------------------------------------------------------
# Helpers for the log panel
# --------------------------------------------------------------------------
def _short(value, limit=90) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def rows_to_table(rows: list) -> list:
    table = []
    for r in rows:
        res = r.get("result") or {}
        table.append([
            r.get("iteration"),
            r.get("action"),
            res.get("tool_name", "-"),
            STATUS_ICON.get(r.get("status"), r.get("status")),
            _short(res.get("tool_input")),
            _short(res.get("tool_output")),
        ])
    return table


def counter_text(rows: list) -> str:
    used = max((r.get("iteration") or 0) for r in rows) if rows else 0
    tools = [r["result"]["tool_name"] for r in rows if (r.get("result") or {}).get("tool_name")]
    line = f"**Iterations used:** {used} / {MAX_ITERATIONS}"
    if tools:
        line += "  \n**Tools called:** " + " → ".join(tools)
    elif rows:
        line += "  \n**Tools called:** none"
    return line


# --------------------------------------------------------------------------
# Chat handler
# --------------------------------------------------------------------------
def respond(message, history, thread_id):
    message = (message or "").strip()
    history = list(history or [])
    if not message:
        return history, "", gr.skip(), gr.skip(), gr.skip()

    history.append({"role": "user", "content": message})
    log.info("thread=%s user: %s", thread_id, _short(message, 200))

    try:
        reply, execution_log = run_turn(get_agent(), message, thread_id=thread_id)
    except Exception as exc:  # never let the UI die
        log.exception("Agent turn failed")
        reply = f"⚠️ Something went wrong: {exc}"
        execution_log = [{"iteration": 1, "action": "llm_error", "tool_output": str(exc)}]

    rows = log_execution(execution_log, thread_id=thread_id, user_text=message, reply=reply)
    history.append({"role": "assistant", "content": reply or "(empty reply)"})
    return history, "", rows_to_table(rows), rows, counter_text(rows)


def reset_chat():
    """New conversation = new thread id, so the agent's memory starts empty."""
    return [], "", uuid.uuid4().hex[:12], [], [], "_No turns yet._"


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Diabetes Risk Assessment Assistant") as demo:
        thread_id = gr.State(lambda: uuid.uuid4().hex[:12])

        gr.Markdown("# 🩺 Diabetes Risk Assessment Assistant")
        gr.Markdown(DISCLAIMER)

        with gr.Row():
            with gr.Column(scale=6):
                try:  # Gradio 5.x needs type="messages"; Gradio 6 removed the argument
                    chatbot = gr.Chatbot(type="messages", height=520, label="Assistant")
                except TypeError:
                    chatbot = gr.Chatbot(height=520, label="Assistant")
                with gr.Row():
                    msg = gr.Textbox(placeholder="Ask about diabetes or give your health values…",
                                     show_label=False, container=False, scale=8, lines=1)
                    send = gr.Button("Send", variant="primary", scale=1)
                gr.Examples(examples=EXAMPLES, inputs=msg, label="Try one of the test scenarios")
                new_chat = gr.Button("🗑️ New conversation", size="sm")

            with gr.Column(scale=5):
                gr.Markdown("### Execution log (last turn)")
                counter = gr.Markdown("_No turns yet._")
                table = gr.Dataframe(headers=TABLE_HEADERS, value=[], interactive=False, wrap=True)
                with gr.Accordion("Raw JSON (as written to logs/test_logs.json)", open=False):
                    raw = gr.JSON(value=[])
                gr.Markdown("_Every iteration is also saved to `logs/test_logs.json` and `logs/agent.log`._")

        outputs = [chatbot, msg, table, raw, counter]
        msg.submit(respond, [msg, chatbot, thread_id], outputs)
        send.click(respond, [msg, chatbot, thread_id], outputs)
        new_chat.click(reset_chat, None, [chatbot, msg, thread_id, table, raw, counter])

    return demo


def main():
    log.info("Starting Diabetes Risk Assessment UI")
    demo = build_ui().queue()
    try:  # Gradio 6: theme is passed to launch()
        demo.launch(theme=gr.themes.Soft())
    except TypeError:  # Gradio 5.x
        demo.launch()


if __name__ == "__main__":
    main()


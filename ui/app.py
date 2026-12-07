"""Member 6: chat UI showing the agent's response and per-iteration execution logs.

    python -m ui.app          # opens the Streamlit chat UI
    python -m ui.app --cli    # plain terminal chat
    streamlit run ui/app.py   # same as the first command
"""
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run ui/app.py` only puts ui/ on the path
    sys.path.insert(0, str(ROOT))

from agent.factory import AgentSetupError  # noqa: E402
from agent.graph import MAX_ITERATIONS, run_turn  # noqa: E402
from agent.logger import SESSION_LOG_PATH, entry_status, log_execution  # noqa: E402

TITLE = "Diabetes Risk Assessment Assistant"
DISCLAIMER = "Educational use only. This is not a medical diagnosis or treatment advice."
EXAMPLES = {
    "Symptoms of Type 2 Diabetes": "What are the common symptoms of Type 2 Diabetes?",
    "What does HbA1c mean?": "What HbA1c range means prediabetes?",
    "Estimate my risk": "Can you calculate my diabetes risk right now?",
}
STATUS_ICON = {"success": "✅", "error": "⚠️", "limit": "⛔"}


def describe_entry(entry: dict) -> str:
    """One-line summary of an execution_log entry."""
    icon = STATUS_ICON[entry_status(entry)]
    action = entry.get("action", "?")
    if action == "call_tool":
        what = f"called `{entry.get('tool_name')}`"
    elif action == "iteration_limit":
        what = f"iteration limit reached; skipped `{entry.get('tool_name')}`"
    elif action == "llm_error":
        what = "language model error"
    else:
        what = "wrote the final answer / asked a question"
    return f"{icon} Iteration {entry.get('iteration')}: {what}"


def ask(agent, text: str, thread_id: str):
    """Run one turn. Never raises: returns (answer, log); the log is persisted for the session."""
    try:
        answer, log = run_turn(agent, text, thread_id=thread_id)
    except Exception as exc:
        return f"Sorry, something went wrong: {exc}", [
            {"iteration": 0, "action": "llm_error", "tool_output": str(exc)}]
    try:
        log_execution(log, path=SESSION_LOG_PATH, thread_id=thread_id, user_message=text)
    except OSError:
        pass  # a read-only disk must not break the chat
    return str(answer), log


# ------------------------------------------------------------------ terminal UI
def run_cli(agent=None, input_fn=input, print_fn=print):
    if agent is None:
        from agent.factory import create_agent
        try:
            agent = create_agent()
        except AgentSetupError as exc:
            print_fn(f"Setup problem: {exc}")
            return 1
    thread_id = uuid.uuid4().hex
    print_fn(f"{TITLE}\n{DISCLAIMER}\nCommands: /new (new conversation), /log (last steps), /quit\n")
    last_log = []
    while True:
        try:
            text = input_fn("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print_fn("")
            return 0
        if not text:
            continue
        if text == "/quit":
            return 0
        if text == "/new":
            thread_id, last_log = uuid.uuid4().hex, []
            print_fn("Started a new conversation.")
            continue
        if text == "/log":
            print_fn("\n".join(describe_entry(e) for e in last_log) or "No steps yet.")
            continue
        answer, last_log = ask(agent, text, thread_id)
        print_fn(f"\nassistant> {answer}\n")
        print_fn("\n".join("  " + describe_entry(e) for e in last_log) + "\n")


# ------------------------------------------------------------------ Streamlit UI
def render_streamlit():
    import streamlit as st

    st.set_page_config(page_title=TITLE, page_icon="🩺")
    st.title(f"🩺 {TITLE}")
    st.caption(DISCLAIMER)

    @st.cache_resource(show_spinner="Starting the agent…")
    def load_agent():
        from agent.factory import create_agent
        return create_agent()

    try:
        agent = load_agent()
    except AgentSetupError as exc:
        st.error(f"The agent could not start. {exc}")
        st.stop()

    ss = st.session_state
    ss.setdefault("thread_id", uuid.uuid4().hex)
    ss.setdefault("history", [])  # [{"role", "content", "log"}]

    def show_log(log, expanded=False):
        with st.expander(f"Agent steps ({len(log)})", expanded=expanded):
            if not log:
                st.write("No steps recorded.")
            for e in log:
                st.markdown(describe_entry(e))
                if e.get("tool_input"):
                    st.json(e["tool_input"], expanded=False)
                if e.get("tool_output") is not None:
                    out = e["tool_output"]
                    if isinstance(out, dict):
                        st.json(out, expanded=False)
                    else:
                        st.code(str(out))

    with st.sidebar:
        st.subheader("Try an example")
        for label, text in EXAMPLES.items():
            if st.button(label, use_container_width=True):
                ss["pending"] = text
        st.divider()
        if st.button("New conversation", use_container_width=True):
            ss["thread_id"], ss["history"] = uuid.uuid4().hex, []
            st.rerun()
        st.caption(f"Up to {MAX_ITERATIONS} agent iterations per question. "
                   "Steps are logged to logs/session_logs.json.")

    for msg in ss["history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("log") is not None:
                show_log(msg["log"])

    prompt = st.chat_input("Ask about diabetes, or share your health values for a risk estimate")
    prompt = prompt or ss.pop("pending", None)
    if prompt:
        ss["history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                answer, log = ask(agent, prompt, ss["thread_id"])
            st.markdown(answer)
            show_log(log, expanded=True)
        ss["history"].append({"role": "assistant", "content": answer, "log": log})


# ------------------------------------------------------------------ entry point
def _in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        return False


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if _in_streamlit():
        render_streamlit()
        return 0
    if "--cli" in argv:
        return run_cli()
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())], cwd=ROOT)


if __name__ == "__main__":
    code = main()
    if not _in_streamlit():  # sys.exit inside a Streamlit script run would end the script abruptly
        sys.exit(code)

"""Member 6: execution logging.

Two outputs:
  * logs/test_logs.json  - JSON array, one row per agent iteration (used by QA / report).
  * logs/agent.log       - human-readable text log (git-ignored via *.log).

`log_iteration()` keeps its original signature, so existing callers keep working.
`log_execution()` converts the `execution_log` returned by `agent.graph.run_turn()`
into rows, writes them, and hands the same rows back so the UI can display them.
"""
import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs/test_logs.json"
TEXT_LOG_PATH = ROOT / "logs/agent.log"

_lock = threading.Lock()  # Gradio can run several requests at once
_text_logger = None


# --------------------------------------------------------------------------
# Plain text logger
# --------------------------------------------------------------------------
def get_logger(name: str = "agent") -> logging.Logger:
    """Console + logs/agent.log logger (configured once)."""
    global _text_logger
    if _text_logger is None:
        TEXT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        base = logging.getLogger("diabetes_agent")
        base.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
        base.propagate = False
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
        for handler in (logging.StreamHandler(), logging.FileHandler(TEXT_LOG_PATH, encoding="utf-8")):
            handler.setFormatter(fmt)
            base.addHandler(handler)
        _text_logger = base
    return logging.getLogger(f"diabetes_agent.{name}")


# --------------------------------------------------------------------------
# JSON iteration log
# --------------------------------------------------------------------------
def _read_rows() -> list:
    """Read the JSON array; if the file is corrupt, keep a .bak copy and start fresh."""
    if not (LOG_PATH.exists() and LOG_PATH.stat().st_size):
        return []
    try:
        rows = json.loads(LOG_PATH.read_text(encoding="utf-8"))
        return rows if isinstance(rows, list) else []
    except ValueError:
        LOG_PATH.replace(LOG_PATH.with_suffix(".json.bak"))
        return []


def _write_rows(rows: list) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LOG_PATH.with_suffix(".json.tmp")  # write-then-rename: never leaves a half-written file
    tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(LOG_PATH)


def _make_row(iteration, action, result, status, **extra) -> dict:
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "iteration": iteration,
        "action": action,
        "status": status,
        "result": result,
    }
    row.update({k: v for k, v in extra.items() if v is not None})
    return row


def log_iteration(iteration: int, action: str, result=None, status="success", **extra) -> dict:
    """Append one per-iteration record to logs/test_logs.json (original API, unchanged)."""
    row = _make_row(iteration, action, result, status, **extra)
    with _lock:
        rows = _read_rows()
        rows.append(row)
        _write_rows(rows)
    return row


def entry_status(entry: dict) -> str:
    """Map one `execution_log` entry from agent.graph to success / error / limit."""
    if entry.get("action") == "llm_error":
        return "error"
    if entry.get("action") == "iteration_limit":
        return "limit"
    output = entry.get("tool_output")
    if isinstance(output, dict) and output.get("status") == "error":
        return "error"
    return "success"


def log_execution(execution_log: list, thread_id: str = None, user_text: str = None, reply: str = None) -> list:
    """Write every entry of one agent turn to test_logs.json (single write) and agent.log.

    Returns the rows written, so the UI can show exactly what was logged.
    """
    log = get_logger("execution")
    rows = []
    for entry in execution_log or []:
        status = entry_status(entry)
        result = {k: v for k, v in entry.items() if k not in ("iteration", "action")}
        rows.append(_make_row(entry.get("iteration"), entry.get("action"), result, status, thread_id=thread_id))
        log.log(
            logging.WARNING if status != "success" else logging.INFO,
            "thread=%s iter=%s action=%s tool=%s status=%s",
            thread_id, entry.get("iteration"), entry.get("action"), entry.get("tool_name", "-"), status,
        )
    if rows:
        # Store the question/answer once, on the last row of the turn, to keep the file readable.
        rows[-1]["user_input"] = user_text
        rows[-1]["final_answer"] = reply
        with _lock:
            all_rows = _read_rows()
            all_rows.extend(rows)
            _write_rows(all_rows)
    log.info("thread=%s turn finished: %d iteration(s)", thread_id, len(rows))
    return rows


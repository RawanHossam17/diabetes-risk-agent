"""Member 6: append per-iteration records to a JSON log (default logs/test_logs.json)."""
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs/test_logs.json"
SESSION_LOG_PATH = ROOT / "logs/session_logs.json"


def entry_status(entry: dict) -> str:
    """success | error | limit, derived from one execution_log entry."""
    if entry.get("action") == "llm_error":
        return "error"
    if entry.get("action") == "iteration_limit":
        return "limit"
    output = entry.get("tool_output")
    if isinstance(output, dict) and output.get("status") == "error":
        return "error"
    return "success"


def _read(path: Path) -> list:
    if not path.exists() or not path.stat().st_size:
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(rows, list):
            return rows
    except ValueError:
        pass
    # unreadable log: keep it for inspection instead of crashing or silently erasing it
    path.replace(path.with_suffix(path.suffix + ".corrupt"))
    return []


def _write(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _row(iteration, action, result, status, extra) -> dict:
    return {"timestamp": datetime.now(timezone.utc).isoformat(), **extra,
            "iteration": iteration, "action": action, "status": status, "result": result}


def log_iteration(iteration: int, action: str, result=None, status="success", path=None, **extra):
    path = Path(path) if path else LOG_PATH
    rows = _read(path)
    rows.append(_row(iteration, action, result, status, extra))
    _write(path, rows)


def log_execution(entries: list, path=None, **extra):
    """Append every entry of one agent turn (state['execution_log']) in a single write."""
    path = Path(path) if path else LOG_PATH
    rows = _read(path)
    for e in entries:
        result = {k: v for k, v in e.items() if k not in ("iteration", "action")}
        rows.append(_row(e.get("iteration"), e.get("action"), result or None, entry_status(e), extra))
    _write(path, rows)


def reset_log(path=None):
    _write(Path(path) if path else LOG_PATH, [])

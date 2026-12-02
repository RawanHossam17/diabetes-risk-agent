"""Member 6: append per-iteration records to logs/test_logs.json."""
import json
from pathlib import Path
from datetime import datetime, timezone
ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs/test_logs.json"

def log_iteration(iteration: int, action: str, result=None, status="success"):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(LOG_PATH.read_text(encoding="utf-8")) if LOG_PATH.exists() and LOG_PATH.stat().st_size else []
    rows.append({"timestamp":datetime.now(timezone.utc).isoformat(),"iteration":iteration,"action":action,"status":status,"result":result})
    LOG_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

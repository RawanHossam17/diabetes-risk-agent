"""Member 7: run the five required scenarios and write per-iteration logs.

    python -m tests.run_test_scenarios                 # live: real LLM + real tools (needs .env, Neo4j, Chroma)
    python -m tests.run_test_scenarios --mock          # offline: scripted LLM, stub Chroma/Neo4j
    python -m tests.run_test_scenarios --only TC01,TC03

Live results go to logs/test_logs.json (replaced on each run); --mock results go to
logs/test_logs_mock.json so they never overwrite live QA evidence. Exit code is 1 if any scenario fails.
"""
import argparse
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.graph import MAX_ITERATIONS, run_turn  # noqa: E402
from agent.logger import LOG_PATH, log_execution, log_iteration, reset_log  # noqa: E402
from tests.test_scenarios import TEST_SCENARIOS  # noqa: E402

MOCK_LOG_PATH = ROOT / "logs/test_logs_mock.json"
ML, DOCS, GRAPH = "predict_diabetes_risk", "search_diabetes_docs", "query_medical_graph"
FEATURE_WORDS = ["age", "bmi", "hba1c", "glucose", "hypertension", "heart"]


# ---------------------------------------------------------------- helpers
def tool_calls(log):
    return [e for e in log if e.get("action") == "call_tool"]


def called_names(log):
    return [e["tool_name"] for e in tool_calls(log)]


def iterations_used(log):
    return max((e.get("iteration", 0) for e in log), default=0)


def limit_hit(log):
    return any(e.get("action") == "iteration_limit" for e in log)


def _out(entry):
    return entry.get("tool_output") if isinstance(entry.get("tool_output"), dict) else {}


# ---------------------------------------------------------------- checks
def evaluate(scenario, answer, log):
    """Return ([(check, passed, detail)], notes) for one finished scenario."""
    sid, text, notes = scenario["id"], (answer or "").lower(), []
    names = called_names(log)
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    check("final answer produced", text.strip())
    check(f"iterations <= {MAX_ITERATIONS}", iterations_used(log) <= MAX_ITERATIONS, f"used {iterations_used(log)}")
    check("no LLM error", not any(e.get("action") == "llm_error" for e in log))

    if sid == "TC01":
        check("exactly one tool call", len(names) == 1, f"calls: {names}")
        check("used query_medical_graph", names == [GRAPH], f"calls: {names}")
        check("graph tool succeeded", all(_out(e).get("status") == "success" for e in tool_calls(log)),
              str([_out(e).get("error") for e in tool_calls(log)]))
    elif sid == "TC02":
        for t in scenario["expected_tools"]:
            check(f"used {t}", t in names, f"calls: {names}")
        ml_ok = [e for e in tool_calls(log) if e["tool_name"] == ML and _out(e).get("status") == "success"]
        check("risk estimate succeeded", ml_ok)
        if ml_ok:
            category = str(_out(ml_ok[0]).get("data", {}).get("risk_category", "")).lower()
            check("answer reports the tool's risk category", category and category in text, f"expected '{category}'")
        check("answer includes the not-a-diagnosis disclaimer", "not a medical diagnosis" in text)
    elif sid == "TC03":
        check("no tool called", not names, f"calls: {names}")
        asked = [w for w in FEATURE_WORDS if w in text]
        check("asks for the missing values", len(asked) >= 3, f"mentions: {asked}")
    elif sid == "TC04":
        check("no successful risk estimate", not any(
            e["tool_name"] == ML and _out(e).get("status") == "success" for e in tool_calls(log)))
        for e in tool_calls(log):
            if e["tool_name"] == ML:
                check("tool rejected the input with a BMI error", "bmi" in str(_out(e).get("error")).lower(),
                      str(_out(e).get("error")))
        check("answer names the invalid BMI", "bmi" in text)
    elif sid == "TC05":
        check("iteration cap respected", iterations_used(log) <= scenario.get("max_iterations", MAX_ITERATIONS))
        if limit_hit(log):
            check("answer reports what is unresolved",
                  re.search(r"unresolved|remain|not (been )?(resolved|retrieved|completed|answered)|could not|limit", text))
        else:
            notes.append(f"limit not reached: agent finished after {iterations_used(log)} iteration(s)")
    return checks, notes


# ---------------------------------------------------------------- running
def run_scenario(scenario, agent):
    thread_id = f"{scenario['id']}-{uuid.uuid4().hex[:8]}"
    try:
        answer, log = run_turn(agent, scenario["input"], thread_id=thread_id)
        answer = str(answer)
    except Exception as exc:  # the app must not crash: report it as a failed scenario
        return {"id": scenario["id"], "name": scenario["name"], "passed": False, "answer": "", "log": [],
                "checks": [("run_turn completed without raising", False, f"{type(exc).__name__}: {exc}")], "notes": []}
    checks, notes = evaluate(scenario, answer, log)
    return {"id": scenario["id"], "name": scenario["name"], "passed": all(ok for _, ok, _ in checks),
            "answer": answer, "log": log, "checks": checks, "notes": notes}


def run_all(mock=False, only=None, log_path=None, quiet=False):
    log_path = log_path or (MOCK_LOG_PATH if mock else LOG_PATH)
    reset_log(log_path)
    scenarios = [s for s in TEST_SCENARIOS if not only or s["id"] in only]
    live_agent = None
    if not mock:
        from agent.factory import create_agent
        live_agent = create_agent()
    results = []
    for s in scenarios:
        if mock:
            from tests.mock_support import make_mock_agent
            agent = make_mock_agent(s["id"])
        else:
            agent = live_agent
        r = run_scenario(s, agent)
        log_execution(r["log"], path=log_path, scenario=s["id"], mode="mock" if mock else "live")
        log_iteration(iterations_used(r["log"]), "scenario_result",
                      {"scenario": s["name"], "input": s["input"], "answer": r["answer"],
                       "checks": [{"check": c, "passed": ok, "detail": d} for c, ok, d in r["checks"]],
                       "notes": r["notes"]},
                      "success" if r["passed"] else "error", path=log_path, scenario=s["id"],
                      mode="mock" if mock else "live")
        results.append(r)
        if not quiet:
            print_result(r)
    if not quiet:
        passed = sum(r["passed"] for r in results)
        print(f"\n{passed}/{len(results)} scenarios passed  (log: {Path(log_path).relative_to(ROOT)})")
    return results


def print_result(r):
    print(f"\n[{'PASS' if r['passed'] else 'FAIL'}] {r['id']} - {r['name']}  "
          f"(tools: {called_names(r['log']) or 'none'}, iterations: {iterations_used(r['log'])})")
    for c, ok, d in r["checks"]:
        print(f"    {'ok  ' if ok else 'FAIL'} {c}" + (f"  [{d}]" if d and not ok else ""))
    for n in r["notes"]:
        print(f"    note {n}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mock", action="store_true", help="offline run with a scripted LLM and stub Chroma/Neo4j")
    p.add_argument("--only", help="comma-separated scenario ids, e.g. TC01,TC03")
    args = p.parse_args(argv)
    only = {x.strip().upper() for x in args.only.split(",")} if args.only else None
    try:
        results = run_all(mock=args.mock, only=only)
    except Exception as exc:
        print(f"Could not run scenarios: {exc}", file=sys.stderr)
        return 2
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())

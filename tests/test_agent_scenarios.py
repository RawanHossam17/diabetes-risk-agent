"""Offline tests: scenario checks + runner + logger (no API key, Neo4j or Chroma needed)."""
import json

import pytest

from agent.logger import log_execution, log_iteration
from tests.mock_support import make_mock_agent
from tests.run_test_scenarios import evaluate, run_all, run_scenario
from tests.test_scenarios import TEST_SCENARIOS

BY_ID = {s["id"]: s for s in TEST_SCENARIOS}


def call_entry(i, tool, status="success", error=None):
    return {"iteration": i, "action": "call_tool", "tool_name": tool, "tool_input": {},
            "tool_output": {"status": status, "tool": tool, "data": {"risk_category": "High"}, "error": error}}


def finish(i):
    return {"iteration": i, "action": "finish_or_ask_user"}


def failed(sid, answer, log):
    checks, _ = evaluate(BY_ID[sid], answer, log)
    return [c for c, ok, _ in checks if not ok]


# ---- the five scenarios pass against the scripted agent -------------------
@pytest.mark.parametrize("scenario", TEST_SCENARIOS, ids=lambda s: s["id"])
def test_scenario_passes_with_scripted_agent(scenario):
    result = run_scenario(scenario, make_mock_agent(scenario["id"]))
    assert result["passed"], [c for c in result["checks"] if not c[1]]


def test_tc05_really_hits_the_iteration_cap():
    result = run_scenario(BY_ID["TC05"], make_mock_agent("TC05"))
    assert [e["action"] for e in result["log"]][-1] == "iteration_limit"
    assert len([e for e in result["log"] if e["action"] == "call_tool"]) == 4  # 5th call skipped


# ---- the checks can actually fail ----------------------------------------
def test_tc01_fails_on_extra_or_wrong_tool():
    log = [call_entry(1, "query_medical_graph"), call_entry(2, "search_diabetes_docs"), finish(3)]
    assert "exactly one tool call" in failed("TC01", "symptoms", log)
    assert "used query_medical_graph" in failed("TC01", "symptoms", [call_entry(1, "search_diabetes_docs"), finish(2)])


def test_tc02_fails_without_disclaimer_or_a_tool():
    log = [call_entry(1, "predict_diabetes_risk"), call_entry(2, "search_diabetes_docs"),
           call_entry(3, "query_medical_graph"), finish(4)]
    assert failed("TC02", "Your risk is High.", log) == ["answer includes the not-a-diagnosis disclaimer"]
    assert "used query_medical_graph" in failed("TC02", "High. not a medical diagnosis", log[:2] + [finish(3)])


def test_tc03_fails_if_a_tool_is_called_or_nothing_is_asked():
    assert "no tool called" in failed("TC03", "age bmi hba1c glucose?", [call_entry(1, "predict_diabetes_risk"), finish(2)])
    assert "asks for the missing values" in failed("TC03", "Sure, here you go.", [finish(1)])


def test_tc04_fails_if_invalid_bmi_was_accepted():
    assert "no successful risk estimate" in failed("TC04", "Your BMI result is high", [call_entry(1, "predict_diabetes_risk"), finish(2)])


def test_tc05_fails_if_limit_hit_without_reporting_unresolved():
    log = [call_entry(i, "query_medical_graph") for i in range(1, 5)] + [{"iteration": 5, "action": "iteration_limit"}]
    assert "answer reports what is unresolved" in failed("TC05", "Here is everything.", log)


def test_empty_answer_and_runaway_iterations_fail():
    f = failed("TC03", "", [finish(7)])
    assert "final answer produced" in f and "iterations <= 5" in f


# ---- runner robustness and logging ---------------------------------------
def test_run_scenario_reports_a_crashing_agent_instead_of_raising():
    class Boom:
        def invoke(self, *a, **k):
            raise RuntimeError("boom")

    result = run_scenario(BY_ID["TC01"], Boom())
    assert not result["passed"] and "boom" in result["checks"][0][2]


def test_run_all_writes_valid_log_with_every_scenario(tmp_path):
    path = tmp_path / "log.json"
    results = run_all(mock=True, log_path=path, quiet=True)
    assert all(r["passed"] for r in results)
    rows = json.loads(path.read_text())
    assert {r["scenario"] for r in rows} == set(BY_ID)
    assert sum(r["action"] == "scenario_result" for r in rows) == 5
    assert all({"timestamp", "iteration", "action", "status", "result", "mode"} <= r.keys() for r in rows)


def test_run_all_only_filter(tmp_path):
    assert [r["id"] for r in run_all(mock=True, only={"TC03"}, log_path=tmp_path / "l.json", quiet=True)] == ["TC03"]


def test_logger_survives_a_corrupt_log_file(tmp_path):
    path = tmp_path / "log.json"
    path.write_text("[]\\n")  # the literal-backslash-n corruption the repo shipped with
    log_iteration(1, "x", path=path)
    assert len(json.loads(path.read_text())) == 1
    assert path.with_suffix(".json.corrupt").exists()


def test_logger_marks_error_status(tmp_path):
    path = tmp_path / "log.json"
    log_execution([call_entry(1, "query_medical_graph", "error", "down")], path=path)
    assert json.loads(path.read_text())[0]["status"] == "error"

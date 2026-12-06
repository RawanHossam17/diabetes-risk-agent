
"""
QA Test Scenarios
Diabetes Risk Assessment Assistant

Defines the five mandatory test scenarios
required by the project specification.
"""

TEST_SCENARIOS = [
    {
        "id": "TC01",
        "name": "Early Stop - Single Tool",
        "input": "What are the common symptoms of Type 2 Diabetes?",
        "expected_tools": ["query_medical_graph"],
        "expected_tool_calls": 1,
        "expected_behavior": (
            "The agent retrieves symptoms from Neo4j "
            "and finishes without calling unnecessary tools."
        ),
    },
    {
        "id": "TC02",
        "name": "Multi-Tool Chaining",
        "input": (
            "Age 50, BMI 32, HbA1c 6.9, glucose 170, "
            "hypertension yes, heart disease no. Assess my risk, explain "
            "the HbA1c threshold, and list screening tests."
        ),
        "expected_tools": [
            "predict_diabetes_risk",
            "search_diabetes_docs",
            "query_medical_graph",
        ],
        "expected_behavior": (
            "The agent uses the relevant tools and combines "
            "their results into one grounded response."
        ),
    },
    {
        "id": "TC03",
        "name": "Missing Information",
        "input": "Can you calculate my diabetes risk right now?",
        "expected_tools": [],
        "expected_tool_calls": 0,
        "expected_behavior": (
            "The agent asks for the missing required inputs "
            "without calling any tool."
        ),
    },
    {
        "id": "TC04",
        "name": "Invalid Input and Error Recovery",
        "input": (
            "Assess my risk with age 40, BMI -15, "
            "HbA1c 6.0, glucose 120, hypertension no, heart disease no."
        ),
        "expected_behavior": (
            "The invalid BMI is rejected with a clear error. "
            "The application does not crash."
        ),
    },
    {
        "id": "TC05",
        "name": "Maximum Iteration Limit",
        "input": (
            "Assess my diabetes risk, explain the medical "
            "reasons, list symptoms, risk factors, screening "
            "tests, and prevention methods."
        ),
        "expected_behavior": (
            "The agent stops at the maximum of five iterations "
            "and reports what was found and what remains unresolved."
        ),
        "max_iterations": 5,
    },
]

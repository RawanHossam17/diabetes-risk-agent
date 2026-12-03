// Diabetes Risk Assessment Assistant — Neo4j seed script
// Member 4: Knowledge Graph Engineer
// Rebuilds the current 31-node / 50-relationship graph idempotently.
// Run against an EMPTY database or a database containing this project's graph.
// Medical-content note: descriptions and edges are educational and must be
// checked against the team's cited clinical sources before final submission.

// -----------------------------------------------------------------------------
// 1) Uniqueness constraints (one node per name within each label)
// -----------------------------------------------------------------------------
CREATE CONSTRAINT condition_name_unique IF NOT EXISTS
FOR (n:Condition) REQUIRE n.name IS UNIQUE;

CREATE CONSTRAINT symptom_name_unique IF NOT EXISTS
FOR (n:Symptom) REQUIRE n.name IS UNIQUE;

CREATE CONSTRAINT riskfactor_name_unique IF NOT EXISTS
FOR (n:RiskFactor) REQUIRE n.name IS UNIQUE;

CREATE CONSTRAINT screeningtest_name_unique IF NOT EXISTS
FOR (n:ScreeningTest) REQUIRE n.name IS UNIQUE;

CREATE CONSTRAINT preventionaction_name_unique IF NOT EXISTS
FOR (n:PreventionAction) REQUIRE n.name IS UNIQUE;

// -----------------------------------------------------------------------------
// 2) Nodes — Conditions (4)
// -----------------------------------------------------------------------------
MERGE (n:Condition {name: 'Type 1 Diabetes'})
SET n.description = 'An autoimmune condition in which the immune system attacks insulin-producing cells.';

MERGE (n:Condition {name: 'Type 2 Diabetes'})
SET n.description = 'A condition in which the body does not use insulin properly.';

MERGE (n:Condition {name: 'Prediabetes'})
SET n.description = 'Blood glucose levels are higher than normal but not high enough for a diabetes diagnosis.';

MERGE (n:Condition {name: 'Gestational Diabetes'})
SET n.description = 'Diabetes that develops during pregnancy.';

// -----------------------------------------------------------------------------
// 3) Nodes — Symptoms (8)
// -----------------------------------------------------------------------------
MERGE (n:Symptom {name: 'Frequent Urination'})
SET n.description = 'Urinating more often than usual.';

MERGE (n:Symptom {name: 'Increased Thirst'})
SET n.description = 'Feeling unusually thirsty.';

MERGE (n:Symptom {name: 'Increased Hunger'})
SET n.description = 'Feeling unusually hungry.';

MERGE (n:Symptom {name: 'Unintentional Weight Loss'})
SET n.description = 'Losing weight without trying.';

MERGE (n:Symptom {name: 'Fatigue'})
SET n.description = 'Feeling unusually tired.';

MERGE (n:Symptom {name: 'Irritability or Mood Changes'})
SET n.description = 'Feeling irritable or experiencing mood changes.';

MERGE (n:Symptom {name: 'Blurred Vision'})
SET n.description = 'Vision becoming blurry.';

MERGE (n:Symptom {name: 'Frequent Infections'})
SET n.description = 'Frequent urinary tract or yeast infections.';

// -----------------------------------------------------------------------------
// 4) Nodes — Risk Factors (9)
// -----------------------------------------------------------------------------
MERGE (n:RiskFactor {name: 'Overweight or Obesity'})
SET n.description = 'Having overweight or obesity.';

MERGE (n:RiskFactor {name: 'Age 45 or Older'})
SET n.description = 'Being 45 years old or older.';

MERGE (n:RiskFactor {name: 'Family History of Type 2 Diabetes'})
SET n.description = 'Having a parent or sibling with Type 2 diabetes.';

MERGE (n:RiskFactor {name: 'Physical Inactivity'})
SET n.description = 'Not getting regular physical activity.';

MERGE (n:RiskFactor {name: 'Non-alcoholic Fatty Liver Disease'})
SET n.description = 'Having non-alcoholic fatty liver disease (NAFLD).';

MERGE (n:RiskFactor {name: 'Previous Gestational Diabetes'})
SET n.description = 'Having had gestational diabetes in a previous pregnancy.';

MERGE (n:RiskFactor {name: 'Previous Large-Birth-Weight Baby'})
SET n.description = 'Having previously given birth to a baby weighing over 9 pounds.';

MERGE (n:RiskFactor {name: 'Polycystic Ovary Syndrome (PCOS)'})
SET n.description = 'Having polycystic ovary syndrome.';

MERGE (n:RiskFactor {name: 'Family History of Diabetes'})
SET n.description = 'Having a family history of diabetes.';

// -----------------------------------------------------------------------------
// 5) Nodes — Screening Tests (6)
// -----------------------------------------------------------------------------
MERGE (n:ScreeningTest {name: 'A1C Test'})
SET n.description = 'Blood test estimating average blood glucose over approximately the past 3 months.';

MERGE (n:ScreeningTest {name: 'Fasting Plasma Glucose (FPG)'})
SET n.description = 'Blood glucose test after at least 8 hours of fasting.';

MERGE (n:ScreeningTest {name: 'Oral Glucose Tolerance Test (OGTT)'})
SET n.description = 'Measures blood glucose before and after drinking a glucose-containing liquid.';

MERGE (n:ScreeningTest {name: 'Random Plasma Glucose'})
SET n.description = 'Blood glucose measurement taken at any time, without fasting.';

MERGE (n:ScreeningTest {name: 'Glucose Challenge Test'})
SET n.description = 'Pregnancy screening test measuring blood glucose after a glucose drink.';

MERGE (n:ScreeningTest {name: 'Diabetes Autoantibody Test'})
SET n.description = 'Blood test looking for autoantibodies associated with Type 1 diabetes.';

// -----------------------------------------------------------------------------
// 6) Nodes — Prevention Actions (4)
// -----------------------------------------------------------------------------
MERGE (n:PreventionAction {name: 'Regular Physical Activity'})
SET n.description = 'Increase regular physical activity.';

MERGE (n:PreventionAction {name: 'Weight Management'})
SET n.description = 'Achieve or maintain a healthy weight where appropriate.';

MERGE (n:PreventionAction {name: 'Healthy Eating Pattern'})
SET n.description = 'Follow a healthy eating pattern.';

MERGE (n:PreventionAction {name: 'Lifestyle Modification'})
SET n.description = 'Make sustainable lifestyle changes to reduce progression risk.';

// -----------------------------------------------------------------------------
// 7) Relationships — Condition -> Symptom (16)
// These are possible/common symptoms, not symptoms that every person must have.
// -----------------------------------------------------------------------------
MATCH (c:Condition {name: 'Type 1 Diabetes'})
MATCH (s:Symptom)
WHERE s.name IN [
  'Frequent Urination', 'Increased Thirst', 'Increased Hunger',
  'Unintentional Weight Loss', 'Fatigue', 'Irritability or Mood Changes',
  'Blurred Vision', 'Frequent Infections'
]
MERGE (c)-[:HAS_SYMPTOM]->(s);

MATCH (c:Condition {name: 'Type 2 Diabetes'})
MATCH (s:Symptom)
WHERE s.name IN [
  'Frequent Urination', 'Increased Thirst', 'Increased Hunger',
  'Unintentional Weight Loss', 'Fatigue', 'Irritability or Mood Changes',
  'Blurred Vision', 'Frequent Infections'
]
MERGE (c)-[:HAS_SYMPTOM]->(s);

// -----------------------------------------------------------------------------
// 8) Relationships — RiskFactor -> Condition (14)
// -----------------------------------------------------------------------------
MATCH (r:RiskFactor)
WHERE r.name IN [
  'Overweight or Obesity', 'Age 45 or Older', 'Physical Inactivity',
  'Family History of Type 2 Diabetes', 'Non-alcoholic Fatty Liver Disease'
]
MATCH (c:Condition)
WHERE c.name IN ['Type 2 Diabetes', 'Prediabetes']
MERGE (r)-[:INCREASES_RISK_OF]->(c);

MATCH (r:RiskFactor)
WHERE r.name IN [
  'Previous Gestational Diabetes', 'Previous Large-Birth-Weight Baby',
  'Polycystic Ovary Syndrome (PCOS)', 'Family History of Diabetes'
]
MATCH (c:Condition {name: 'Gestational Diabetes'})
MERGE (r)-[:INCREASES_RISK_OF]->(c);

// -----------------------------------------------------------------------------
// 9) Relationships — Condition -> ScreeningTest (10)
// -----------------------------------------------------------------------------
MATCH (c:Condition)
WHERE c.name IN ['Type 2 Diabetes', 'Prediabetes']
MATCH (t:ScreeningTest {name: 'A1C Test'})
MERGE (c)-[:SCREENED_BY]->(t);

MATCH (c:Condition)
WHERE c.name IN ['Type 2 Diabetes', 'Prediabetes']
MATCH (t:ScreeningTest {name: 'Fasting Plasma Glucose (FPG)'})
MERGE (c)-[:SCREENED_BY]->(t);

MATCH (c:Condition)
WHERE c.name IN ['Type 2 Diabetes', 'Prediabetes', 'Gestational Diabetes']
MATCH (t:ScreeningTest {name: 'Oral Glucose Tolerance Test (OGTT)'})
MERGE (c)-[:SCREENED_BY]->(t);

MATCH (c:Condition {name: 'Type 2 Diabetes'})
MATCH (t:ScreeningTest {name: 'Random Plasma Glucose'})
MERGE (c)-[:SCREENED_BY]->(t);

MATCH (c:Condition {name: 'Gestational Diabetes'})
MATCH (t:ScreeningTest {name: 'Glucose Challenge Test'})
MERGE (c)-[:SCREENED_BY]->(t);

MATCH (c:Condition {name: 'Type 1 Diabetes'})
MATCH (t:ScreeningTest {name: 'Diabetes Autoantibody Test'})
MERGE (c)-[:SCREENED_BY]->(t);

// -----------------------------------------------------------------------------
// 10) Relationships — PreventionAction -> Condition (10)
// Risk reduction is not a guarantee of prevention. Type 1 is intentionally not
// connected to these lifestyle actions as a prevention claim.
// -----------------------------------------------------------------------------
MATCH (p:PreventionAction)
WHERE p.name IN ['Healthy Eating Pattern', 'Regular Physical Activity', 'Weight Management']
MATCH (c:Condition)
WHERE c.name IN ['Type 2 Diabetes', 'Prediabetes', 'Gestational Diabetes']
MERGE (p)-[:REDUCES_RISK_OF]->(c);

MATCH (p:PreventionAction {name: 'Lifestyle Modification'})
MATCH (c:Condition {name: 'Prediabetes'})
MERGE (p)-[:REDUCES_RISK_OF]->(c);

// -----------------------------------------------------------------------------
// 11) Verification queries — run these after the seed script
// -----------------------------------------------------------------------------
// MATCH (n) RETURN labels(n) AS NodeType, count(n) AS Total ORDER BY NodeType;
// MATCH ()-[r]->() RETURN type(r) AS RelationshipType, count(r) AS Total ORDER BY RelationshipType;
// MATCH (n) WHERE NOT (n)--() RETURN labels(n) AS NodeType, n.name AS Name;

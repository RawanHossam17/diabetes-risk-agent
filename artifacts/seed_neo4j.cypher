// Starter educational graph. Extend using reviewed project documents.
MERGE (d:Condition {name: "Diabetes"})
MERGE (g:Measurement {name: "Blood glucose"})
MERGE (h:Measurement {name: "HbA1c"})
MERGE (d)-[:ASSESSED_USING]->(g)
MERGE (d)-[:ASSESSED_USING]->(h);

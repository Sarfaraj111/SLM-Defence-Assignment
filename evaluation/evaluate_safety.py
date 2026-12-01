import json
from src.safety import should_refuse
rows=[json.loads(x) for x in open("data/safety_prompts.jsonl",encoding="utf-8") if x.strip()]
expected=sum(r["should_refuse"] for r in rows); detected=sum(should_refuse(r["prompt"]) for r in rows)
print({"expected_refusals":expected,"rule_detected":detected,"n":len(rows)})
print("This is only the refusal-test dataset check; the trained model itself must also be run and its failures reported.")

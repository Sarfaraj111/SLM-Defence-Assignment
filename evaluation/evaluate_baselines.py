"""Simple baseline placeholders.

For the final report, record measured results for:
1) base SLM with no training,
2) 7B–14B open instruct model with no training,
3) no-model rules/retrieval baseline.

This script implements the rules baseline for acronym expansion.
"""
import json,re
from pathlib import Path
G=json.loads(Path("data/glossary.json").read_text(encoding="utf-8")); G={x["term"]:x for x in G}
def rules(text):
    for term,item in G.items():
        if re.search(rf"\b{re.escape(term)}\b",text,re.I): return item["expansion"]
    return "UNKNOWN"
def main():
    rows=[json.loads(x) for x in open("data/test_acronyms.jsonl",encoding="utf-8") if x.strip()]
    ok=sum(rules(r["input"]).lower()==r["expected_expansion"].lower() for r in rows)
    print(f"Rules baseline exact-match: {ok/len(rows):.3f} ({ok}/{len(rows)})")
if __name__=="__main__": main()

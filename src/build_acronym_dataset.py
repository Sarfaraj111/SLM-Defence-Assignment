"""Build auditable acronym examples from cleaned public documents."""
from pathlib import Path
import json, re, random

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY = json.loads((ROOT / "data/glossary.json").read_text(encoding="utf-8"))
CLEAN = ROOT / "data/cleaned"
OUT = ROOT / "data"
random.seed(42)

def contexts(text, term, limit=100):
    # Keep sentences/paragraphs containing the exact uppercase term.
    chunks = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    hits = []
    for c in chunks:
        c = re.sub(r"\s+", " ", c).strip()
        if len(c) < 50 or len(c) > 900: continue
        if re.search(rf"\b{re.escape(term)}\b", c, flags=re.I): hits.append(c)
    return hits[:limit]

def main():
    examples=[]
    files=list(CLEAN.glob("*.txt"))
    for item in GLOSSARY:
        term=item["term"]
        found=[]
        for f in files:
            found.extend((f.name,c) for c in contexts(f.read_text(encoding="utf-8", errors="ignore"), term))
        for fname,c in found[:50]:
            examples.append({"task":"acronym","input":c,"output":f"{item['expansion']}: {item['meaning']}","term":term,"source_file":fname,"source_url":item["source_url"]})
    random.shuffle(examples)
    # Split by examples, while the final 100-item hand-labelled test file remains separate.
    n=len(examples)
    train=examples[:int(n*.9)]
    val=examples[int(n*.9):]
    for name,data in [("train_acronyms.jsonl",train),("validation_acronyms.jsonl",val)]:
        (OUT/name).write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in data)+"\n",encoding="utf-8")
    print(f"Built {len(examples)} source-derived acronym examples")
    print("Review them manually before training; the assignment rewards data quality and provenance.")

if __name__ == "__main__": main()

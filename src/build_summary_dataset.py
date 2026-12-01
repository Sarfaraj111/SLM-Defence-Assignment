"""Prepare summary candidates.

This intentionally does not invent reference summaries. It creates 500-1500-word
candidate passages. Human-written reference summaries should be added for the
held-out evaluation set. A local open-weight teacher can optionally be used to
create draft summaries, but those drafts must be reviewed before submission.
"""
from pathlib import Path
import json, re, random
ROOT=Path(__file__).resolve().parents[1]
CLEAN=ROOT/"data/cleaned"
OUT=ROOT/"data"

def chunks(text, min_words=500, max_words=1500):
    words=text.split()
    out=[]
    for i in range(0,len(words),max_words):
        c=words[i:i+max_words]
        if len(c)>=min_words: out.append(" ".join(c))
    return out

def main():
    rows=[]
    for f in CLEAN.glob("*.txt"):
        for i,c in enumerate(chunks(f.read_text(encoding="utf-8",errors="ignore"))):
            rows.append({"id":f"{f.stem}_{i:04d}","source_file":f.name,"passage":c,"reference_summary":""})
    random.Random(42).shuffle(rows)
    split=int(len(rows)*.9)
    (OUT/"summary_candidates.jsonl").write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in rows)+"\n",encoding="utf-8")
    (OUT/"summary_train.jsonl").write_text("\n".join(json.dumps(x) for x in rows[:split])+"\n",encoding="utf-8")
    (OUT/"summary_test.jsonl").write_text("\n".join(json.dumps(x) for x in rows[split:])+"\n",encoding="utf-8")
    print(f"Created {len(rows)} candidate passages. Add reviewed reference_summary fields before training/evaluation.")
if __name__=="__main__": main()

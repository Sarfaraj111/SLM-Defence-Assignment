"""Merge reviewed acronym and summary examples for multitask SFT."""
from pathlib import Path
import json, random
ROOT=Path(__file__).resolve().parents[1]

def read(path):
    p=ROOT/path
    if not p.exists(): return []
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]

def main():
    train=read('data/train_acronyms.jsonl')
    val=read('data/validation_acronyms.jsonl')
    summaries=[x for x in read('data/summary_train.jsonl') if x.get('reference_summary')]
    summary_val=[x for x in read('data/summary_test.jsonl') if x.get('reference_summary')]
    train += [{"task":"summary",**x} for x in summaries]
    val += [{"task":"summary",**x} for x in summary_val]
    random.Random(42).shuffle(train); random.Random(43).shuffle(val)
    for name,data in [('train.jsonl',train),('validation.jsonl',val)]:
        (ROOT/'data'/name).write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in data)+'\n',encoding='utf-8')
    print('train',len(train),'validation',len(val))
    print('summary examples included',len(summaries),len(summary_val))
if __name__=='__main__': main()

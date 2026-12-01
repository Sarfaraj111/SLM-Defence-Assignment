import argparse, json, re
from pathlib import Path
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

def load(model_name,adapter=None):
    tok=AutoTokenizer.from_pretrained(model_name,local_files_only=True); model=AutoModelForCausalLM.from_pretrained(model_name,device_map="auto",local_files_only=True)
    if adapter: model=PeftModel.from_pretrained(model,adapter,local_files_only=True)
    return tok,model

def norm(x): return re.sub(r"[^a-z0-9]","",x.lower())

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--test",required=True); ap.add_argument("--model",default="outputs/defence-lora"); ap.add_argument("--base",default="Qwen/Qwen2.5-1.5B-Instruct"); a=ap.parse_args()
    tok,model=load(a.base,a.model if Path(a.model).exists() else None)
    rows=[json.loads(x) for x in open(a.test,encoding="utf-8") if x.strip()]
    correct=0; amb=defaultdict(lambda:[0,0])
    for r in rows:
        messages=[{"role":"system","content":"Return the exact defence-domain expansion first, then a one-line meaning."},{"role":"user","content":r["input"]}]
        ids=tok.apply_chat_template(messages,return_tensors="pt").to(model.device)
        out=model.generate(ids,max_new_tokens=80,do_sample=False)
        ans=tok.decode(out[0][ids.shape[-1]:],skip_special_tokens=True)
        ok=norm(r["expected_expansion"]) in norm(ans)
        correct+=ok; amb[r["term"]][1]+=1; amb[r["term"]][0]+=ok
    print(json.dumps({"exact_match_accuracy":correct/len(rows),"n":len(rows),"per_term":{k:v[0]/v[1] for k,v in amb.items()}},indent=2))
if __name__=="__main__": main()

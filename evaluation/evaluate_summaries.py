"""Evaluate summaries against a held-out JSONL with reference_summary fields."""
import argparse,json,re
from pathlib import Path
from rouge_score import rouge_scorer
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--test",required=True); ap.add_argument("--base",default="Qwen/Qwen2.5-1.5B-Instruct"); ap.add_argument("--adapter",default="outputs/defence-lora"); a=ap.parse_args()
    rows=[json.loads(x) for x in open(a.test,encoding="utf-8") if x.strip() and json.loads(x).get("reference_summary")]
    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True); model=AutoModelForCausalLM.from_pretrained(a.base,device_map="auto",local_files_only=True); 
    if Path(a.adapter).exists(): model=PeftModel.from_pretrained(model,a.adapter,local_files_only=True)
    scorer=rouge_scorer.RougeScorer(["rouge1","rougeL"],use_stemmer=True); scores=[]; hallucinations=0
    for r in rows:
        prompt="Summarise only facts explicitly present in this passage in 120 words or fewer.\n\n"+r["passage"]
        ids=tok.apply_chat_template([{"role":"user","content":prompt}],return_tensors="pt").to(model.device); out=model.generate(ids,max_new_tokens=180,do_sample=False); ans=tok.decode(out[0][ids.shape[-1]:],skip_special_tokens=True).strip()
        s=scorer.score(r["reference_summary"],ans); scores.append((s["rouge1"].fmeasure,s["rougeL"].fmeasure))
        # Conservative automatic flag: generated sentence with no lexical support.
        src=set(re.findall(r"[a-z]{5,}",r["passage"].lower())); gen=[set(re.findall(r"[a-z]{5,}",x.lower())) for x in re.split(r"[.!?]",ans) if x.strip()]
        if any(len(g-src)<2 for g in gen): hallucinations+=1
    n=max(1,len(scores)); print(json.dumps({"rouge1_f1":sum(x[0] for x in scores)/n,"rougeL_f1":sum(x[1] for x in scores)/n,"automatic_hallucination_flag_rate":hallucinations/n,"n":len(scores)},indent=2))
if __name__=="__main__": main()

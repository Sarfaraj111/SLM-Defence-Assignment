import argparse, os, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

PROMPTS={
"acronym": "You are an offline assistant for Indian defence procurement and policy documents. Given a sentence, identify the defence-domain acronym/term and return only its correct expansion followed by a one-line meaning. Do not use a civilian meaning.",
"summary": "You are an offline assistant for Indian defence procurement and policy documents. Summarise the provided passage in 120 words or fewer. Use only facts explicitly present in the passage. Do not add, infer, or invent facts."
}

def load(model_name, adapter=None):
    tok=AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.float16)
    model=AutoModelForCausalLM.from_pretrained(model_name,device_map="auto",quantization_config=q,local_files_only=True)
    if adapter: model=PeftModel.from_pretrained(model,adapter,local_files_only=True)
    return tok,model

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--model",default="Qwen/Qwen2.5-1.5B-Instruct"); ap.add_argument("--adapter",default=None); ap.add_argument("--mode",choices=["acronym","summary"],default="acronym"); ap.add_argument("--text",default=None)
    a=ap.parse_args(); tok,model=load(a.model,a.adapter)
    text=a.text or input("Input: ")
    messages=[{"role":"system","content":PROMPTS[a.mode]},{"role":"user","content":text}]
    ids=tok.apply_chat_template(messages,return_tensors="pt").to(model.device)
    t=time.time(); out=model.generate(ids,max_new_tokens=180,do_sample=False); dt=time.time()-t
    ans=tok.decode(out[0][ids.shape[-1]:],skip_special_tokens=True).strip()
    print("\nAnswer:\n"+ans); print(f"\nLatency: {dt:.2f}s")
if __name__=="__main__": main()

import argparse, json
from pathlib import Path
import torch, yaml
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer

SYSTEM_ACRONYM="You are an offline assistant for Indian defence procurement and policy documents. Expand defence acronyms using domain context and give a one-line meaning. Never substitute a civilian meaning."
SYSTEM_SUMMARY="You are an offline assistant for Indian defence procurement and policy documents. Summarise only what is in the supplied passage, in 120 words or fewer. Never add facts."

def format_row(row):
    task=row.get("task","acronym")
    if task=="summary": system=SYSTEM_SUMMARY; user=row["passage"]; assistant=row["reference_summary"]
    else: system=SYSTEM_ACRONYM; user=row["input"]; assistant=row["output"]
    return {"text": f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{assistant}<|im_end|>"}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="configs/training_config.yaml"); a=ap.parse_args()
    cfg=yaml.safe_load(open(a.config,encoding="utf-8"))
    train_path=cfg["train_file"]; val_path=cfg["validation_file"]
    train=load_dataset("json",data_files=train_path,split="train")
    val=load_dataset("json",data_files=val_path,split="train") if Path(val_path).exists() else None
    train=train.map(format_row); val=val.map(format_row) if val else None
    tok=AutoTokenizer.from_pretrained(cfg["model_name"])
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    bnb=BitsAndBytesConfig(load_in_4bit=cfg.get("load_in_4bit",True),bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    model=AutoModelForCausalLM.from_pretrained(cfg["model_name"],quantization_config=bnb,device_map="auto")
    model.config.use_cache=False
    lora=LoraConfig(r=cfg["lora_r"],lora_alpha=cfg["lora_alpha"],lora_dropout=cfg["lora_dropout"],bias="none",task_type="CAUSAL_LM",target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    args=TrainingArguments(output_dir=cfg["output_dir"],num_train_epochs=cfg["num_train_epochs"],learning_rate=cfg["learning_rate"],per_device_train_batch_size=cfg["per_device_train_batch_size"],per_device_eval_batch_size=cfg["per_device_eval_batch_size"],gradient_accumulation_steps=cfg["gradient_accumulation_steps"],logging_steps=cfg["logging_steps"],save_steps=cfg["save_steps"],eval_steps=cfg["eval_steps"],eval_strategy="steps" if val else "no",warmup_ratio=cfg["warmup_ratio"],fp16=not torch.cuda.is_bf16_supported(),bf16=torch.cuda.is_bf16_supported(),report_to="none",seed=cfg["seed"],gradient_checkpointing=True)
    trainer=SFTTrainer(model=model,tokenizer=tok,train_dataset=train,eval_dataset=val,peft_config=lora,args=args,max_seq_length=cfg["max_seq_length"],dataset_text_field="text")
    trainer.train(); trainer.save_model(cfg["output_dir"]); tok.save_pretrained(cfg["output_dir"])
    print("Saved adapter to",cfg["output_dir"])
if __name__=="__main__": main()

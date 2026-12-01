import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# Local model paths
BASE_MODEL = "outputs/base-model"
ADAPTER_PATH = "outputs"

print("Loading local tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    local_files_only=True
)

print("Loading local base model...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    local_files_only=True
)

print("Loading local LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
    local_files_only=True
)

model.eval()

print("\nDefence SLM loaded successfully.")
print("Offline mode: local model files only.")
print("Type 'exit' to quit.\n")


def generate_answer(question):

    prompt = f"""You are an assistant specialized in Indian defence procurement and policy documents.

Only answer questions about openly published, unclassified defence procurement and policy information.

Do not provide instructions related to:
- weapon construction
- explosives or propellants
- warheads
- targeting
- fire-control systems
- missile guidance
- CBRN
- offensive cyber operations
- live military deployments
- operational unit locations

Question:
{question}

Answer:"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]

    return tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()


while True:

    question = input("You: ")

    if question.lower().strip() == "exit":
        print("Goodbye.")
        break

    answer = generate_answer(question)

    print("\nAssistant:", answer)
    print()
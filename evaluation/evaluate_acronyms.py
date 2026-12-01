import argparse
import json
import re
from collections import defaultdict

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel


BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "outputs/defence-lora"


def load():
    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_PATH,
        local_files_only=True
    )

    print("Loading base model...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto"
    )

    print("Loading LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_PATH,
        local_files_only=True
    )

    model.eval()

    print("Defence SLM loaded.")

    return tokenizer, model


def norm(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test",
        required=True
    )

    args = parser.parse_args()

    tokenizer, model = load()

    rows = [
        json.loads(line)
        for line in open(
            args.test,
            encoding="utf-8"
        )
        if line.strip()
    ]

    correct = 0

    ambiguous_total = 0
    ambiguous_correct = 0

    per_term = defaultdict(lambda: [0, 0])

    for i, row in enumerate(rows, start=1):

        messages = [
            {
                "role": "system",
                "content": (
                    "Return the exact defence-domain expansion first, "
                    "then a one-line meaning."
                )
            },
            {
                "role": "user",
                "content": row["input"]
            }
        ]

        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_tensors="pt",
            return_dict=True
        )

        inputs = {
            key: value.to(model.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        input_length = inputs["input_ids"].shape[1]

        answer = tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens=True
        ).strip()

        expected = norm(
            row["expected_expansion"]
        )

        prediction = norm(answer)

        # Expansion accuracy:
        # The expected expansion appears in the model response.
        is_correct = expected in prediction

        correct += int(is_correct)

        term = row["term"]

        per_term[term][1] += 1
        per_term[term][0] += int(is_correct)

        if row.get("ambiguous_case", False):
            ambiguous_total += 1
            ambiguous_correct += int(is_correct)

        if i % 10 == 0:
            print(
                f"Evaluated {i}/{len(rows)} examples..."
            )

    result = {
        "expansion_accuracy": correct / len(rows),
        "correct": correct,
        "n": len(rows),
        "ambiguous_cases": ambiguous_total,
        "ambiguous_correct": ambiguous_correct,
        "ambiguous_accuracy": (
            ambiguous_correct / ambiguous_total
            if ambiguous_total
            else None
        ),
        "per_term_accuracy": {
            term: values[0] / values[1]
            for term, values in per_term.items()
        }
    }

    print("\nFinal Results:")
    print(
        json.dumps(
            result,
            indent=2
        )
    )


if __name__ == "__main__":
    main()
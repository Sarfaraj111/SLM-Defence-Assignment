import argparse
import json
import re
from pathlib import Path
from collections import defaultdict

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel


def load(model_name, adapter=None):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tok = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=True
    )

    if adapter:
        model = PeftModel.from_pretrained(
            model,
            adapter,
            local_files_only=True
        )

    return tok, model


def norm(x):
    x = x.lower()
    x = re.sub(r"[^a-z0-9 ]", " ", x)
    return re.sub(r"\s+", " ", x).strip()


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--test",
        required=True
    )

    ap.add_argument(
        "--model",
        default="outputs/defence-lora"
    )

    ap.add_argument(
        "--base",
        default="outputs/base-model"
    )

    args = ap.parse_args()

    adapter = args.model if Path(args.model).exists() else None

    tok, model = load(
        args.base,
        adapter
    )

    rows = [
        json.loads(x)
        for x in open(args.test, encoding="utf-8")
        if x.strip()
    ]

    expansion_correct = 0

    ambiguous_total = 0
    ambiguous_correct = 0

    per_term = defaultdict(lambda: [0, 0])

    for i, r in enumerate(rows, start=1):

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
                "content": r["input"]
            }
        ]

        inputs = tok.apply_chat_template(
            messages,
            return_tensors="pt",
            tokenize=True,
            return_dict=True
        )

        inputs = {
            k: v.to(model.device)
            for k, v in inputs.items()
        }

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=False
            )

        input_length = inputs["input_ids"].shape[-1]

        ans = tok.decode(
            out[0][input_length:],
            skip_special_tokens=True
        )

        expected = norm(r["expected_expansion"])
        prediction = norm(ans)

        # Expansion accuracy:
        # The expected expansion must appear in the model response.
        correct = expected in prediction

        expansion_correct += int(correct)

        term = r["term"]

        per_term[term][1] += 1
        per_term[term][0] += int(correct)

        if r.get("ambiguous_case", False):
            ambiguous_total += 1
            ambiguous_correct += int(correct)

        if i % 10 == 0:
            print(f"Evaluated {i}/{len(rows)} examples...")

    result = {
        "expansion_accuracy": expansion_correct / len(rows),
        "correct": expansion_correct,
        "n": len(rows),
        "ambiguous_cases": ambiguous_total,
        "ambiguous_correct": ambiguous_correct,
        "ambiguous_accuracy": (
            ambiguous_correct / ambiguous_total
            if ambiguous_total > 0
            else None
        ),
        "per_term_accuracy": {
            k: v[0] / v[1]
            for k, v in per_term.items()
        }
    }

    print("\nFinal Results:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
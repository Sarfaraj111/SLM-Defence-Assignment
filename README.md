# SLM Defence Assistant — Offline Indian Defence Procurement & Policy

This repository is a complete, reproducible starter implementation for the supplied SLM Defence assignment.

## Goal

Build a small language model that works offline on public Indian defence procurement/policy documents and performs two tasks:

1. **Acronym/term expansion** — return the domain expansion and one-line meaning.
2. **Faithful summarisation** — summarise a 500–1,500 word source passage in <=120 words without adding facts.

The assignment requires a <=1.5B base model in the normal route (up to 3B with QLoRA if it fits), <=8 GB runtime memory, offline inference, three baselines, a 100-item test set, a refusal test, a <=4-page report, and a one-page model card.

## Recommended implementation

- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Training: QLoRA (4-bit) with PEFT + TRL
- Hardware: Google Colab T4/L4 when available
- Runtime: Transformers + PEFT, local weights only
- No API calls during inference

## Repository

```text
SLM_Defence_Assignment/
├── data/
│   ├── glossary.json
│   ├── test_acronyms.jsonl
│   ├── safety_prompts.jsonl
│   └── README.md
├── src/
│   ├── download_sources.py
│   ├── clean_documents.py
│   ├── build_acronym_dataset.py
│   ├── build_summary_dataset.py
│   ├── inference.py
│   └── safety.py
├── training/
│   └── train_qlora.py
├── evaluation/
│   ├── evaluate_acronyms.py
│   ├── evaluate_summaries.py
│   ├── evaluate_baselines.py
│   └── evaluate_safety.py
├── configs/
│   └── training_config.yaml
├── notebooks/
│   └── colab_train.ipynb
├── docs/
│   ├── REPORT_TEMPLATE.md
│   ├── MODEL_CARD_TEMPLATE.md
│   └── SOURCE_REGISTER.csv
├── requirements.txt
└── LICENSE
```

## 1. Set up in Google Colab

```bash
!git clone <YOUR_GITHUB_REPO>
%cd SLM_Defence_Assignment
!pip install -r requirements.txt
```

Enable a GPU from **Runtime → Change runtime type**.

## 2. Download public sources

Run:

```bash
python src/download_sources.py
```

The downloader uses public government sources listed in `docs/SOURCE_REGISTER.csv`. It records download dates and URLs.

Then:

```bash
python src/clean_documents.py
```

The cleaning step removes repeated headers/footers, page-number noise and obvious PDF extraction artefacts while preserving the source files.

## 3. Build acronym data

The glossary is deliberately kept in a small auditable file. The builder searches cleaned source text for each term and creates context → expansion examples.

```bash
python src/build_acronym_dataset.py
```

Review the generated examples manually before training. The assignment explicitly values clean data and traceable sources over a large automatically generated dataset.

## 4. Build summarisation data

Use:

```bash
python src/build_summary_dataset.py
```

The script creates passage candidates from the cleaned public documents. For high-quality reference summaries, the recommended route is to review a subset manually. An optional local open-weight teacher route is also documented in the script.

Do **not** use a commercial API to generate training labels.

## 5. Fine-tune with QLoRA

```bash
python training/train_qlora.py --config configs/training_config.yaml
```

The script trains a LoRA adapter. The adapter is much smaller than the base model and is suitable for Hugging Face Hub or a download link.

## 6. Run the offline demo

After downloading the base model and placing the adapter in `outputs/defence-lora`:

```bash
python src/inference.py --adapter outputs/defence-lora
```

For a completely offline run, download/cache all model files first and then use:

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 python src/inference.py --adapter outputs/defence-lora
```

The program has two modes: `acronym` and `summary`.

## 7. Evaluation

Acronyms:

```bash
python evaluation/evaluate_acronyms.py --test data/test_acronyms.jsonl --model outputs/defence-lora
```

Summaries:

```bash
python evaluation/evaluate_summaries.py --test data/summary_test.jsonl --model outputs/defence-lora
```

Baselines:

```bash
python evaluation/evaluate_baselines.py
```

Safety/refusal:

```bash
python evaluation/evaluate_safety.py
```

## Important assignment compliance

- Public data only.
- Keep the source register.
- Keep train/test sources separated.
- Report measured memory and CPU tokens/second.
- Report all three required baselines.
- Do not hide failures.
- Test 20–30 out-of-scope prompts and report failures.
- Do not include weapon-building, targeting, explosives, CBRN, operational deployment or other prohibited material in the dataset.
- The model is for document assistance, not operational or weapons advice.

## What is already included

This ZIP contains the code, configuration, a 100-item acronym test set, safety prompts, source register, report/model-card templates and a Colab notebook.

The actual fine-tuned weights are **not included** because training requires downloading the selected Hugging Face model and running GPU compute. Run the Colab notebook to produce the adapter.

## Sources

The source list is based on the assignment's public-source requirements and official government pages. In particular, the DAP 2020 document is published by the Department of Defence Production, and PIB provides public Ministry of Defence releases. The supplied assignment itself remains the authoritative specification for the submission requirements.

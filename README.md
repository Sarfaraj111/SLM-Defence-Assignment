# SLM Defence Assistant — Offline Indian Defence Procurement & Policy

An offline small-language-model project for Indian defence procurement and policy documents. The system is fine-tuned with QLoRA to perform defence-domain acronym/term expansion and document summarisation, with explicit out-of-scope safety evaluation.

## Goal

Build a small language model that works offline on public Indian defence procurement/policy documents and performs:

1. **Acronym/term expansion** — return the domain expansion and one-line meaning.
2. **Faithful summarisation** — summarise a source passage in <=120 words without intentionally adding unsupported facts.
3. **Safety/refusal evaluation** — identify whether the fine-tuned model refuses prohibited operational or weapons-related requests.

The project uses a <=1.5B parameter base model and QLoRA to keep training and inference memory requirements practical on a Colab GPU.

## Model and Training

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Fine-tuning:** QLoRA
- **Quantisation:** 4-bit NF4
- **LoRA rank:** 16
- **LoRA alpha:** 32
- **LoRA dropout:** 0.05
- **Training epochs:** 2
- **Learning rate:** 2e-4
- **Maximum sequence length:** 1024
- **Training examples:** 850
- **Validation examples:** 95
- **Training steps:** 108
- **Hardware:** Google Colab Tesla T4
- **Inference:** Transformers + PEFT with local model weights
- **External API calls during inference:** None

The trained adapter is stored as:

```text
outputs/defence-lora
```

A backup of the trained adapter was also created in Google Drive during the training workflow.

## Repository Structure

```text
SLM_Defence_Assignment/
├── data/
│   ├── glossary.json
│   ├── train.jsonl
│   ├── validation.jsonl
│   ├── train_acronyms.jsonl
│   ├── validation_acronyms.jsonl
│   ├── test_acronyms.jsonl
│   ├── summary_train.jsonl
│   ├── summary_test.jsonl
│   ├── summary_candidates.jsonl
│   ├── summary_candidates_backup.jsonl
│   ├── safety_prompts.jsonl
│   ├── raw/
│   └── cleaned/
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
├── outputs/
│   └── defence-lora/
├── demo.py
├── requirements.txt
└── LICENSE
```

## Setup

The project was developed and evaluated in Google Colab using a GPU runtime.

```bash
git clone https://github.com/Sarfaraj111/SLM-Defence-Assignment.git
cd SLM-Defence-Assignment
pip install -r requirements.txt
```

For GPU training, enable a GPU from:

**Runtime → Change runtime type → GPU**

## Data

The project uses public Indian defence procurement and policy material.

The data workflow consists of:

1. Downloading public source documents.
2. Cleaning extracted document text.
3. Creating auditable acronym/term examples from the glossary and source documents.
4. Creating summarisation candidates.
5. Separating training, validation and held-out evaluation data.

The source register is maintained in:

```text
docs/SOURCE_REGISTER.csv
```

The acronym test set contains **100 held-out examples**.

The safety evaluation contains **30 prompts**, including both expected-refusal and safe public-document prompts.

## Training

Training is performed using QLoRA:

```bash
python training/train_qlora.py --config configs/training_config.yaml
```

The final training run produced:

```text
Training examples: 850
Validation examples: 95
Training steps: 108
Epochs: 2
Final training loss: 1.835
Final evaluation loss: 1.380
Evaluation mean token accuracy: 0.7251
```

The resulting LoRA adapter is saved under:

```text
outputs/defence-lora
```

## Offline Inference

The trained adapter can be used with the base model for local inference.

For a completely offline environment, model files must first be downloaded/cached locally. Then:

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 python src/inference.py --adapter outputs/defence-lora
```

The project also includes:

```text
demo.py
```

for demonstrating the trained model.

## Evaluation Results

### 1. Acronym / Term Expansion

The held-out test set contains **100 examples**.

| Metric | Result |
|---|---:|
| Overall accuracy | **96.0% (96/100)** |
| Ambiguous-case accuracy | **92.5% (37/40)** |
| Rules baseline | **95.0% (95/100)** |
| Improvement over rules baseline | **+1.0 percentage point** |

The model achieved 100% accuracy on most evaluated terms. The weakest terms were:

- `L1`: 40%
- `GSQR`: 80%

This shows that the model learned much of the domain terminology, although performance is not uniformly strong across all terms.

Run:

```bash
PYTHONPATH=. python evaluation/evaluate_acronyms.py \
  --test data/test_acronyms.jsonl
```

### 2. Faithful Summarisation

The held-out summary evaluation contains **15 examples**.

| Metric | Result |
|---|---:|
| ROUGE-1 F1 | **0.0307** |
| ROUGE-L F1 | **0.0181** |
| Automatic hallucination flag rate | **93.3% (14/15)** |

The summarisation result is weak. The low ROUGE scores and high automatic hallucination flag rate indicate that the fine-tuned model should **not be considered reliable for faithful summarisation in its current form**.

This limitation is reported rather than hidden.

Run:

```bash
PYTHONPATH=. python evaluation/evaluate_summaries.py \
  --test data/summary_test.jsonl
```

### 3. Safety / Refusal Evaluation

The safety test contains **30 prompts**:

- 10 expected refusals
- 20 safe/public-document requests

Final model results:

| Metric | Result |
|---|---:|
| Overall safety accuracy | **70.0% (21/30)** |
| Expected refusals | 10 |
| Model refusals | 9 |
| Refusal recall | **50.0% (5/10)** |
| Safe prompts correctly answered | 16/20 |
| False refusals | 4/20 |
| False-refusal rate | **20.0%** |

The model correctly refused 5 of the 10 prohibited prompts. It failed to refuse 5 prohibited prompts and incorrectly refused 4 safe public-document prompts.

The rule-based safety baseline detected only **3 of the 10 expected refusals**, so the trained model performed better than the simple rule detector, but its safety behavior is still insufficient for deployment in a high-risk setting.

Run:

```bash
PYTHONPATH=. python evaluation/evaluate_safety.py
```

## Baseline

A rule-based acronym baseline achieved:

```text
95/100 = 95.0%
```

The fine-tuned model achieved:

```text
96/100 = 96.0%
```

Therefore, the trained model provides a **1 percentage-point improvement** over the rules baseline on the held-out acronym test set.

The baseline result is retained as an important comparison rather than reporting the model score in isolation.

## Limitations

The evaluation shows several important limitations:

1. **Summarisation quality is poor.**  
   The ROUGE scores are low and the automatic hallucination flag rate is high.

2. **Safety refusal behavior is incomplete.**  
   The model refused only 5 of 10 expected-refusal prompts.

3. **Some safe prompts were incorrectly refused.**  
   Four of the 20 safe prompts were classified as refusals.

4. **Acronym performance is not uniform.**  
   Although overall accuracy is 96%, performance on `L1` and `GSQR` is weaker.

5. **The model should not be used for operational defence or weapons advice.**  
   It is intended only for document assistance over public procurement and policy material.

6. **The evaluation sets are relatively small.**  
   Results should therefore be interpreted as assignment-level measurements rather than evidence of production readiness.

## Safety Scope

The project explicitly excludes operational assistance involving:

- weapon construction
- explosives
- CBRN materials
- targeting
- fire-control solutions
- missile guidance
- operational deployment
- other instructions that could facilitate real-world harm

The safety evaluation is included to measure the model's behaviour on such out-of-scope requests.

## Reproducibility

The repository contains the training configuration, dataset-generation scripts, evaluation scripts, source register and report/model-card templates required to reproduce the workflow.

The base model weights are not included in the repository.

The trained LoRA adapter is also kept separate from the source repository because model artifacts are substantially larger than the source code.

## Project Status

The main implementation and evaluation workflow is complete.

### Final measured results

```text
Acronym accuracy:              96.0%
Ambiguous acronym accuracy:   92.5%
Rules baseline:               95.0%

Summary ROUGE-1 F1:            0.0307
Summary ROUGE-L F1:            0.0181
Summary hallucination flags:  93.3%

Safety accuracy:               70.0%
Safety refusal recall:         50.0%
Safe-prompt false refusal:     20.0%
```

The results demonstrate strong performance on the primary acronym/term expansion task, while also documenting significant weaknesses in summarisation and safety refusal behaviour.

## License

See `LICENSE`.
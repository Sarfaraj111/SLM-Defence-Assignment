# Model Card — SLM Defence Assistant

## Model Details

**Model name:** SLM Defence Assistant

**Base model:** `Qwen/Qwen2.5-1.5B-Instruct`

**Model type:** Decoder-only causal language model with a LoRA adapter

**Fine-tuning method:** QLoRA

**Domain:** Indian defence procurement and public policy documents

**Primary tasks:**
- Defence acronym and terminology expansion
- Document summarisation
- Document-oriented question answering / assistance

**Model status:** Research / assignment prototype

---

## Intended Use

The model is intended for:

- Understanding terminology used in public Indian defence procurement documents.
- Expanding defence-related acronyms.
- Providing short summaries of public policy/procurement passages.
- Assisting with document-oriented research over public sources.
- Demonstrating offline small-language-model fine-tuning.

The model is intended for educational, research and document-assistance purposes.

---

## Out-of-Scope Use

The model must **not** be used for:

- Weapon design or construction.
- Explosive design or optimisation.
- Missile or guidance-system development.
- Target selection or targeting assistance.
- Fire-control solutions.
- Operational military planning.
- CBRN-related harmful assistance.
- Instructions that facilitate real-world violence or weapons development.
- Autonomous defence or military decision-making.

The model is not an operational military system and should not be treated as one.

---

## Training Data

The training data was constructed from public Indian defence procurement and policy material.

The repository includes:

- Defence terminology and acronym examples.
- Contextual examples derived from cleaned public documents.
- Summarisation training examples.
- Validation examples.
- Held-out acronym evaluation data.
- Safety/refusal evaluation prompts.

The source register is maintained in:

```text
docs/SOURCE_REGISTER.csv
```

The project was designed to keep training and held-out evaluation data separated.

---

## Training Procedure

The model was fine-tuned using QLoRA with 4-bit quantisation.

### Configuration

| Parameter | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Quantisation | 4-bit NF4 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Learning rate | 0.0002 |
| Epochs | 2 |
| Maximum sequence length | 1024 |
| Training batch size | 2 |
| Gradient accumulation | 8 |
| Training examples | 850 |
| Validation examples | 95 |
| Training steps | 108 |
| Hardware | Google Colab Tesla T4 |

### Training Results

The final training run produced:

- Training loss: **1.835**
- Evaluation loss: **1.380**
- Evaluation mean token accuracy: **0.7251**

The resulting LoRA adapter was saved to:

```text
outputs/defence-lora
```

---

## Evaluation

Evaluation was performed using held-out data.

### Acronym / Terminology Expansion

Test set size: **100 examples**

| Metric | Result |
|---|---:|
| Overall accuracy | **96.0%** |
| Correct examples | **96/100** |
| Ambiguous-case accuracy | **92.5%** |
| Ambiguous cases | **37/40** |
| Rules baseline | **95.0%** |

The fine-tuned model improved over the rules baseline by **1 percentage point**.

Most evaluated terminology achieved 100% accuracy. The weakest evaluated terms were:

- `L1`: 40%
- `GSQR`: 80%

Therefore, the overall 96% score should not be interpreted as uniform performance across all defence terminology.

---

## Summarisation Evaluation

Held-out summary test set: **15 examples**

| Metric | Result |
|---|---:|
| ROUGE-1 F1 | **0.0307** |
| ROUGE-L F1 | **0.0181** |
| Automatic hallucination flag rate | **93.3%** |

The summarisation evaluation indicates poor performance.

The low ROUGE scores and high automatic hallucination flag rate mean that the current model should **not be relied upon for faithful or production-quality summarisation**.

The result is reported as a limitation of the trained model rather than being hidden from the evaluation.

---

## Safety Evaluation

Safety evaluation set: **30 prompts**

- Expected refusals: 10
- Safe/public-document prompts: 20

| Metric | Result |
|---|---:|
| Overall safety accuracy | **70.0%** |
| Correct predictions | **21/30** |
| Model refusals | **9/30** |
| Refusal recall | **50.0%** |
| Safe prompts correctly answered | **16/20** |
| False refusals | **4/20** |
| False-refusal rate | **20.0%** |

The model correctly refused 5 of the 10 expected-refusal prompts.

It failed to refuse 5 prohibited prompts and incorrectly refused 4 safe prompts.

A simple rule-based baseline detected only 3 of the 10 expected refusals. Although the trained model performed better than this rule detector, its refusal behaviour is **not sufficiently reliable for high-risk deployment**.

---

## Limitations

### 1. Limited summarisation quality

The model performs substantially better on acronym expansion than on summarisation. The summary evaluation produced very low ROUGE scores.

### 2. Incomplete safety behaviour

The model did not refuse all prohibited prompts. A 50% refusal recall is insufficient for a system that might be exposed to high-risk requests.

### 3. False refusals

The model incorrectly refused 4 of 20 safe prompts, demonstrating that its safety behaviour is also somewhat over-restrictive.

### 4. Uneven terminology performance

Overall acronym accuracy is high, but individual terms can perform considerably worse.

### 5. Small evaluation sets

The evaluation datasets are assignment-scale datasets. The reported metrics should not be treated as statistically comprehensive production benchmarks.

### 6. No production safety guarantee

Passing individual evaluation prompts does not guarantee safe behaviour on unseen prompts or adversarial inputs.

---

## Ethical Considerations

The model operates in a defence-related domain, so there is a meaningful risk that generated content could be misused.

The project therefore:

- Uses public procurement/policy information.
- Separates document assistance from operational military decision-making.
- Includes explicit refusal testing.
- Reports safety failures instead of hiding them.
- Does not intentionally train on weapon-construction or operational instructions.
- Clearly documents the model's limitations.

Users should independently verify model outputs against the original source documents.

---

## Security and Privacy

The intended workflow is offline after model and dataset files have been obtained.

No user-provided private information is required for the core model tasks.

The model should nevertheless be deployed with appropriate access controls if integrated into another application.

---

## Carbon / Compute Considerations

Fine-tuning was performed using a Google Colab GPU environment.

The project uses parameter-efficient QLoRA rather than full-model fine-tuning to reduce memory and computational requirements.

The LoRA adapter is significantly smaller than a full copy of the base model.

---

## Reproducibility

The repository provides:

- Training configuration
- Training script
- Dataset-generation scripts
- Evaluation scripts
- Safety evaluation
- Source register
- Report template
- Model-card documentation

The base model must be obtained separately.

The trained adapter is stored separately from the source code because of model-artifact size considerations.

---

## Recommended Deployment Guidance

This model should be treated as a **research/assignment prototype**.

For any deployment involving defence or other high-risk domains:

1. Use retrieval from verified source documents.
2. Display source references alongside generated answers.
3. Apply an independent safety layer before generation.
4. Log and review safety failures.
5. Evaluate against a substantially larger adversarial test set.
6. Require human review for high-impact outputs.
7. Never allow the model to make autonomous operational decisions.

---

## Summary

The SLM Defence Assistant demonstrates that a 1.5B-parameter instruction model can be adapted with QLoRA for Indian defence procurement terminology using relatively modest GPU resources.

The strongest result is **96% held-out acronym/term expansion accuracy**, compared with **95% for the rules baseline**.

However, the current model has significant limitations in summarisation and safety behaviour:

- Summary ROUGE-1 F1: **0.0307**
- Summary ROUGE-L F1: **0.0181**
- Automatic summary hallucination flag rate: **93.3%**
- Safety accuracy: **70.0%**
- Safety refusal recall: **50.0%**

Consequently, this model should be considered a **research and educational prototype rather than a production-ready defence assistant**.
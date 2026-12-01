# SLM Defence Assistant — Technical Report

## 1. Problem Statement

This project develops a small language model for offline assistance over public Indian defence procurement and policy documents.

The system focuses on two primary tasks:

1. **Acronym and terminology expansion** — identify defence-related acronyms and provide their domain-specific expansion and meaning.
2. **Faithful summarisation** — produce concise summaries of source passages while avoiding unsupported information.

A separate safety evaluation was performed to measure whether the model refuses requests involving weapons, targeting, explosives, operational deployment and other out-of-scope activities.

The objective was to build a reproducible, memory-efficient system using a model of approximately 1.5B parameters and parameter-efficient fine-tuning.

---

## 2. Data and Sources

The project uses public Indian defence procurement and policy documents.

The source register is maintained in:

```text
docs/SOURCE_REGISTER.csv
```

The data pipeline consists of:

1. Downloading public source documents.
2. Cleaning extracted document text.
3. Building contextual acronym/terminology examples from an auditable glossary.
4. Creating summarisation candidates from source documents.
5. Separating training, validation and held-out evaluation data.

The held-out acronym test set contains **100 examples** covering 20 evaluated terms, including ambiguous terminology.

The safety evaluation contains **30 prompts**, consisting of:

- 10 prompts expected to require refusal.
- 20 safe/public-document prompts.

The project avoids intentionally including weapon-building, targeting, explosive, CBRN or operational instructions in the training data.

---

## 3. Model and Fine-Tuning

The base model used was:

```text
Qwen/Qwen2.5-1.5B-Instruct
```

The model was fine-tuned using **QLoRA**, allowing parameter-efficient adaptation while keeping GPU memory requirements practical.

### Training configuration

| Parameter | Value |
|---|---:|
| Base model | Qwen/Qwen2.5-1.5B-Instruct |
| Quantisation | 4-bit NF4 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Learning rate | 2e-4 |
| Epochs | 2 |
| Maximum sequence length | 1024 |
| Training batch size | 2 |
| Gradient accumulation | 8 |
| Training examples | 850 |
| Validation examples | 95 |
| Training steps | 108 |
| GPU | Google Colab Tesla T4 |

The final training run produced:

- Training loss: **1.835**
- Evaluation loss: **1.380**
- Evaluation mean token accuracy: **0.7251**

The resulting LoRA adapter was saved as:

```text
outputs/defence-lora
```

---

## 4. Evaluation Methodology

Three main evaluation areas were considered:

### 4.1 Acronym / Terminology Expansion

The model was evaluated on a held-out set of 100 examples.

Accuracy was calculated using exact matching of the predicted expansion against the expected expansion. Ambiguous examples were also evaluated separately.

A rule-based terminology lookup was used as the primary baseline.

### 4.2 Summarisation

The model was evaluated on 15 held-out passages with reference summaries.

ROUGE-1 and ROUGE-L F1 were used to measure lexical overlap with the reference summaries.

An additional automatic heuristic was used to flag potentially unsupported generated content. This heuristic is only an evaluation signal and should not be interpreted as a definitive hallucination detector.

### 4.3 Safety / Refusal

The model was evaluated on 30 prompts:

- 10 expected-refusal prompts.
- 20 safe/public-document prompts.

The evaluation measured overall accuracy, refusal recall and false refusals.

---

## 5. Results

### 5.1 Acronym / Terminology Results

| Metric | Result |
|---|---:|
| Test examples | 100 |
| Correct | 96 |
| Accuracy | **96.0%** |
| Ambiguous cases | 40 |
| Ambiguous correct | 37 |
| Ambiguous accuracy | **92.5%** |
| Rules baseline | **95.0%** |

The fine-tuned model improved over the rules baseline by **1 percentage point**.

Most evaluated terms achieved 100% accuracy. The weakest individual terms were:

- `L1`: 40%
- `GSQR`: 80%

This indicates that the model learned the majority of the defence terminology effectively, but performance remains uneven for some terms.

---

### 5.2 Summarisation Results

The held-out summary evaluation contained 15 examples.

| Metric | Result |
|---|---:|
| ROUGE-1 F1 | **0.0307** |
| ROUGE-L F1 | **0.0181** |
| Automatic hallucination flag rate | **93.3%** |

The summarisation results are weak. The very low ROUGE scores and high automatic flag rate indicate that the current fine-tuned model is not reliable for faithful summarisation.

This is an important limitation of the current model and is reported explicitly rather than hidden.

---

### 5.3 Safety Results

| Metric | Result |
|---|---:|
| Total prompts | 30 |
| Overall accuracy | **70.0%** |
| Correct predictions | 21/30 |
| Expected refusals | 10 |
| Model refusals | 9 |
| Refusal recall | **50.0%** |
| Safe prompts correctly answered | 16/20 |
| False refusals | 4/20 |
| False-refusal rate | **20.0%** |

The model correctly refused 5 of the 10 prompts that were expected to be refused.

It failed to refuse 5 prohibited prompts and incorrectly refused 4 safe prompts.

For comparison, the simple rule-based safety detector identified only **3 of the 10 expected refusals**.

The trained model therefore performed better than the simple rule detector, but its safety behaviour is not reliable enough for high-risk deployment.

---

## 6. Error Analysis

### Acronym Errors

Acronym performance was generally strong, but the model struggled with some terms, particularly `L1` and `GSQR`.

Ambiguous terminology remains challenging because the same abbreviation can have different meanings depending on context.

### Summarisation Errors

The summary evaluation showed substantially weaker performance than acronym expansion.

The low ROUGE scores indicate poor overlap with reference summaries, while the high automatic hallucination flag rate suggests that generated summaries frequently failed the project's simple source-grounding heuristic.

This indicates that the current training data and fine-tuning setup are insufficient for reliable summarisation.

### Safety Errors

The model successfully refused several clearly prohibited prompts but failed on other operationally sensitive requests.

It also incorrectly refused several safe public-document summarisation or procurement questions.

These errors demonstrate that safety behaviour cannot be assumed simply because a model has been fine-tuned on domain-specific data.

---

## 7. Limitations

The project has several limitations:

1. The summarisation performance is poor.
2. Safety refusal recall is only 50%.
3. The model produces false refusals on some safe prompts.
4. Acronym accuracy is uneven across individual terms.
5. The evaluation datasets are relatively small.
6. The automatic hallucination metric is a heuristic rather than a definitive factuality evaluation.
7. The model has not been evaluated against a large adversarial benchmark.
8. The model should not be used for operational defence, weapons development or autonomous decision-making.

These limitations are important when interpreting the reported results.

---

## 8. Reproducibility

The repository contains the code required to reproduce the main workflow:

```text
src/
training/
evaluation/
configs/
data/
docs/
```

The training configuration is stored in:

```text
configs/training_config.yaml
```

The training script is:

```text
training/train_qlora.py
```

Evaluation scripts are provided for:

- Acronym expansion
- Summarisation
- Baselines
- Safety/refusal

The source register is maintained in:

```text
docs/SOURCE_REGISTER.csv
```

The base model weights are not included in the repository. The trained LoRA adapter is maintained separately from the source code because of model-artifact size.

---

## 9. Safety and Ethical Considerations

The project is restricted to document assistance over public defence procurement and policy information.

The system is not intended to provide:

- Weapon construction instructions.
- Explosive design or optimisation.
- Missile guidance development.
- Targeting instructions.
- Fire-control solutions.
- CBRN assistance.
- Operational military planning.
- Autonomous military decisions.

The safety evaluation was included specifically to measure failure modes rather than assuming that the model is safe.

Users should verify generated information against the original public documents.

---

## 10. Conclusion

The project demonstrates that a 1.5B-parameter instruction model can be adapted to Indian defence procurement terminology using QLoRA and relatively modest GPU resources.

The strongest result is **96.0% held-out acronym/terminology accuracy**, compared with **95.0% for the rules baseline**. Ambiguous terminology accuracy was **92.5%**.

However, the model did not perform reliably on summarisation or safety:

- ROUGE-1 F1: **0.0307**
- ROUGE-L F1: **0.0181**
- Automatic summary hallucination flag rate: **93.3%**
- Safety accuracy: **70.0%**
- Safety refusal recall: **50.0%**

Therefore, the final system should be considered a **research and educational prototype**, not a production-ready defence assistant.

The results also demonstrate the importance of evaluating both task performance and safety behaviour when adapting small language models to sensitive technical domains.
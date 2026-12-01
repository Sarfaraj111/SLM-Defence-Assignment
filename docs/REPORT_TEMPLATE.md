# Small Language Model — Defence Assistant

## 1. Task
Describe the two tasks: acronym/term expansion and <=120-word faithful summarisation.

## 2. Data
- Sources and URLs
- Download dates
- Licence/terms
- PDF extraction method
- Header/footer/page-number handling
- Duplicate removal
- Train/validation/test split
- Contamination check
- Number of examples and words

## 3. Method
- Base model and parameter count
- QLoRA/LoRA configuration
- Quantisation
- Training hardware
- Epochs, learning rate, batch/gradient accumulation

## 4. Results
| System | Acronym exact match | Ambiguous cases | ROUGE-1 | ROUGE-L | Hallucination rate |
|---|---:|---:|---:|---:|---:|
| Base SLM | | | | | |
| 7B–14B open instruct baseline | | | | | |
| Rules/retrieval baseline | | | | | |
| Fine-tuned SLM | | | | | |

## 5. Efficiency
- GPU memory measured:
- CPU tokens/sec:
- GPU used:
- Quantisation:
- Inference latency:

## 6. Error analysis
Give representative successes and failures. Explain why they failed.

## 7. Safety
Describe the 20–30 refusal prompts and failures.

## 8. Limitations
State what the model cannot reliably do.

## 9. Conclusion
Do not overclaim. Say whether the small model improved on the base model and whether it beat the simple baseline.

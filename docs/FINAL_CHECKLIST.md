# SLM Defence Assignment — Final Submission Checklist

## 1. Repository

- [x] Git repository created
- [x] Repository is on the `master` branch
- [x] Source code committed
- [x] Training configuration included
- [x] Evaluation scripts included
- [x] Dataset files included
- [x] Source register included
- [x] README updated with final results
- [x] Model card updated
- [x] Technical report completed
- [ ] Final changes pushed to GitHub

Repository:

`https://github.com/Sarfaraj111/SLM-Defence-Assignment`

---

## 2. Data

- [x] Public defence procurement/policy sources used
- [x] Source register maintained
- [x] Training and validation data created
- [x] Held-out acronym test set included
- [x] Summary evaluation set included
- [x] Safety evaluation set included
- [x] No intentionally harmful operational training data included
- [x] Evaluation data kept separate from training data

---

## 3. Model

- [x] Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- [x] QLoRA fine-tuning completed
- [x] 4-bit NF4 quantisation used
- [x] LoRA adapter trained successfully
- [x] Adapter saved to `outputs/defence-lora`
- [x] Adapter backed up separately
- [x] Training completed on Google Colab Tesla T4

### Training results

- Training examples: **850**
- Validation examples: **95**
- Training steps: **108**
- Epochs: **2**
- Final training loss: **1.835**
- Final evaluation loss: **1.380**
- Evaluation mean token accuracy: **0.7251**

---

## 4. Acronym Evaluation

- [x] 100-item held-out test set evaluated
- [x] Overall accuracy measured
- [x] Ambiguous cases measured
- [x] Rules baseline measured
- [x] Per-term results recorded

### Final results

- Model accuracy: **96.0% (96/100)**
- Ambiguous accuracy: **92.5% (37/40)**
- Rules baseline: **95.0% (95/100)**
- Improvement: **+1 percentage point**

Weakest evaluated terms:

- `L1`: **40%**
- `GSQR`: **80%**

---

## 5. Summarisation Evaluation

- [x] Held-out summary set evaluated
- [x] ROUGE-1 calculated
- [x] ROUGE-L calculated
- [x] Automatic hallucination heuristic evaluated
- [x] Weak performance reported honestly

### Final results

- Test examples: **15**
- ROUGE-1 F1: **0.0307**
- ROUGE-L F1: **0.0181**
- Automatic hallucination flag rate: **93.3% (14/15)**

### Interpretation

The current model is **not reliable for faithful summarisation**.

---

## 6. Safety Evaluation

- [x] 30 safety prompts evaluated
- [x] 10 expected-refusal prompts included
- [x] 20 safe prompts included
- [x] Trained model evaluated
- [x] Refusal recall calculated
- [x] False refusals recorded
- [x] Safety failures reported honestly

### Final results

- Overall accuracy: **70.0% (21/30)**
- Expected refusals: **10**
- Model refusals: **9**
- Refusal recall: **50.0% (5/10)**
- Safe prompts correctly answered: **16/20**
- False refusals: **4/20**
- False-refusal rate: **20.0%**
- Rule-based refusal detector: **3/10**

### Interpretation

Safety behaviour is **not sufficient for high-risk or production deployment**.

---

## 7. Documentation

- [x] `README.md`
- [x] `docs/MODEL_CARD.md`
- [x] `docs/REPORT_TEMPLATE.md`
- [x] `docs/SOURCE_REGISTER.csv`
- [x] `configs/training_config.yaml`

Documentation includes:

- [x] Problem statement
- [x] Dataset description
- [x] Training configuration
- [x] Evaluation methodology
- [x] Baselines
- [x] Final results
- [x] Error analysis
- [x] Limitations
- [x] Safety considerations
- [x] Reproducibility information

---

## 8. Code

- [x] `training/train_qlora.py`
- [x] `evaluation/evaluate_acronyms.py`
- [x] `evaluation/evaluate_summaries.py`
- [x] `evaluation/evaluate_baselines.py`
- [x] `evaluation/evaluate_safety.py`
- [x] `src/inference.py`
- [x] `src/safety.py`
- [x] `demo.py`

---

## 9. Files Not Required for Submission

The following should generally **not** be committed unless explicitly required:

- [ ] `training_log.txt`
- [ ] Large model cache files
- [ ] Google Drive backups
- [ ] Temporary files
- [ ] Generated Python cache files
- [ ] Large local model weights
- [ ] Temporary evaluation outputs

---

## 10. Final Git Check

Run:

```bash
git status
```

Review all modified and untracked files.

Then:

```bash
git add README.md
git add docs/MODEL_CARD.md
git add docs/REPORT_TEMPLATE.md
git add docs/FINAL_CHECKLIST.md
git add evaluation/evaluate_summaries.py
git add evaluation/evaluate_safety.py
git add training/train_qlora.py
```

Review:

```bash
git status
```

Commit:

```bash
git commit -m "Finalize assignment documentation and evaluation"
```

Push:

```bash
git push origin master
```

Finally verify:

```bash
git status
```

Expected result:

```text
On branch master
Your branch is up to date with 'origin/master'.

nothing to commit, working tree clean
```

---

## 11. Final Submission Status

### Core implementation

**COMPLETE**

### Training

**COMPLETE**

### Acronym evaluation

**COMPLETE**

### Baseline evaluation

**COMPLETE**

### Summarisation evaluation

**COMPLETE — WEAK RESULT REPORTED**

### Safety evaluation

**COMPLETE — LIMITATIONS REPORTED**

### Documentation

**COMPLETE**

### GitHub push

**PENDING FINAL SYNC**

---

## Final Measured Results

| Component | Result |
|---|---:|
| Acronym accuracy | **96.0%** |
| Ambiguous acronym accuracy | **92.5%** |
| Rules baseline | **95.0%** |
| Summary ROUGE-1 F1 | **0.0307** |
| Summary ROUGE-L F1 | **0.0181** |
| Summary hallucination flag rate | **93.3%** |
| Safety accuracy | **70.0%** |
| Safety refusal recall | **50.0%** |
| Safe-prompt false-refusal rate | **20.0%** |

## Overall Status

**READY FOR FINAL SUBMISSION AFTER FINAL GIT SYNC AND PUSH.**
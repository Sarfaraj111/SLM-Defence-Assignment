# Data Notes

## Acronym Test Set

`test_acronyms.jsonl` contains a 100-item auditable test set covering 20 defence procurement terms. The examples include contextual cases designed to distinguish defence-specific meanings from common civilian meanings.

The test set is kept separate from the training and validation datasets.

Each test item contains:
- the term/acronym
- contextual input
- expected expansion
- expected meaning
- ambiguity flag
- source information
- labelling notes

## Summary Dataset

`summary_train.jsonl` and `summary_test.jsonl` contain 500–1,500 word public-document passages for the summarization task.

Reference summaries were generated using an extractive, rule-based summarization script (`src/create_reference_summaries.py`). These references are therefore **automatic extractive reference drafts, not human-written gold summaries**.

This limitation should be considered when interpreting ROUGE and BERTScore results.

The final summary test set contains 15 held-out examples. The evaluation additionally includes manual factual-hallucination assessment.

## Training and Validation Data

`train.jsonl` contains the combined acronym and summarization training examples.

`validation.jsonl` contains the held-out validation examples used during fine-tuning.

The final dataset contains:
- 850 training examples
- 95 validation examples
- 100 acronym test examples
- 15 summary test examples

## Public Sources

The primary downloaded source used for extraction was the public DAP 2020 government document. Source information, download date, and file hash are recorded in:

`docs/SOURCE_REGISTER.csv`

`docs/download_manifest.json`

Only publicly accessible material was used. Restricted, classified, operational, or otherwise prohibited defence content was excluded from the intended dataset scope.

## Reproducibility

The data-processing pipeline is implemented in:

- `src/download_sources.py`
- `src/clean_documents.py`
- `src/build_acronym_dataset.py`
- `src/build_summary_dataset.py`
- `src/create_reference_summaries.py`
- `src/merge_datasets.py`

The evaluation scripts are located in the `evaluation/` directory.
# Data notes

`test_acronyms.jsonl` is a 100-item auditable test set covering 20 defence procurement terms with context designed to include civilian-meaning traps. The labels are based on the glossary and the cited public sources.

For the final submission, keep this test set completely separate from training data. Expand the training corpus from downloaded public documents and manually review generated examples.

`summary_test.jsonl` is intentionally not populated with copyrighted source passages. Run the source-download/cleaning pipeline and create a held-out set of 500–1,500 word passages with human reference summaries.

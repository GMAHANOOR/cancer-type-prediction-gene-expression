# Data

## Source dataset

This project uses the **Gene Expression Cancer RNA-Seq** dataset from the
UCI Machine Learning Repository (TCGA Pan-Cancer):

https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq

The notebook downloads and extracts it automatically:

```text
https://archive.ics.uci.edu/static/public/401/gene%2Bexpression%2Bcancer%2Brna%2Bseq.zip
```

- 801 samples, 20,531 gene-expression features
- Classes: BRCA (300), KIRC (146), LUAD (141), PRAD (136), COAD (78)
- After removing 267 constant genes: 20,264 genes
- Stratified 80/20 split (`random_state=42`): 640 train / 161 test

## Files in this repository

| File | Description |
|---|---|
| `sample/example_samples.csv` | 10 held-out test samples (10 x 20,264 genes), ready to upload to the app for a quick test. |

## Testing CSVs (not stored in Git)

The full held-out test set (`testing_samples.csv`, 161 x 20,264, about 40 MB)
and its labelled version are intentionally **not** committed, to keep the
repository small and within GitHub file-size guidance. Regenerate them by
running the notebook: Module 4 saves example samples from `X_test`, and the
full test inputs are `X_test` with true labels in `y_test`.

App input format: one row per sample, one column per gene, first column =
sample ID. Do not upload a labelled file to the app; use labels only to check
predictions afterwards.

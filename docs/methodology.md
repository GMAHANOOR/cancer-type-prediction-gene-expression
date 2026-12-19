# Methodology Notes

## Pipeline design

Every classifier uses the same scikit-learn pipeline:

```text
SimpleImputer(median) -> SelectKBest(ANOVA F-test, k=320) -> StandardScaler -> classifier
```

Because preprocessing lives inside the pipeline, it is refitted on training
data only within every cross-validation fold. This prevents data leakage from
feature selection and scaling.

## Hyperparameter tuning

- RandomizedSearchCV over `k`, SVM `C`, kernel and gamma, scored by macro F1
  with 5-fold stratified cross-validation.
- GridSearchCV refined around the best randomized values.
- Final SVM: linear kernel, C = 7.6761, top 320 genes.
- Best CV macro F1: 0.9987.

## Evaluation

- Held-out test set: 161 samples from a stratified 80/20 split
  (`random_state=42`).
- Metrics: accuracy plus macro precision, recall and F1, so each cancer type
  counts equally despite class imbalance.
- Final SVM test accuracy: 0.9938; macro F1: 0.9947.

## Prediction

New CSV inputs are reindexed to the exact 20,264 training genes. Missing
genes are filled with training medians, then the saved pipeline applies
feature selection, scaling and classification. The app reports the predicted
cancer type, confidence and per-class probabilities, and flags
low-confidence samples for manual review.

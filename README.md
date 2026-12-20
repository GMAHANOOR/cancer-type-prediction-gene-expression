# Cancer Type Prediction from Gene Expression

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Gradio](https://img.shields.io/badge/Gradio-App-FF7C00)](https://www.gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A machine-learning platform that predicts cancer type from RNA-seq gene-expression data. The project compares six classifiers using leakage-safe pipelines, selects the best model by cross-validation, and serves predictions through a Gradio web interface with confidence scores for every sample.

> **Research and learning only.** This project is not a medical device and must not be used for diagnosis or treatment decisions.

## Key Results

Results below are taken from the saved outputs in [`notebooks/cancer_prediction.ipynb`](notebooks/cancer_prediction.ipynb).

| Item | Result |
|---|---:|
| Samples | 801 |
| Genes after cleaning | 20,264 |
| Genes used by final model | 320 |
| Cancer types | 5 — BRCA, COAD, KIRC, LUAD, PRAD |
| Train / test split | 640 / 161 (stratified 80/20) |
| Best model | SVM (linear kernel, C = 7.6761) |
| Cross-validation macro F1 | **0.9987 ± 0.0026** |
| Test accuracy | **0.9938** |
| Test macro precision / recall / F1 | 0.9967 / 0.9929 / 0.9947 |

## Workflow

![End-to-end workflow](assets/workflow.svg)

## System Architecture

![Five-module architecture](assets/architecture.svg)

The notebook is organised into five modules:

1. **Data Management** — download, validate, match sample IDs, clean gene-expression data.
2. **Parameters** — ANOVA, mutual information and PCA exploration; RandomizedSearchCV followed by GridSearchCV.
3. **Model Training** — train and compare six classifiers with 5-fold cross-validation.
4. **Predictions** — single and batch prediction, confidence scores, prediction logging, Gradio interface.
5. **Reporting** — performance summary, confusion matrices, graphs and an HTML report.

## Features

- End-to-end notebook that runs top to bottom in Google Colab
- Leakage-safe scikit-learn pipelines: median imputation → ANOVA `SelectKBest` → `StandardScaler` → classifier
- Hyperparameter tuning with RandomizedSearchCV and GridSearchCV, scored by macro F1
- Six models compared: Logistic Regression, KNN, SVM, Random Forest, Decision Tree and Neural Network (MLP)
- Batch prediction from CSV with per-class probabilities and confidence
- Low-confidence flagging for manual review
- Prediction log saved to CSV
- Example samples included for immediate testing

## Model Comparison

![Model comparison chart](assets/model_comparison.svg)

| Rank | Model | Test Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | CV F1 Mean | CV F1 Std |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | SVM | 0.9938 | 0.9967 | 0.9929 | 0.9947 | 0.9987 | 0.0026 |
| 2 | Logistic Regression | 0.9938 | 0.9967 | 0.9929 | 0.9947 | 0.9987 | 0.0027 |
| 3 | KNN | 0.9938 | 0.9967 | 0.9929 | 0.9947 | 0.9974 | 0.0032 |
| 4 | Neural Network | 0.9938 | 0.9967 | 0.9929 | 0.9947 | 0.9974 | 0.0032 |
| 5 | Random Forest | 0.9876 | 0.9935 | 0.9857 | 0.9893 | 0.9974 | 0.0032 |
| 6 | Decision Tree | 0.9689 | 0.9734 | 0.9536 | 0.9621 | 0.9737 | 0.0173 |

Source: Module 3 saved outputs in the notebook. Macro averaging gives every cancer type equal weight.

### Best Model — Per-Class Test Results (SVM)

| Cancer Type | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| BRCA | 0.9836 | 1.0000 | 0.9917 | 60 |
| COAD | 1.0000 | 1.0000 | 1.0000 | 16 |
| KIRC | 1.0000 | 1.0000 | 1.0000 | 30 |
| LUAD | 1.0000 | 0.9643 | 0.9818 | 28 |
| PRAD | 1.0000 | 1.0000 | 1.0000 | 27 |

## 3. Dataset

**Gene Expression Cancer RNA-Seq** from the UCI Machine Learning Repository, derived from The Cancer Genome Atlas (TCGA) Pan-Cancer data.

- Dataset page: https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq
- Samples: 801 tumour samples
- Original features: 20,531 gene-expression values per sample
- Classes: BRCA (300), KIRC (146), LUAD (141), PRAD (136), COAD (78)

The notebook downloads the dataset automatically. Large data files are not stored in this repository; see [`data/README.md`](data/README.md).

Please cite the UCI Machine Learning Repository and the original TCGA Pan-Cancer source when using this dataset:

> Kelly, M., Longjohn, R., & Nottingham, K. (2023). *The UCI Machine Learning Repository*. University of California, Irvine. https://archive.ics.uci.edu

## 4. Dataset establishment and usage

### Methodology

1. Loaded 20,531 gene columns for 801 samples and matched expression data to labels by sample ID.
2. Validated format, numeric values, missing labels, duplicates, missing and infinite values.
3. Removed 267 constant (zero-variance) genes, leaving 20,264 genes.
4. Split data with a stratified 80/20 train-test split (`random_state=42`): 640 training and 161 testing samples.
5. Ranked genes with the ANOVA F-test (`SelectKBest`). Mutual information was used as a second ranking; PCA was used for exploration only (530 components retain 95% of variance).
6. Tuned the SVM pipeline with RandomizedSearchCV, then GridSearchCV around the best values. The final model keeps the top 320 genes with a linear kernel and C = 7.6761.
7. Trained six classifiers in identical pipelines so imputation, feature selection and scaling are fitted on training data only, inside every cross-validation fold. This prevents data leakage.
8. Evaluated with accuracy and macro precision, recall and F1 on the held-out test set, plus 5-fold cross-validation macro F1 on the training set.

## 1. Environment

```bash
git clone https://github.com/GMAHANOOR/cancer-type-prediction-gene-expression.git
cd cancer-type-prediction-gene-expression
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Train / Test

### Run in Google Colab

1. Open [`notebooks/cancer_prediction.ipynb`](notebooks/cancer_prediction.ipynb) in Google Colab.
2. Select **Runtime → Run all**.
3. Wait for Modules 1–5 to finish: dataset download, cleaning, tuning, training, evaluation and reporting.
4. The final cell launches the Gradio app and prints a public link. Open that link.
5. Upload a gene-expression CSV, or tick **Use the example samples**, then press **Predict cancer type**.

Input CSV format: one row per sample, one column per gene, first column = sample ID. A ready-to-upload example is provided at [`data/sample/example_samples.csv`](data/sample/example_samples.csv).

### Run the App Locally

The app needs the trained model bundle created by Module 4 of the notebook.

```bash
pip install -r requirements.txt
python app.py
```

Keep `cancer_model_bundle.joblib` in the repository root (or in `models/`) before launching. The app reads example samples from `data/sample/example_samples.csv` automatically. Sharing `app.py` alone without the model bundle will not work.

## How the App Works

1. Run the notebook first (Modules 1–5) so the dataset is downloaded, the models are trained and compared, and the trained model bundle (`cancer_model_bundle.joblib`) is created.
2. Launch the Gradio app from the final notebook cell in Colab, or locally with `python app.py` after placing the model bundle in the repository root (or `models/`).
3. Upload a gene-expression CSV (one row per sample, one column per gene, first column = sample ID), or tick **Use the example samples** to try `data/sample/example_samples.csv`.
4. Press **Predict cancer type**. The app reindexes the uploaded genes to the exact training gene order, fills any missing genes with training medians, and runs the selected SVM pipeline (imputation → ANOVA feature selection → scaling → classifier).
5. Read the output: predicted cancer type (BRCA, COAD, KIRC, LUAD or PRAD), per-class probabilities and a confidence score for every sample. Low-confidence predictions are flagged for manual review, and predictions are logged to CSV.

> Research and learning only — predictions must never be used for medical diagnosis.

## Project Structure

```text
cancer-type-prediction-gene-expression/
├── README.md
├── LICENSE
├── app.py
├── requirements.txt
├── assets/
│   ├── workflow.svg
│   ├── architecture.svg
│   └── model_comparison.svg
├── notebooks/
│   └── cancer_prediction.ipynb
├── data/
│   ├── README.md
│   └── sample/
│       └── example_samples.csv
└── docs/
    └── methodology.md
```

## Limitations and Ethics

- The dataset contains only five cancer types from one public cohort; performance may not generalise to other cohorts, platforms or populations.
- Class sizes are imbalanced (BRCA is the largest class), so macro metrics are reported alongside accuracy.
- Gene identifiers in this dataset version are anonymised (`gene_0`, `gene_1`, ...), which limits biological interpretation of selected genes.
- High test performance on this benchmark does not imply clinical validity. External validation, calibration and clinical review would be required before any real-world use.
- Predictions are for research and learning only, never for medical diagnosis.

## Future Work

- External validation on an independent cohort
- Probability calibration and uncertainty analysis
- Biological interpretation with mapped gene symbols and pathway enrichment
- Per-model hyperparameter tuning for every classifier
- Model explainability (for example SHAP) for selected genes
- Deployment with Docker and a hosted demo

## 5. Citation

If you use this code, please cite this repository and the dataset sources below. There is no associated paper for this project.

```text
Maha Noor Gulzar (2026). Cancer Type Prediction from Gene Expression.
GitHub: https://github.com/GMAHANOOR/cancer-type-prediction-gene-expression
```

Dataset: Kelly, M., Longjohn, R., & Nottingham, K. (2023). *The UCI Machine Learning Repository*. University of California, Irvine. https://archive.ics.uci.edu — Gene Expression Cancer RNA-Seq dataset, derived from The Cancer Genome Atlas (TCGA) Pan-Cancer data.

## Author

**Maha Noor Gulzar**

## Acknowledgements

- UCI Machine Learning Repository for hosting the dataset
- The Cancer Genome Atlas (TCGA) Pan-Cancer project as the original data source
- scikit-learn, pandas, NumPy, Matplotlib, Seaborn and Gradio open-source communities

## License

This project is licensed under the **MIT License** — everyone is free to use, copy, modify, merge, publish, distribute, sublicense and/or sell copies of the software, provided the copyright and permission notices are included. The software is provided "as is", without warranty of any kind. See [LICENSE](LICENSE) for the full text.

Copyright (c) 2026 Maha Noor Gulzar.

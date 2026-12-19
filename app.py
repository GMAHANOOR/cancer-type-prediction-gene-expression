"""Cancer Type Prediction app (Gradio).

Run locally:  python app.py
In Colab the notebook launches this same app with a public share link.
Needs cancer_model_bundle.joblib (and optionally example_samples.csv)
in the same folder as this file. Real data only; research/learning use,
not for medical diagnosis.
"""
import os
from datetime import datetime

import gradio as gr
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
def _first_existing(*paths):
    for path in paths:
        if os.path.exists(path):
            return path
    return paths[0]

MODEL_FILE = _first_existing(
    os.path.join(BASE_DIR, "cancer_model_bundle.joblib"),
    os.path.join(BASE_DIR, "models", "cancer_model_bundle.joblib"),
    "cancer_model_bundle.joblib",
)
EXAMPLE_FILE = _first_existing(
    os.path.join(BASE_DIR, "example_samples.csv"),
    os.path.join(BASE_DIR, "data", "sample", "example_samples.csv"),
    "example_samples.csv",
)
LOG_FILE = os.path.join(BASE_DIR, "prediction_log.csv")

_bundle = None

def load_bundle():
    global _bundle
    if _bundle is None:
        if not os.path.exists(MODEL_FILE):
            raise FileNotFoundError(
                "cancer_model_bundle.joblib not found. Run the notebook "
                "Modules 1-4 first (it saves the bundle), then launch the app.")
        _bundle = joblib.load(MODEL_FILE)
    return _bundle

def prepare_input(df, bundle):
    genes = bundle["training_genes"]
    df = df.loc[:, ~df.columns.duplicated()]
    matched = len(set(df.columns) & set(genes))
    if matched < 0.5 * len(genes):
        raise ValueError(
            f"Only {matched} of {len(genes)} expected genes were found. "
            "Rows must be samples and columns must be gene names.")
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.reindex(columns=genes)
    return df.fillna(bundle["training_medians"]), matched

def predict_dataframe(df):
    bundle = load_bundle()
    model, classes = bundle["model"], bundle["classes"]
    threshold = bundle["low_confidence_threshold"]
    prepared, matched = prepare_input(df, bundle)
    probabilities = model.predict_proba(prepared)
    confidence = probabilities.max(axis=1)
    result = pd.DataFrame({
        "Sample_ID": prepared.index.astype(str),
        "Predicted_Cancer_Type": np.array(classes)[probabilities.argmax(axis=1)],
        "Confidence (%)": (confidence * 100).round(2),
    })
    for i, cancer in enumerate(classes):
        result[f"P({cancer}) %"] = (probabilities[:, i] * 100).round(2)
    result["Status"] = np.where(confidence >= threshold, "OK",
                                "Low confidence - review manually")
    return result, matched

def predict_file(uploaded_file, use_example):
    try:
        if uploaded_file is not None:
            path = uploaded_file if isinstance(uploaded_file, str) else uploaded_file.name
            data = pd.read_csv(path, index_col=0)
            source = os.path.basename(path)
        elif use_example:
            if not os.path.exists(EXAMPLE_FILE):
                return None, "example_samples.csv not found. Run Module 4 first, or upload a CSV."
            data = pd.read_csv(EXAMPLE_FILE, index_col=0)
            source = "example_samples.csv"
        else:
            return None, "Please upload a CSV file, or tick 'Use the example samples'."
        result, matched = predict_dataframe(data)
        entry = pd.DataFrame({
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Mode": "Gradio app", "Model": load_bundle()["model_name"],
            "Sample_ID": result["Sample_ID"].values,
            "Predicted_Cancer_Type": result["Predicted_Cancer_Type"].values,
            "Confidence (%)": result["Confidence (%)"].values,
        })
        entry.to_csv(LOG_FILE, mode="a", header=not os.path.exists(LOG_FILE), index=False)
        review = int((result["Status"] != "OK").sum())
        status = (f"Done: {len(result)} sample(s) from {source}, {matched} genes matched, "
                  f"{review} need manual review. Model: {load_bundle()['model_name']}. "
                  "Research/learning only, not for medical diagnosis.")
        return result, status
    except Exception as error:
        return None, f"Error: {type(error).__name__}: {error}"

def build_app():
    try:
        bundle = load_bundle()
        model_info = (f"**Model:** {bundle['model_name']}  |  "
                      f"**Cancer types:** {', '.join(bundle['classes'])}  |  " +
                      "  |  ".join(f"{k}: {v:.4f}" for k, v in bundle["test_metrics"].items()))
    except Exception as error:
        model_info = f"Model bundle not loaded yet: {error}"
    with gr.Blocks(title="Cancer Type Predictor") as app:
        gr.Markdown("# Cancer Type Prediction from Gene Expression")
        gr.Markdown("Machine Learning-Based Cancer Type Prediction and Gene Expression "
                    "Analysis Platform. For learning and research only, not for medical use.")
        gr.Markdown(model_info)
        gr.Markdown("Upload a CSV: one row per sample, one column per gene, "
                    "first column = sample ID. Or use the example samples.")
        uploaded = gr.File(label="Upload CSV file", file_types=[".csv"], type="filepath")
        use_example = gr.Checkbox(label="Use the example samples instead", value=False)
        predict_btn = gr.Button("Predict cancer type", variant="primary")
        status = gr.Textbox(label="Status", interactive=False)
        results = gr.Dataframe(label="Predictions", interactive=False)
        predict_btn.click(fn=predict_file, inputs=[uploaded, use_example],
                          outputs=[results, status])
    return app

if __name__ == "__main__":
    build_app().launch(server_name="0.0.0.0", server_port=7860, share=True)

#!/usr/bin/env python3
"""
evaluate_and_report.py

Single-file script that:
 - defines evaluate_dataset(...) (was previously in a separate file)
 - runs evaluation using your model loader and predict function
 - computes metrics and saves images: confusion matrix, ROC, PR, calibration, confidence histogram
 - saves metrics.json and predictions CSV

Place this file in your project root and run from the project root:
python evaluate_and_report.py --csv ./high_quality_slang_dataset_200.csv --weights weights/slang_model_weights.pth --out_dir metrices
"""

import sys
from pathlib import Path
import os
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    classification_report, roc_auc_score, roc_curve, precision_recall_curve,
    auc, brier_score_loss
)
from sklearn.calibration import calibration_curve

plt.rcParams.update({'figure.max_open_warning': 0})

# === Make project root importable (robust for different cwd when running) ===
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import your model/tokenizer loader and prediction function
# These should exist as predict.py (get_model_and_tokenizers) and utils/predict_slang.py (predict_slang)
from predict import get_model_and_tokenizers
from utils.predict_slang import predict_slang

# -------------------------
# evaluate_dataset function
# -------------------------
def _label_to_int(label):
    """
    Convert label values to int: returns 1 for slang, 0 for not slang.
    Accepts: "Yes"/"No", "yes"/"no", 1/0, "Slang"/"Not Slang", True/False
    """
    if pd.isna(label):
        raise ValueError("Found NaN label")
    if isinstance(label, (int, np.integer)):
        return int(label)
    s = str(label).strip().lower()
    if s in {"yes", "y", "slang", "1", "true", "t"}:
        return 1
    if s in {"no", "n", "nonslang", "not slang", "0", "false", "f"}:
        return 0
    # if ambiguous, raise so user can fix dataset
    raise ValueError(f"Unrecognized label value: {label}")

def evaluate_dataset(csv_path,
                     sentence_col="Sentence",
                     label_col="Slang",
                     weights_path="weights/slang_model_weights.pth",
                     batch_size=16,
                     save_preds_path=None,
                     device=None):
    """
    Evaluate your slang classifier on a CSV dataset.

    - csv_path : path to CSV containing test examples
    - sentence_col : column name for sentence text
    - label_col : column name for ground-truth labels
    - weights_path : passed to get_model_and_tokenizers
    - batch_size : how many samples per internal loop (predict_slang is called per sentence)
    - save_preds_path : if provided, predictions will be saved to this CSV
    - device : optional torch.device override

    Returns:
      metrics : dict
      preds_df : pandas.DataFrame with columns:
         Sentence, TrueLabelRaw, TrueLabelInt, PredInt, PredLabel, Confidence, Prob_Not_Slang, Prob_Slang
    """
    # 1) load CSV
    df = pd.read_csv(csv_path)
    if sentence_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"CSV must contain columns '{sentence_col}' and '{label_col}'")

    sentences = df[sentence_col].astype(str).tolist()
    true_labels_raw = df[label_col].tolist()
    true_labels = [ _label_to_int(l) for l in true_labels_raw ]

    # 2) load model & tokenizers
    # get_model_and_tokenizers should return (model, device, bert_tok, roberta_tok)
    model, model_device, bert_tok, roberta_tok = get_model_and_tokenizers(weights_path=weights_path)
    if device is not None:
        model_device = device
        model.to(model_device)

    model.eval()
    preds = []
    confidences = []
    probs_list = []

    # 3) batch inference
    with torch.no_grad():
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i+batch_size]
            for text in batch:
                pred, conf, probs = predict_slang(model, bert_tok, roberta_tok, text, model_device)
                pred_i = int(pred)
                conf_f = float(conf)
                probs_f = [float(p) for p in probs]
                preds.append(pred_i)
                confidences.append(conf_f)
                probs_list.append(probs_f)

    # 4) metrics
    y_true = np.array(true_labels)
    y_pred = np.array(preds)
    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', pos_label=1)
    cm = confusion_matrix(y_true, y_pred)
    cls_report = classification_report(y_true, y_pred, target_names=["Not Slang (0)", "Slang (1)"])

    metrics = {
        "accuracy": accuracy,
        "precision_slang": float(precision),
        "recall_slang": float(recall),
        "f1_slang": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "n_samples": int(len(sentences))
    }

    preds_df = pd.DataFrame({
        sentence_col: sentences,
        "TrueLabelRaw": true_labels_raw,
        "TrueLabelInt": y_true,
        "PredInt": y_pred,
        "PredLabel": ["Slang" if p==1 else "Not Slang" for p in y_pred],
        "Confidence": confidences,
        "Prob_Not_Slang": [p[0] if len(p)>=2 else None for p in probs_list],
        "Prob_Slang": [p[1] if len(p)>=2 else None for p in probs_list],
    })

    if save_preds_path:
        preds_df.to_csv(save_preds_path, index=False)

    return metrics, preds_df

# -------------------------
# plotting / reporting utils
# -------------------------
def save_confusion_matrix(cm, labels, outpath):
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
           xticklabels=labels, yticklabels=labels,
           ylabel='True label', xlabel='Predicted label', title='Confusion Matrix')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fmt = 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(int(cm[i, j]), fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

def save_roc_curve(y_true, y_score, outpath):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6,6))
    ax.plot(fpr, tpr, lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    ax.plot([0,1],[0,1], linestyle='--', color='gray')
    ax.set(xlabel='False Positive Rate', ylabel='True Positive Rate', title='ROC Curve')
    ax.legend(loc='lower right')
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return roc_auc

def save_pr_curve(y_true, y_score, outpath):
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    pr_auc = auc(recall, precision)
    fig, ax = plt.subplots(figsize=(6,6))
    ax.plot(recall, precision, lw=2, label=f'PR curve (AUC = {pr_auc:.4f})')
    ax.set(xlabel='Recall', ylabel='Precision', title='Precision-Recall Curve')
    ax.legend(loc='lower left')
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return pr_auc

def save_calibration_plot(y_true, y_score, outpath, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=n_bins)
    brier = brier_score_loss(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6,6))
    ax.plot(prob_pred, prob_true, marker='o', label=f'Calibration (Brier={brier:.4f})')
    ax.plot([0,1],[0,1], linestyle='--', color='gray')
    ax.set(xlabel='Mean predicted probability', ylabel='Fraction of positives', title=f'Calibration (Brier={brier:.4f})')
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return brier

def save_confidence_histogram(y_score, outpath):
    fig, ax = plt.subplots(figsize=(6,4))
    ax.hist(y_score, bins=20)
    ax.set(xlabel='Predicted probability for class=Slang', ylabel='Count', title='Confidence Histogram')
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

# -------------------------
# main (run evaluation + save images)
# -------------------------
def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preds_csv = out_dir / "predictions_on_testset.csv"
    metrics, preds_df = evaluate_dataset(
        csv_path=args.csv,
        sentence_col=args.sentence_col,
        label_col=args.label_col,
        weights_path=args.weights,
        batch_size=args.batch_size,
        save_preds_path=str(preds_csv)
    )

    # ensure prob column exists
    if "Prob_Slang" not in preds_df.columns:
        raise RuntimeError("Preds DataFrame must include 'Prob_Slang' column (probability for class slang).")

    y_true = preds_df["TrueLabelInt"].values
    y_pred = preds_df["PredInt"].values
    y_score = preds_df["Prob_Slang"].values

    # recompute metrics (safe)
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', pos_label=1)
    metrics["precision_slang"] = float(p)
    metrics["recall_slang"] = float(r)
    metrics["f1_slang"] = float(f)
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()
    metrics["classification_report"] = classification_report(y_true, y_pred, target_names=["Not Slang (0)","Slang (1)"])
    metrics["n_samples"] = int(len(y_true))

    images = []
    cm_path = out_dir / "confusion_matrix.png"
    save_confusion_matrix(cm, ["Not Slang","Slang"], str(cm_path))
    images.append(str(cm_path))

    roc_path = out_dir / "roc_curve.png"
    try:
        metrics["roc_auc"] = save_roc_curve(y_true, y_score, str(roc_path))
        images.append(str(roc_path))
    except Exception as e:
        print("ROC failed:", e)

    pr_path = out_dir / "pr_curve.png"
    try:
        metrics["pr_auc"] = save_pr_curve(y_true, y_score, str(pr_path))
        images.append(str(pr_path))
    except Exception as e:
        print("PR curve failed:", e)

    calib_path = out_dir / "calibration.png"
    try:
        metrics["brier"] = save_calibration_plot(y_true, y_score, str(calib_path), n_bins=10)
        images.append(str(calib_path))
    except Exception as e:
        print("Calibration plot failed:", e)

    conf_hist_path = out_dir / "confidence_histogram.png"
    save_confidence_histogram(y_score, str(conf_hist_path))
    images.append(str(conf_hist_path))

    # save metrics and preds
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    preds_df.to_csv(out_dir / "predictions_on_testset.csv", index=False)

    print("Saved metrics to", out_dir / "metrics.json")
    print("Saved predictions to", out_dir / "predictions_on_testset.csv")
    for img in images:
        print("Saved image:", img)

# -------------
# CLI
# -------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default= "slang_nonslang_dataset_v6.csv", help="Dataset CSV path (Sentence, Slang)")
    parser.add_argument("--weights", default="weights/slang_model_weights.pth", help="Model weights path")
    parser.add_argument("--out_dir", default="metrices", help="Directory to save results and images")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--sentence_col", default="Sentence")
    parser.add_argument("--label_col", default="Slang")
    args = parser.parse_args()
    main(args)

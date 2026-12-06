from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
    cohen_kappa_score, roc_auc_score, average_precision_score, log_loss, confusion_matrix,
    precision_score, recall_score)
from sklearn.preprocessing import label_binarize


def classification_metrics(y, pred, proba=None, classes=None) -> dict:
    out = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "weighted_f1": f1_score(y, pred, average="weighted"),
        "mcc": matthews_corrcoef(y, pred),
        "kappa": cohen_kappa_score(y, pred),
    }
    if proba is not None and classes is not None:
        Y = label_binarize(y, classes=classes)
        out.update({
            "macro_roc_auc": roc_auc_score(Y, proba, average="macro", multi_class="ovr"),
            "macro_pr_auc": average_precision_score(Y, proba, average="macro"),
            "log_loss": log_loss(y, proba, labels=classes),
            "multiclass_brier": float(np.mean(np.sum((Y - proba) ** 2, axis=1))),
        })
    return out


def class_metrics(y, pred, classes) -> pd.DataFrame:
    cm = confusion_matrix(y, pred, labels=classes)
    rows = []
    for i, c in enumerate(classes):
        tp = cm[i, i]; fn = cm[i].sum() - tp; fp = cm[:, i].sum() - tp; tn = cm.sum() - tp - fn - fp
        rows.append({"class": c, "sensitivity": tp/(tp+fn) if tp+fn else np.nan,
            "specificity": tn/(tn+fp) if tn+fp else np.nan,
            "precision": tp/(tp+fp) if tp+fp else np.nan,
            "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,
            "false_negative_rate": fn/(tp+fn) if tp+fn else np.nan})
    return pd.DataFrame(rows)


def ordinal_metrics(y, pred, mapping=None) -> dict:
    mapping = mapping or {"Low": 0, "Moderate": 1, "High": 2}
    yt = pd.Series(y).map(mapping).to_numpy(); yp = pd.Series(pred).map(mapping).to_numpy()
    dist = np.abs(yt - yp)
    return {"mean_absolute_class_error": dist.mean(), "adjacent_error_rate": np.mean(dist == 1),
        "severe_error_rate": np.mean(dist == 2),
        "linear_weighted_kappa": cohen_kappa_score(yt, yp, weights="linear"),
        "quadratic_weighted_kappa": cohen_kappa_score(yt, yp, weights="quadratic")}

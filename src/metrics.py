"""Evaluation metrics matching Phase 1 and Phase 2 competition rules."""

import numpy as np
from sklearn.metrics import classification_report, f1_score

from src.config import LABELS, LABEL_TO_IDX


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute 9-class macro-averaged F1."""
    return float(f1_score(y_true, y_pred, labels=list(range(len(LABELS))), average="macro", zero_division=0))


def compute_eti_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute ETI-specific recall, FPR, precision, F1, and overall ETI prediction rate."""
    eti_idx = LABEL_TO_IDX["eti_candidate"]
    pos_true = y_true == eti_idx
    pos_pred = y_pred == eti_idx
    tp = int((pos_true & pos_pred).sum())
    fp = int((~pos_true & pos_pred).sum())
    fn = int((pos_true & ~pos_pred).sum())
    tn = int((~pos_true & ~pos_pred).sum())

    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    rate = float(pos_pred.mean())
    return {
        "eti_recall": recall,
        "eti_fpr": fpr,
        "eti_precision": precision,
        "eti_f1": f1,
        "eti_pred_rate": rate,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def format_report(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """Return full 9-class report."""
    return classification_report(
        y_true,
        y_pred,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        digits=4,
        zero_division=0,
    )

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, confusion_matrix
)
from typing import Dict

def evaluate_model(model: nn.Module, dataset: Dataset, batch_size: int = 64, device: str = "cpu") -> Dict:
    """
    Evaluates PyTorch model on a given dataset with comprehensive metrics:
      - Overall Accuracy, Balanced Accuracy
      - Macro-F1 (unweighted, treats minority equally) & Weighted-F1
      - Macro/Weighted Precision and Recall
      - Per-class metrics: Malignant/Benign Recall and Precision for binary healthcare
      - Full Confusion Matrix
    """
    model.eval()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data, targets in loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * len(targets)

            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    avg_loss = total_loss / len(dataset) if len(dataset) > 0 else 0.0

    acc = float(accuracy_score(all_targets, all_preds))
    bal_acc = float(balanced_accuracy_score(all_targets, all_preds))
    prec_weighted = float(precision_score(all_targets, all_preds, average='weighted', zero_division=0))
    rec_weighted = float(recall_score(all_targets, all_preds, average='weighted', zero_division=0))
    f1_weighted = float(f1_score(all_targets, all_preds, average='weighted', zero_division=0))
    
    prec_macro = float(precision_score(all_targets, all_preds, average='macro', zero_division=0))
    rec_macro = float(recall_score(all_targets, all_preds, average='macro', zero_division=0))
    macro_f1 = float(f1_score(all_targets, all_preds, average='macro', zero_division=0))
    
    cm = confusion_matrix(all_targets, all_preds)

    res = {
        "loss": float(avg_loss),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision": prec_weighted,
        "recall": rec_weighted,
        "f1": f1_weighted,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "macro_f1": macro_f1,
        "confusion_matrix": cm.tolist()
    }

    # Binary diagnostics breakdown (Healthcare: 0: Malignant, 1: Benign)
    unique_classes = np.unique(all_targets)
    if len(unique_classes) == 2 and 0 in unique_classes and 1 in unique_classes:
        cm_arr = np.array(cm)
        tn, fp, fn, tp = cm_arr.ravel()
        # Class 0: Malignant
        mal_rec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        mal_prec = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
        # Class 1: Benign
        ben_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        ben_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

        res["malignant_recall"] = mal_rec
        res["malignant_precision"] = mal_prec
        res["benign_recall"] = ben_rec
        res["benign_precision"] = ben_prec

    # Multi-class breakdown (CIFAR-10)
    elif len(unique_classes) > 2:
        per_class_acc = []
        for c in range(len(cm)):
            c_total = sum(cm[c])
            c_acc = cm[c][c] / c_total if c_total > 0 else 0.0
            per_class_acc.append(float(c_acc))
        res["per_class_accuracy"] = per_class_acc

    return res

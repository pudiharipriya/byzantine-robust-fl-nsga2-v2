import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class HealthcareTabularDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def load_healthcare_data(test_size: float = 0.2, val_size: float = 0.1, random_state: int = 42):
    """
    Loads Breast Cancer Wisconsin Diagnostic dataset.
    569 samples, 30 features, 2 classes.
    Checks missing values, duplicates, applies stratified train/val/test split.
    Scales features with StandardScaler fitted ONLY on training data.
    """
    raw = load_breast_cancer()
    X = raw.data
    y = raw.target  # 0: malignant, 1: benign
    feature_names = raw.feature_names
    target_names = raw.target_names

    # Check missing values & duplicates
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    missing_count = df.isnull().sum().sum()
    duplicate_count = df.duplicated().sum()
    
    # Stratified Train/Temp split
    # For instance: 70% Train, 10% Val, 20% Test
    val_test_ratio = test_size + val_size
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=val_test_ratio, random_state=random_state, stratify=y
    )
    
    # Split temp into val and test
    relative_test_ratio = test_size / val_test_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test_ratio, random_state=random_state, stratify=y_temp
    )

    # Scaling fitted strictly on training data to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    train_dataset = HealthcareTabularDataset(X_train_scaled, y_train)
    val_dataset = HealthcareTabularDataset(X_val_scaled, y_val)
    test_dataset = HealthcareTabularDataset(X_test_scaled, y_test)

    metadata = {
        "num_samples": len(X),
        "num_features": X.shape[1],
        "num_classes": len(np.unique(y)),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "missing_count": int(missing_count),
        "duplicate_count": int(duplicate_count),
        "class_distribution": {str(k): int(v) for k, v in zip(target_names, np.bincount(y))}
    }

    return train_dataset, val_dataset, test_dataset, metadata

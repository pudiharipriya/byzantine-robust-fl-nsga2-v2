import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, Subset
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]
CLASS_TO_IDX = {cls_name: i for i, cls_name in enumerate(CIFAR10_CLASSES)}

class CIFAR10FolderDataset(Dataset):
    def __init__(self, img_dir: str, labels_csv: str, transform=None, limit_samples: int = None):
        self.img_dir = img_dir
        self.transform = transform
        
        df = pd.read_csv(labels_csv)
        if limit_samples is not None and limit_samples < len(df):
            df = df.iloc[:limit_samples].copy()
            
        self.image_ids = df['id'].values
        self.labels = [CLASS_TO_IDX[lbl] for lbl in df['label'].values]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        label = self.labels[idx]
        
        img_path = os.path.join(self.img_dir, f"{img_id}.png")
        if not os.path.exists(img_path):
            # Fallback path if stored without train/ prefix
            img_path = os.path.join(self.img_dir, "train", f"{img_id}.png")
            
        with Image.open(img_path) as img:
            img = img.convert('RGB')
            if self.transform:
                img = self.transform(img)
                
        return img, label

def load_cifar10_data(data_dir: str, test_size: float = 0.2, val_size: float = 0.1, random_state: int = 42, max_samples: int = None):
    """
    Loads CIFAR-10 from existing unpacked data directory.
    Standard CIFAR normalization: mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616).
    Applies stratified train/val/test split.
    """
    labels_csv = os.path.join(data_dir, "trainLabels.csv")
    img_dir = os.path.join(data_dir, "train")
    if not os.path.exists(img_dir):
        img_dir = data_dir

    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    transform_eval = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    base_dataset = CIFAR10FolderDataset(img_dir=img_dir, labels_csv=labels_csv, transform=transform_train, limit_samples=max_samples)
    base_eval_dataset = CIFAR10FolderDataset(img_dir=img_dir, labels_csv=labels_csv, transform=transform_eval, limit_samples=max_samples)
    
    indices = np.arange(len(base_dataset))
    labels = np.array(base_dataset.labels)

    val_test_ratio = test_size + val_size
    # Stratified split for train / temp
    unique_classes, counts = np.unique(labels, return_counts=True)
    can_stratify_train = len(unique_classes) == 10 and np.min(counts) >= 4

    if can_stratify_train:
        train_idx, temp_idx = train_test_split(
            indices, test_size=val_test_ratio, random_state=random_state, stratify=labels
        )
    else:
        train_idx, temp_idx = train_test_split(
            indices, test_size=val_test_ratio, random_state=random_state
        )

    # Split temp into val and test
    rel_test = test_size / val_test_ratio
    temp_labels = labels[temp_idx]
    unique_temp, temp_counts = np.unique(temp_labels, return_counts=True)
    can_stratify_temp = len(unique_temp) >= 2 and np.min(temp_counts) >= 2

    if can_stratify_temp:
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=rel_test, random_state=random_state, stratify=temp_labels
        )
    else:
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=rel_test, random_state=random_state
        )

    train_dataset = Subset(base_dataset, train_idx)
    val_dataset = Subset(base_eval_dataset, val_idx)
    test_dataset = Subset(base_eval_dataset, test_idx)

    metadata = {
        "num_samples": len(base_dataset),
        "train_samples": len(train_idx),
        "val_samples": len(val_idx),
        "test_samples": len(test_idx),
        "num_classes": 10,
        "classes": CIFAR10_CLASSES
    }

    return train_dataset, val_dataset, test_dataset, metadata

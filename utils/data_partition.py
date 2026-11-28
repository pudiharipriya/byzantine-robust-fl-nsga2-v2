import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from typing import List, Dict

def partition_data_iid(dataset: Dataset, num_clients: int, random_seed: int = 42) -> List[Subset]:
    """
    Partitions dataset equally and uniformly among clients (IID).
    Guarantees no overlapping or duplicate sample assignments.
    """
    np.random.seed(random_seed)
    num_samples = len(dataset)
    indices = np.random.permutation(num_samples)
    
    split_size = num_samples // num_clients
    client_subsets = []
    
    for i in range(num_clients):
        start_idx = i * split_size
        end_idx = (i + 1) * split_size if i != num_clients - 1 else num_samples
        client_indices = indices[start_idx:end_idx]
        client_subsets.append(Subset(dataset, client_indices))
        
    return client_subsets

def partition_data_dirichlet(dataset: Dataset, num_clients: int, alpha: float = 0.5, random_seed: int = 42) -> List[Subset]:
    """
    Partitions dataset using Dirichlet distribution to generate realistic Non-IID client heterogeneity.
    Guarantees each client receives at least 1 sample per class when class count >= num_clients,
    preventing total class starvation while preserving severe non-IID variance.
    No duplicate assignments.
    """
    np.random.seed(random_seed)
    
    # Extract labels from dataset
    if hasattr(dataset, 'y'):
        labels = dataset.y.numpy() if isinstance(dataset.y, torch.Tensor) else np.array(dataset.y)
    elif hasattr(dataset, 'dataset') and hasattr(dataset, 'indices'):
        underlying = dataset.dataset
        if hasattr(underlying, 'labels'):
            labels = np.array([underlying.labels[i] for i in dataset.indices])
        elif hasattr(underlying, 'y'):
            labels = np.array([underlying.y[i] for i in dataset.indices])
        else:
            labels = np.array([dataset[i][1] for i in range(len(dataset))])
    else:
        labels = np.array([dataset[i][1] for i in range(len(dataset))])
        
    num_classes = len(np.unique(labels))
    client_indices = [[] for _ in range(num_clients)]
    
    for c in range(num_classes):
        class_indices = np.where(labels == c)[0]
        np.random.shuffle(class_indices)
        
        # Ensure minimum 1 sample per client if available
        if len(class_indices) >= num_clients:
            for cid in range(num_clients):
                client_indices[cid].append(class_indices[cid])
            remaining_indices = class_indices[num_clients:]
        else:
            remaining_indices = class_indices
            
        if len(remaining_indices) > 0:
            # Dirichlet proportions over clients
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            proportions = proportions / proportions.sum()
            split_points = (np.cumsum(proportions) * len(remaining_indices)).astype(int)[:-1]
            splits = np.split(remaining_indices, split_points)
            
            for client_id in range(num_clients):
                client_indices[client_id].extend(splits[client_id])
            
    client_subsets = []
    for client_id in range(num_clients):
        if hasattr(dataset, 'indices'):
            actual_indices = [dataset.indices[i] for i in client_indices[client_id]]
            client_subsets.append(Subset(dataset.dataset, actual_indices))
        else:
            client_subsets.append(Subset(dataset, client_indices[client_id]))
            
    return client_subsets

def get_client_distributions(client_subsets: List[Subset]) -> List[Dict]:
    """Reports sample count and class breakdown for every client."""
    reports = []
    for cid, subset in enumerate(client_subsets):
        class_counts = {}
        for idx in range(len(subset)):
            _, label = subset[idx]
            label_val = int(label)
            class_counts[label_val] = class_counts.get(label_val, 0) + 1
        reports.append({
            "client_id": cid,
            "total_samples": len(subset),
            "class_distribution": class_counts
        })
    return reports

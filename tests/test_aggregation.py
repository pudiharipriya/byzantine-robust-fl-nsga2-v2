import pytest
import torch
from aggregation.fedavg import aggregate_fedavg
from aggregation.median import aggregate_median
from aggregation.trimmed_mean import aggregate_trimmed_mean
from aggregation.krum import aggregate_krum, compute_krum_scores

def test_aggregation_algorithms_mathematics():
    # Synthetic vectors for 4 clients: 3 honest (around 1.0), 1 Byzantine (100.0)
    d1 = torch.tensor([1.0, 1.0, 1.0])
    d2 = torch.tensor([1.1, 0.9, 1.0])
    d3 = torch.tensor([0.9, 1.1, 1.0])
    d_byz = torch.tensor([100.0, -100.0, 50.0])
    
    deltas = [d1, d2, d3, d_byz]
    counts = [10, 10, 10, 10]
    
    # 1. FedAvg is heavily influenced by the outlier
    fedavg_res = aggregate_fedavg(deltas, counts)
    assert fedavg_res[0].item() > 20.0  # Poisoned
    
    # 2. Median rejects the outlier coordinate-wise
    median_res = aggregate_median(deltas)
    assert 0.8 <= median_res[0].item() <= 1.2
    
    # 3. Trimmed Mean (10 clients: 7 honest around 1.0, 3 byzantine at 100.0)
    ten_deltas = [torch.tensor([1.0 + 0.05 * i]) for i in range(7)] + [torch.tensor([100.0]) for _ in range(3)]
    trim_res = aggregate_trimmed_mean(ten_deltas, trim_ratio=0.3)
    assert trim_res.item() < 2.0  # Outliers trimmed away
    
    # 4. Krum selects an honest update
    krum_res = aggregate_krum(ten_deltas, f=3)
    assert krum_res.item() < 2.0

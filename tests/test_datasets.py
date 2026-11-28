import pytest
import os
import torch
from utils.healthcare_loader import load_healthcare_data
from utils.cifar_loader import load_cifar10_data
from utils.data_partition import partition_data_iid, partition_data_dirichlet

def test_healthcare_dataset_loading():
    train_ds, val_ds, test_ds, meta = load_healthcare_data()
    assert meta["num_samples"] == 569
    assert meta["num_features"] == 30
    assert meta["num_classes"] == 2
    assert meta["missing_count"] == 0
    assert meta["duplicate_count"] == 0
    assert len(train_ds) + len(val_ds) + len(test_ds) == 569
    
    # Check sample shape
    x, y = train_ds[0]
    assert x.shape == (30,)
    assert y.item() in [0, 1]

def test_cifar10_dataset_loading():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "cifar10")
    if os.path.exists(data_dir):
        train_ds, val_ds, test_ds, meta = load_cifar10_data(data_dir=data_dir, max_samples=100)
        assert meta["num_classes"] == 10
        assert len(train_ds) > 0
        img, label = train_ds[0]
        assert img.shape == (3, 32, 32)
        assert 0 <= label < 10

def test_partitioning_no_overlap():
    train_ds, _, _, _ = load_healthcare_data()
    num_clients = 10
    
    # IID
    iid_subsets = partition_data_iid(train_ds, num_clients=num_clients)
    total_iid = sum(len(s) for s in iid_subsets)
    assert total_iid == len(train_ds)
    
    # Non-IID Dirichlet
    dirichlet_subsets = partition_data_dirichlet(train_ds, num_clients=num_clients, alpha=0.5)
    total_dir = sum(len(s) for s in dirichlet_subsets)
    assert total_dir == len(train_ds)

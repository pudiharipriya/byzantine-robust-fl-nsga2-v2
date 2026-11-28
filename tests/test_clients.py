import pytest
import torch
from utils.healthcare_loader import load_healthcare_data
from utils.data_partition import partition_data_iid
from models.healthcare_mlp import HealthcareMLP
from clients.client import FederatedClient

def test_federated_clients_creation_and_training():
    train_ds, _, _, _ = load_healthcare_data()
    num_clients = 10
    byz_ids = [7, 8, 9]
    subsets = partition_data_iid(train_ds, num_clients=num_clients)
    
    clients = [
        FederatedClient(cid, subsets[cid], HealthcareMLP, is_byzantine=(cid in byz_ids))
        for cid in range(num_clients)
    ]
    
    assert len(clients) == 10
    honest_count = sum(1 for c in clients if not c.is_byzantine)
    byz_count = sum(1 for c in clients if c.is_byzantine)
    assert honest_count == 7
    assert byz_count == 3
    
    # Test local training
    global_model = HealthcareMLP()
    initial_params = global_model.get_flat_params()
    delta, count = clients[0].train_local(initial_params, epochs=1, lr=0.01, batch_size=16)
    
    assert delta.shape == initial_params.shape
    assert count == len(subsets[0])
    assert torch.norm(delta).item() > 0.0

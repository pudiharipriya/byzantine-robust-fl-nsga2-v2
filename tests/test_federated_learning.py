import pytest
import torch
from utils.healthcare_loader import load_healthcare_data
from utils.data_partition import partition_data_iid
from models.healthcare_mlp import HealthcareMLP
from clients.client import FederatedClient
from server.server import FederatedServer
from attacks.byzantine_attacks import ByzantineAttackManager

def test_federated_learning_end_to_end_round():
    train_ds, val_ds, test_ds, _ = load_healthcare_data()
    subsets = partition_data_iid(train_ds, num_clients=10)
    byz_ids = [7, 8, 9]
    
    attack_mgr = ByzantineAttackManager(byz_ids, attack_strategy="sign_flipping", strength=2.0)
    clients = [
        FederatedClient(cid, subsets[cid], HealthcareMLP, is_byzantine=(cid in byz_ids))
        for cid in range(10)
    ]
    
    server = FederatedServer(
        global_model=HealthcareMLP(),
        val_dataset=val_ds,
        test_dataset=test_ds,
        attack_manager=attack_mgr,
        aggregation_algorithm="krum"
    )
    
    # Run 1 communication round
    round_res = server.run_round(1, clients, epochs=1, lr=0.01, batch_size=32)
    
    assert round_res["round"] == 1
    assert "accuracy" in round_res["metrics"]
    assert "f1" in round_res["metrics"]
    assert round_res["duration"] > 0
    assert round_res["bytes"] > 0
    
    test_metrics = server.evaluate_test()
    assert 0.0 <= test_metrics["accuracy"] <= 1.0
    assert 0.0 <= test_metrics["f1"] <= 1.0

import os
import json
import torch
from typing import Dict, List, Optional
from clients.client import FederatedClient
from server.server import FederatedServer
from attacks.byzantine_attacks import ByzantineAttackManager
from utils.evaluation import evaluate_model
from utils.visualization import (
    plot_algorithm_comparison,
    plot_honest_vs_byzantine,
    plot_attack_strategy_comparison,
    plot_precision_recall_f1
)

def run_baseline_comparison(
    client_subsets: List,
    val_dataset,
    test_dataset,
    model_cls,
    rounds: int = 30,
    lr: float = 0.001,
    epochs: int = 2,
    batch_size: int = 32,
    byzantine_client_ids: List[int] = [7, 8, 9],
    attack_strategy: str = "sign_flipping",
    attack_strength: float = 2.0,
    class_weights: Optional[torch.Tensor] = None,
    save_dir: str = "results",
    device: str = "cpu"
) -> Dict:
    """
    Runs comprehensive baseline experiments:
      1. Honest vs Byzantine training
      2. 4 Aggregation algorithms under attack (FedAvg, Median, Trimmed Mean, Krum)
      3. Multiple attack strategies (Sign-flipping, Noise, Manipulation)
    """
    algorithms = ["fedavg", "median", "trimmed_mean", "krum"]
    results = {}
    test_metrics = {}

    print(f"\n[Baseline Evaluation] Running 4 Aggregation Algorithms over {rounds} Rounds...")
    
    for alg in algorithms:
        print(f"  --> Simulating {alg.upper()} under {attack_strategy.upper()} attack...")
        attack_mgr = ByzantineAttackManager(byzantine_client_ids, attack_strategy=attack_strategy, strength=attack_strength)
        
        fed_clients = [
            FederatedClient(cid, subset, model_cls, is_byzantine=(cid in byzantine_client_ids), class_weights=class_weights)
            for cid, subset in enumerate(client_subsets)
        ]
        
        server = FederatedServer(
            global_model=model_cls(),
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            attack_manager=attack_mgr,
            aggregation_algorithm=alg,
            device=device
        )
        
        for r in range(1, rounds + 1):
            server.run_round(r, fed_clients, epochs=epochs, lr=lr, batch_size=batch_size)
            
        results[alg] = server.history
        test_metrics[alg] = server.evaluate_test()
        print(f"      {alg.upper()} Test Accuracy: {test_metrics[alg]['accuracy']:.4f}, Macro-F1: {test_metrics[alg]['macro_f1']:.4f}")
        if "malignant_recall" in test_metrics[alg]:
            print(f"      {alg.upper()} Malignant Recall: {test_metrics[alg]['malignant_recall']:.4f}, Benign Recall: {test_metrics[alg]['benign_recall']:.4f}")

    # Honest FedAvg Run for direct comparison
    print("  --> Simulating Honest FedAvg (0% Attackers)...")
    fed_clients_honest = [
        FederatedClient(cid, subset, model_cls, is_byzantine=False, class_weights=class_weights)
        for cid, subset in enumerate(client_subsets)
    ]
    server_honest = FederatedServer(
        global_model=model_cls(),
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        attack_manager=None,
        aggregation_algorithm="fedavg",
        device=device
    )
    for r in range(1, rounds + 1):
        server_honest.run_round(r, fed_clients_honest, epochs=epochs, lr=lr, batch_size=batch_size)
    honest_fedavg_history = server_honest.history
    honest_test_metrics = server_honest.evaluate_test()
    print(f"      Honest FedAvg Test Accuracy: {honest_test_metrics['accuracy']:.4f}, Macro-F1: {honest_test_metrics['macro_f1']:.4f}")

    # Attack Strategy Comparison with FedAvg
    attack_strategies = ["none", "sign_flipping", "noise", "manipulation"]
    attack_results = {}
    print("\n[Attack Strategy Evaluation] Comparing sign-flipping, noise, manipulation...")
    for atk in attack_strategies:
        attack_mgr = ByzantineAttackManager(byzantine_client_ids, attack_strategy=atk, strength=attack_strength) if atk != "none" else None
        fed_clients = [
            FederatedClient(cid, subset, model_cls, is_byzantine=(cid in byzantine_client_ids and atk != "none"), class_weights=class_weights)
            for cid, subset in enumerate(client_subsets)
        ]
        server = FederatedServer(
            global_model=model_cls(),
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            attack_manager=attack_mgr,
            aggregation_algorithm="fedavg",
            device=device
        )
        for r in range(1, rounds + 1):
            server.run_round(r, fed_clients, epochs=epochs, lr=lr, batch_size=batch_size)
        attack_results[atk] = server.history

    return {
        "algorithm_histories": results,
        "test_metrics": test_metrics,
        "honest_history": honest_fedavg_history,
        "honest_test": honest_test_metrics,
        "attack_comparison_histories": attack_results
    }

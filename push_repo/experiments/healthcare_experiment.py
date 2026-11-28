import os
import copy
import json
import torch
import numpy as np

from config import get_default_config
from utils.reproducibility import set_seed
from utils.healthcare_loader import load_healthcare_data
from utils.data_partition import partition_data_iid, partition_data_dirichlet, get_client_distributions
from models.healthcare_mlp import HealthcareMLP
from clients.client import FederatedClient
from server.server import FederatedServer
from attacks.byzantine_attacks import ByzantineAttackManager
from experiments.baseline_experiment import run_baseline_comparison
from experiments.nsga2_experiment import run_nsga2_experiment_pipeline
from utils.visualization import (
    plot_accuracy_and_loss_curves,
    plot_algorithm_comparison,
    plot_honest_vs_byzantine,
    plot_iid_vs_non_iid,
    plot_attack_strategy_comparison,
    plot_precision_recall_f1,
    plot_confusion_matrix_heatmap,
    plot_baseline_vs_nsga2,
    plot_communication_overhead_and_robustness
)

def run_healthcare_pipeline(quick_mode: bool = False):
    """
    Complete Healthcare Pipeline:
      - Breast Cancer Wisconsin Diagnostic dataset (569 samples, 30 features, 2 classes)
      - Healthcare MLP with LayerNorm & Dropout
      - Balanced class weights to eliminate majority-class bias
      - 10 Hospital Clients (7 honest, 3 Byzantine attackers)
      - 30 Communication Rounds
      - Experiments 1 through 6
      - Exports all 12 graphs, metrics JSON, checkpoints, NSGA-II results.
    """
    cfg = get_default_config("healthcare")
    set_seed(cfg.random_seed)
    
    rounds = 15 if quick_mode else cfg.communication_rounds
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=======================================================")
    print(f"  APPLICATION 1: HEALTHCARE MULTI-CENTER DIAGNOSTIC   ")
    print(f"=======================================================")
    print(f"Device: {device} | Clients: {cfg.num_clients} (Honest: {cfg.num_honest_clients}, Byz: {cfg.num_byzantine_clients})")
    print(f"Rounds: {rounds} | Distribution: {cfg.distribution.upper()}")

    # 1. Load Healthcare Dataset
    train_ds, val_ds, test_ds, meta = load_healthcare_data(random_state=cfg.random_seed)
    print(f"Dataset Loaded: {meta['num_samples']} samples, {meta['num_features']} features.")
    print(f"Missing: {meta['missing_count']}, Duplicates: {meta['duplicate_count']}")
    print(f"Train: {meta['train_samples']}, Val: {meta['val_samples']}, Test: {meta['test_samples']}")

    # Compute balanced class weights for benign/malignant
    # Malignant (0): 212, Benign (1): 357
    class_weights = torch.tensor([569.0 / (2.0 * 212.0), 569.0 / (2.0 * 357.0)], dtype=torch.float32)
    print(f"Class Weights (Malignant/Benign): {class_weights.tolist()}")

    # 2. Partitioning: Non-IID Dirichlet & IID
    non_iid_subsets = partition_data_dirichlet(train_ds, num_clients=cfg.num_clients, alpha=cfg.dirichlet_alpha, random_seed=cfg.random_seed)
    iid_subsets = partition_data_iid(train_ds, num_clients=cfg.num_clients, random_seed=cfg.random_seed)
    
    client_dist = get_client_distributions(non_iid_subsets)
    print("Hospital Client Partitions (Non-IID Dirichlet α=0.5):")
    for d in client_dist:
        print(f"  Client {d['client_id']}: {d['total_samples']} samples, classes: {d['class_distribution']}")

    # 3. Baseline & Attack Comparisons
    baseline_res = run_baseline_comparison(
        client_subsets=non_iid_subsets,
        val_dataset=val_ds,
        test_dataset=test_ds,
        model_cls=HealthcareMLP,
        rounds=rounds,
        lr=cfg.learning_rate,
        epochs=cfg.local_epochs,
        batch_size=cfg.batch_size,
        byzantine_client_ids=cfg.byzantine_client_ids,
        attack_strategy=cfg.attack_strategy,
        attack_strength=cfg.attack_strength,
        class_weights=class_weights,
        device=device
    )

    # 4. IID vs Non-IID Evaluation with Krum
    print("\n[IID vs Non-IID Evaluation] Comparing data partitioning behavior...")
    attack_mgr = ByzantineAttackManager(cfg.byzantine_client_ids, attack_strategy=cfg.attack_strategy, strength=cfg.attack_strength)
    
    # IID Run
    fed_clients_iid = [FederatedClient(cid, subset, HealthcareMLP, is_byzantine=(cid in cfg.byzantine_client_ids), class_weights=class_weights) for cid, subset in enumerate(iid_subsets)]
    server_iid = FederatedServer(HealthcareMLP(), val_ds, test_ds, attack_mgr, aggregation_algorithm="krum", device=device)
    for r in range(1, rounds + 1):
        server_iid.run_round(r, fed_clients_iid, epochs=cfg.local_epochs, lr=cfg.learning_rate, batch_size=cfg.batch_size)
    iid_acc = server_iid.history["val_accuracy"]
    non_iid_acc = baseline_res["algorithm_histories"]["krum"]["val_accuracy"]

    # 5. NSGA-II Optimization
    nsga2_pop = 10 if quick_mode else cfg.nsga2_pop_size
    nsga2_gen = 4 if quick_mode else cfg.nsga2_n_gen
    nsga2_res = run_nsga2_experiment_pipeline(
        client_subsets=non_iid_subsets,
        val_dataset=val_ds,
        model_cls=HealthcareMLP,
        pop_size=nsga2_pop,
        n_gen=nsga2_gen,
        eval_rounds=5,
        num_byzantine=cfg.num_byzantine_clients,
        attack_strategy=cfg.attack_strategy,
        attack_strength=cfg.attack_strength,
        class_weights=class_weights,
        is_cifar=False,
        save_dir=cfg.results_dir_healthcare,
        device=device,
        prefix="healthcare"
    )

    # 6. Final Model Training using NSGA-II Best Solution
    best_cfg = nsga2_res["best_config"]
    opt_agg = best_cfg["aggregation"] if best_cfg else "median"
    opt_lr = best_cfg["learning_rate"] if best_cfg else 0.005
    opt_epochs = best_cfg["local_epochs"] if best_cfg else 2
    opt_clip = best_cfg["clip_norm"] if best_cfg else 5.0
    opt_trim = best_cfg["trimmed_ratio"] if best_cfg else 0.3

    print(f"\n[Final Model Training] Training NSGA-II Compromise Solution ({opt_agg.upper()}) for {rounds} Rounds...")
    attack_mgr_final = ByzantineAttackManager(cfg.byzantine_client_ids, attack_strategy=cfg.attack_strategy, strength=cfg.attack_strength)
    fed_clients_opt = [FederatedClient(cid, subset, HealthcareMLP, is_byzantine=(cid in cfg.byzantine_client_ids), class_weights=class_weights) for cid, subset in enumerate(non_iid_subsets)]
    server_opt = FederatedServer(
        global_model=HealthcareMLP(),
        val_dataset=val_ds,
        test_dataset=test_ds,
        attack_manager=attack_mgr_final,
        aggregation_algorithm=opt_agg,
        trimmed_mean_ratio=opt_trim,
        device=device
    )
    for r in range(1, rounds + 1):
        server_opt.run_round(r, fed_clients_opt, epochs=opt_epochs, lr=opt_lr, batch_size=cfg.batch_size, clip_norm=opt_clip)

    opt_test_metrics = server_opt.evaluate_test()
    print(f"Final Test Evaluation: Accuracy={opt_test_metrics['accuracy']:.4f}, Macro-F1={opt_test_metrics['macro_f1']:.4f}")
    if "malignant_recall" in opt_test_metrics:
        print(f"  --> Malignant Recall (Sensitivity): {opt_test_metrics['malignant_recall']:.4f}")
        print(f"  --> Benign Recall (Specificity):    {opt_test_metrics['benign_recall']:.4f}")

    # 7. Save Checkpoint
    ckpt_dir = os.path.join(cfg.results_dir_healthcare, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "healthcare_best_model.pt")
    torch.save(server_opt.global_model.state_dict(), ckpt_path)
    print(f"Model Checkpoint saved to: {ckpt_path}")

    # 8. Export All 12 Graphs
    graphs_dir = os.path.join(cfg.results_dir_healthcare, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)

    # Graph 1 & 2
    plot_accuracy_and_loss_curves(server_opt.history, graphs_dir, prefix="healthcare")
    # Graph 3
    plot_algorithm_comparison(baseline_res["algorithm_histories"], graphs_dir, prefix="healthcare")
    # Graph 4
    plot_honest_vs_byzantine(baseline_res["honest_history"], baseline_res["algorithm_histories"]["fedavg"], graphs_dir, prefix="healthcare")
    # Graph 5
    plot_iid_vs_non_iid(iid_acc, non_iid_acc, graphs_dir, prefix="healthcare")
    # Graph 6
    plot_attack_strategy_comparison(baseline_res["attack_comparison_histories"], graphs_dir, prefix="healthcare")
    # Graph 7
    all_metrics = copy.deepcopy(baseline_res["test_metrics"])
    all_metrics["nsga2_opt"] = opt_test_metrics
    plot_precision_recall_f1(all_metrics, graphs_dir, prefix="healthcare")
    # Graph 8
    plot_confusion_matrix_heatmap(opt_test_metrics["confusion_matrix"], ["Malignant", "Benign"], graphs_dir, prefix="healthcare")
    # Graph 10
    plot_baseline_vs_nsga2(
        baseline_f1=baseline_res["test_metrics"]["fedavg"]["f1"],
        optimized_f1=opt_test_metrics["f1"],
        baseline_deg=max(0.0, baseline_res["honest_test"]["f1"] - baseline_res["test_metrics"]["fedavg"]["f1"]),
        optimized_deg=max(0.0, baseline_res["honest_test"]["f1"] - opt_test_metrics["f1"]),
        save_dir=graphs_dir,
        prefix="healthcare"
    )
    # Graph 11 & 12
    comm_bytes = {
        "fedavg": sum(baseline_res["algorithm_histories"]["fedavg"]["transmitted_bytes"]),
        "median": sum(baseline_res["algorithm_histories"]["median"]["transmitted_bytes"]),
        "trimmed_mean": sum(baseline_res["algorithm_histories"]["trimmed_mean"]["transmitted_bytes"]),
        "krum": sum(baseline_res["algorithm_histories"]["krum"]["transmitted_bytes"]),
        "nsga2_opt": sum(server_opt.history["transmitted_bytes"])
    }
    rob_scores = {
        "fedavg": baseline_res["test_metrics"]["fedavg"]["f1"],
        "median": baseline_res["test_metrics"]["median"]["f1"],
        "trimmed_mean": baseline_res["test_metrics"]["trimmed_mean"]["f1"],
        "krum": baseline_res["test_metrics"]["krum"]["f1"],
        "nsga2_opt": opt_test_metrics["f1"]
    }
    plot_communication_overhead_and_robustness(comm_bytes, rob_scores, graphs_dir, prefix="healthcare")

    # 9. Save Metrics JSON
    metrics_dir = os.path.join(cfg.results_dir_healthcare, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    with open(os.path.join(metrics_dir, "healthcare_experiment_results.json"), "w") as f:
        json.dump({
            "metadata": meta,
            "baseline_test_metrics": baseline_res["test_metrics"],
            "honest_test_metrics": baseline_res["honest_test"],
            "nsga2_optimized_test_metrics": opt_test_metrics,
            "best_nsga2_config": best_cfg,
            "communication_bytes": comm_bytes
        }, f, indent=4)
        
    print(f"Healthcare Pipeline Completed Successfully! Graphs saved to: {graphs_dir}")
    return opt_test_metrics

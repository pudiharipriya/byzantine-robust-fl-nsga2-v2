import os
import json
import torch
from typing import Dict, List, Optional
from nsga2.optimizer import run_nsga2_optimization
from nsga2.pareto_visualization import save_pareto_front_visualization

def run_nsga2_experiment_pipeline(
    client_subsets: List,
    val_dataset,
    model_cls,
    pop_size: int = 12,
    n_gen: int = 5,
    eval_rounds: int = 5,
    num_byzantine: int = 3,
    attack_strategy: str = "sign_flipping",
    attack_strength: float = 2.0,
    class_weights: Optional[torch.Tensor] = None,
    is_cifar: bool = False,
    save_dir: str = "results",
    device: str = "cpu",
    prefix: str = "healthcare"
) -> Dict:
    """Executes NSGA-II Multi-Objective Optimization pipeline and exports results."""
    print(f"\n[NSGA-II Optimization] Optimizing FL Hyperparameters (Pop={pop_size}, Gen={n_gen})...")
    nsga2_res = run_nsga2_optimization(
        client_subsets=client_subsets,
        val_dataset=val_dataset,
        model_cls=model_cls,
        pop_size=pop_size,
        n_gen=n_gen,
        eval_rounds=eval_rounds,
        num_byzantine=num_byzantine,
        attack_strategy=attack_strategy,
        attack_strength=attack_strength,
        class_weights=class_weights,
        is_cifar=is_cifar,
        device=device
    )

    pareto_sols = nsga2_res["pareto_solutions"]
    best_config = nsga2_res["best_config"]
    F = nsga2_res["F"]

    print(f"  --> Extracted {len(pareto_sols)} Pareto-optimal solutions.")
    if best_config:
        print(f"  --> Recommended Compromise Configuration (TOPSIS Selected):")
        print(f"      Aggregation: {best_config['aggregation'].upper()}")
        print(f"      Learning Rate: {best_config['learning_rate']:.5f}")
        print(f"      Local Epochs: {best_config['local_epochs']}")
        print(f"      Clip Norm: {best_config['clip_norm']:.2f}")
        print(f"      Trim Ratio: {best_config['trimmed_ratio']:.2f}")
        print(f"      Val Macro-F1 under attack: {best_config.get('val_macro_f1_under_attack', 0.0):.4f}")
        print(f"      Degradation: {best_config['performance_degradation']:.4f}")

    # Save visualization
    graphs_dir = os.path.join(save_dir, "graphs") if "graphs" not in save_dir else save_dir
    save_pareto_front_visualization(F, graphs_dir, prefix=prefix)

    # Save JSON log
    nsga2_dir = os.path.join(save_dir, "nsga2")
    os.makedirs(nsga2_dir, exist_ok=True)
    with open(os.path.join(nsga2_dir, f"{prefix}_pareto_solutions.json"), "w") as f:
        json.dump({
            "num_pareto_solutions": len(pareto_sols),
            "best_config": best_config,
            "all_pareto_solutions": pareto_sols
        }, f, indent=4)

    # Save TOPSIS selection details
    topsis_details = nsga2_res.get("topsis_details", {})
    with open(os.path.join(nsga2_dir, f"{prefix}_topsis_selection.json"), "w") as f:
        json.dump(topsis_details, f, indent=4)

    return nsga2_res

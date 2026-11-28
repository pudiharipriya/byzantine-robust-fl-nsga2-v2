import os
import copy
import json
import numpy as np
import torch
from typing import Dict, List, Tuple
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from clients.client import FederatedClient
from server.server import FederatedServer
from attacks.byzantine_attacks import ByzantineAttackManager
from nsga2.objectives import compute_objectives
from nsga2.constraints import validate_candidate_constraints

AGG_MAP = {0: "fedavg", 1: "median", 2: "trimmed_mean", 3: "krum"}

class FederatedFLProblem(ElementwiseProblem):
    """
    Multi-Objective Problem Formulation for NSGA-II:
      Decision Variables (5 continuous/discrete mapped variables):
        x[0]: Aggregation algorithm (0: fedavg, 1: median, 2: trimmed_mean, 3: krum)
        x[1]: Learning rate
        x[2]: Local training epochs (1 to 3)
        x[3]: Clipping norm threshold
        x[4]: Trimmed mean ratio (0.1 to 0.35)
      
      Objectives (3 conflicting objectives to minimize):
        F[0]: -Validation Macro-F1 under Byzantine attack (Maximize Macro-F1)
        F[1]: Performance degradation (Macro-F1_clean - Macro-F1_attack)
        F[2]: Communication overhead (KB transmitted)
    """
    def __init__(
        self,
        client_subsets: List,
        val_dataset,
        model_cls,
        eval_rounds: int = 5,
        num_byzantine: int = 3,
        attack_strategy: str = "sign_flipping",
        attack_strength: float = 2.0,
        class_weights: torch.Tensor = None,
        is_cifar: bool = False,
        device: str = "cpu"
    ):
        # Tailor search ranges to model family
        if is_cifar:
            # LR range [0.001, 0.01]: covers effective CNN convergence rates
            # Previous range [0.0003, 0.0025] was too narrow/low, causing collapse
            xl = np.array([0.0, 0.001, 1.0, 5.0, 0.10])
            xu = np.array([3.99, 0.01,  3.0, 50.0, 0.35])
        else:
            xl = np.array([0.0, 0.001, 1.0, 2.0, 0.10])
            xu = np.array([3.99, 0.012, 3.0, 15.0, 0.35])

        super().__init__(
            n_var=5,
            n_obj=3,
            n_ieq_constr=0,
            xl=xl,
            xu=xu
        )
        self.client_subsets = client_subsets
        self.val_dataset = val_dataset
        self.model_cls = model_cls
        self.eval_rounds = eval_rounds
        self.num_byzantine = num_byzantine
        self.attack_strategy = attack_strategy
        self.attack_strength = attack_strength
        self.class_weights = class_weights
        self.is_cifar = is_cifar
        self.device = device
        self.eval_cache = {}

    def _evaluate(self, x, out, *args, **kwargs):
        agg_id = int(x[0])
        agg_name = AGG_MAP[agg_id]
        lr = float(x[1])
        epochs = int(round(x[2]))
        clip_norm = float(x[3])
        trim_ratio = float(x[4])

        cache_key = (agg_id, round(lr, 5), epochs, round(clip_norm, 1), round(trim_ratio, 2))
        if cache_key in self.eval_cache:
            out["F"] = self.eval_cache[cache_key]
            return

        # Check constraint validity
        if not validate_candidate_constraints(agg_id, trim_ratio, len(self.client_subsets), self.num_byzantine):
            out["F"] = np.array([1.0, 1.0, 1e6])
            return

        # 1. Clean run (no attack)
        fed_clients_clean = [
            FederatedClient(cid, subset, self.model_cls, is_byzantine=False, class_weights=self.class_weights)
            for cid, subset in enumerate(self.client_subsets)
        ]
        server_clean = FederatedServer(
            global_model=self.model_cls(),
            val_dataset=self.val_dataset,
            test_dataset=self.val_dataset,
            attack_manager=None,
            aggregation_algorithm=agg_name,
            trimmed_mean_ratio=trim_ratio,
            device=self.device
        )
        for r in range(1, self.eval_rounds + 1):
            server_clean.run_round(r, fed_clients_clean, epochs=epochs, lr=lr, clip_norm=clip_norm)
        clean_macro_f1 = server_clean.history.get("val_macro_f1", server_clean.history["val_f1"])[-1]

        # 2. Attack run
        byz_ids = list(range(len(self.client_subsets) - self.num_byzantine, len(self.client_subsets)))
        attack_mgr = ByzantineAttackManager(byz_ids, attack_strategy=self.attack_strategy, strength=self.attack_strength)
        fed_clients_attack = [
            FederatedClient(cid, subset, self.model_cls, is_byzantine=(cid in byz_ids), class_weights=self.class_weights)
            for cid, subset in enumerate(self.client_subsets)
        ]
        server_attack = FederatedServer(
            global_model=self.model_cls(),
            val_dataset=self.val_dataset,
            test_dataset=self.val_dataset,
            attack_manager=attack_mgr,
            aggregation_algorithm=agg_name,
            trimmed_mean_ratio=trim_ratio,
            device=self.device
        )
        total_comm_bytes = 0
        for r in range(1, self.eval_rounds + 1):
            res = server_attack.run_round(r, fed_clients_attack, epochs=epochs, lr=lr, clip_norm=clip_norm)
            total_comm_bytes += res["bytes"]
        attack_macro_f1 = server_attack.history.get("val_macro_f1", server_attack.history["val_f1"])[-1]

        obj1, obj2, obj3 = compute_objectives(clean_macro_f1, attack_macro_f1, total_comm_bytes)
        fitness = np.array([obj1, obj2, obj3])
        self.eval_cache[cache_key] = fitness
        out["F"] = fitness

def select_topsis_solution(pareto_solutions: List[Dict], F_matrix: np.ndarray) -> Tuple[Dict, Dict]:
    """
    Selects the best compromise solution from the Pareto front using TOPSIS
    (Technique for Order of Preference by Similarity to Ideal Solution).

    All three objectives are minimized by NSGA-II:
      F[0] = -Macro-F1 under attack  (minimize → maximize F1)
      F[1] = performance degradation  (minimize)
      F[2] = communication KB         (minimize)

    Weights: [0.5, 0.3, 0.2] for robustness, degradation, overhead.

    Returns: (best_solution_dict, topsis_details_dict)
    """
    if len(pareto_solutions) == 0:
        return None, {}
    if len(pareto_solutions) == 1:
        return pareto_solutions[0], {
            "method": "TOPSIS (single solution — trivially selected)",
            "num_pareto_solutions": 1,
        }

    # Step 1: Build raw objective matrix (m solutions × 3 objectives)
    F = np.array([[s["obj_neg_macro_f1"], s["performance_degradation"], s["communication_kb"]]
                  for s in pareto_solutions])
    m, n = F.shape

    # Step 2: Vector normalization  r_ij = f_ij / sqrt(sum(f_ij^2))
    col_norms = np.sqrt(np.sum(F ** 2, axis=0))
    col_norms[col_norms == 0] = 1.0
    R = F / col_norms

    # Step 3: Apply weights
    weights = np.array([0.5, 0.3, 0.2])
    V = R * weights

    # Step 4: Ideal and anti-ideal solutions
    # All objectives are "cost" (minimized), so ideal = column min, anti-ideal = column max
    A_pos = np.min(V, axis=0)   # positive ideal (best)
    A_neg = np.max(V, axis=0)   # negative ideal (worst)

    # Step 5: Euclidean distances
    D_pos = np.sqrt(np.sum((V - A_pos) ** 2, axis=1))
    D_neg = np.sqrt(np.sum((V - A_neg) ** 2, axis=1))

    # Step 6: Closeness coefficient  C_i = D_neg / (D_pos + D_neg)
    denom = D_pos + D_neg
    denom[denom == 0] = 1.0
    C = D_neg / denom

    best_idx = int(np.argmax(C))

    topsis_details = {
        "method": "TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution)",
        "num_pareto_solutions": m,
        "weights": weights.tolist(),
        "objective_labels": ["-Macro_F1_under_attack", "performance_degradation", "communication_KB"],
        "objective_directions": ["minimize", "minimize", "minimize"],
        "raw_objective_matrix": F.tolist(),
        "normalized_matrix": R.tolist(),
        "weighted_normalized_matrix": V.tolist(),
        "positive_ideal": A_pos.tolist(),
        "negative_ideal": A_neg.tolist(),
        "distance_to_positive_ideal": D_pos.tolist(),
        "distance_to_negative_ideal": D_neg.tolist(),
        "closeness_coefficients": C.tolist(),
        "selected_index": best_idx,
        "selected_closeness": float(C[best_idx]),
    }

    return pareto_solutions[best_idx], topsis_details

def run_nsga2_optimization(
    client_subsets: List,
    val_dataset,
    model_cls,
    pop_size: int = 12,
    n_gen: int = 5,
    crossover_prob: float = 0.9,
    mutation_prob: float = 0.2,
    eval_rounds: int = 5,
    num_byzantine: int = 3,
    attack_strategy: str = "sign_flipping",
    attack_strength: float = 2.0,
    class_weights: torch.Tensor = None,
    is_cifar: bool = False,
    device: str = "cpu",
    seed: int = 42
) -> Dict:
    """Runs NSGA-II multi-objective genetic algorithm."""
    problem = FederatedFLProblem(
        client_subsets=client_subsets,
        val_dataset=val_dataset,
        model_cls=model_cls,
        eval_rounds=eval_rounds,
        num_byzantine=num_byzantine,
        attack_strategy=attack_strategy,
        attack_strength=attack_strength,
        class_weights=class_weights,
        is_cifar=is_cifar,
        device=device
    )

    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=crossover_prob, eta=15),
        mutation=PM(prob=mutation_prob, eta=20),
        eliminate_duplicates=True
    )

    termination = get_termination("n_gen", n_gen)

    res = minimize(
        problem,
        algorithm,
        termination,
        seed=seed,
        save_history=True,
        verbose=False
    )

    pareto_solutions = []
    if res.X is not None and res.F is not None:
        X_arr = np.atleast_2d(res.X)
        F_arr = np.atleast_2d(res.F)
        for x, f in zip(X_arr, F_arr):
            pareto_solutions.append({
                "aggregation": AGG_MAP[int(x[0])],
                "learning_rate": float(x[1]),
                "local_epochs": int(round(x[2])),
                "clip_norm": float(x[3]),
                "trimmed_ratio": float(x[4]),
                "val_macro_f1_under_attack": float(-f[0]),
                "performance_degradation": float(f[1]),
                "communication_kb": float(f[2]),
                "obj_neg_macro_f1": float(f[0])
            })

    best_config, topsis_details = select_topsis_solution(pareto_solutions, res.F)

    return {
        "pareto_solutions": pareto_solutions,
        "best_config": best_config,
        "topsis_details": topsis_details,
        "F": res.F if res.F is not None else np.zeros((1, 3)),
        "X": res.X if res.X is not None else np.zeros((1, 5)),
        "eval_cache_size": len(problem.eval_cache)
    }

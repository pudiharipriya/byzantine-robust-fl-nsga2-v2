import os
import time
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import List, Dict, Tuple, Optional
from aggregation.fedavg import aggregate_fedavg
from aggregation.median import aggregate_median
from aggregation.trimmed_mean import aggregate_trimmed_mean
from aggregation.krum import aggregate_krum
from attacks.byzantine_attacks import ByzantineAttackManager
from utils.evaluation import evaluate_model

class FederatedServer:
    """
    Central Aggregation Server.
    Distributes global model parameters, collects client updates,
    applies robust aggregation, and tracks global evaluation metrics.
    """
    def __init__(
        self,
        global_model: nn.Module,
        val_dataset: Dataset,
        test_dataset: Dataset,
        attack_manager: Optional[ByzantineAttackManager] = None,
        aggregation_algorithm: str = "fedavg",
        trimmed_mean_ratio: float = 0.3,
        krum_f: int = 3,
        krum_m: int = 1,
        device: str = "cpu"
    ):
        self.global_model = global_model
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.attack_manager = attack_manager
        self.aggregation_algorithm = aggregation_algorithm.lower()
        self.trimmed_mean_ratio = trimmed_mean_ratio
        self.krum_f = krum_f
        self.krum_m = krum_m
        self.device = device
        
        self.history = {
            "round": [],
            "val_loss": [],
            "val_accuracy": [],
            "val_balanced_accuracy": [],
            "val_f1": [],
            "val_macro_f1": [],
            "val_precision": [],
            "val_recall": [],
            "val_malignant_recall": [],
            "val_benign_recall": [],
            "round_duration": [],
            "transmitted_bytes": []
        }

    def aggregate_updates(self, deltas: List[torch.Tensor], sample_counts: List[int]) -> torch.Tensor:
        """Applies designated aggregation algorithm."""
        if self.aggregation_algorithm == "fedavg":
            return aggregate_fedavg(deltas, sample_counts)
        elif self.aggregation_algorithm == "median":
            return aggregate_median(deltas)
        elif self.aggregation_algorithm == "trimmed_mean":
            return aggregate_trimmed_mean(deltas, trim_ratio=self.trimmed_mean_ratio)
        elif self.aggregation_algorithm == "krum":
            return aggregate_krum(deltas, f=self.krum_f, m=self.krum_m)
        else:
            raise ValueError(f"Unknown aggregation algorithm: {self.aggregation_algorithm}")

    def run_round(
        self,
        round_num: int,
        clients: List,
        epochs: int = 2,
        lr: float = 0.001,
        batch_size: int = 32,
        clip_norm: Optional[float] = None
    ) -> Dict:
        """Executes one complete communication round."""
        start_time = time.time()
        global_params = self.global_model.get_flat_params()
        
        transmitted_deltas = []
        sample_counts = []
        total_bytes = 0

        # Each client trains locally
        for client in clients:
            delta, count = client.train_local(
                global_params=global_params,
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                clip_norm=clip_norm,
                device=self.device
            )
            
            # Apply Byzantine attack if client is designated malicious
            if self.attack_manager is not None:
                delta = self.attack_manager.apply_attack(client.client_id, delta, round_num)
                
            transmitted_deltas.append(delta)
            sample_counts.append(count)
            # Count bytes: each float32 is 4 bytes (downlink + uplink)
            total_bytes += delta.numel() * 4 * 2

        # Server aggregates updates
        aggregated_delta = self.aggregate_updates(transmitted_deltas, sample_counts)
        
        # Update global model: w_{t+1} = w_t + Δ_agg
        updated_params = global_params + aggregated_delta
        self.global_model.set_flat_params(updated_params)

        round_duration = time.time() - start_time

        # Evaluate on validation dataset
        val_metrics = evaluate_model(self.global_model, self.val_dataset, device=self.device)

        self.history["round"].append(round_num)
        self.history["val_loss"].append(val_metrics["loss"])
        self.history["val_accuracy"].append(val_metrics["accuracy"])
        self.history["val_balanced_accuracy"].append(val_metrics.get("balanced_accuracy", val_metrics["accuracy"]))
        self.history["val_f1"].append(val_metrics["f1"])
        self.history["val_macro_f1"].append(val_metrics.get("macro_f1", val_metrics["f1"]))
        self.history["val_precision"].append(val_metrics["precision"])
        self.history["val_recall"].append(val_metrics["recall"])
        if "malignant_recall" in val_metrics:
            self.history["val_malignant_recall"].append(val_metrics["malignant_recall"])
            self.history["val_benign_recall"].append(val_metrics["benign_recall"])
        self.history["round_duration"].append(round_duration)
        self.history["transmitted_bytes"].append(total_bytes)

        return {
            "round": round_num,
            "metrics": val_metrics,
            "duration": round_duration,
            "bytes": total_bytes
        }

    def evaluate_test(self) -> Dict:
        """Evaluates final model on untouched test dataset."""
        return evaluate_model(self.global_model, self.test_dataset, device=self.device)

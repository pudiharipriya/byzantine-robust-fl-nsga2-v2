import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional

def set_plot_style():
    sns.set_theme(style="whitegrid", font="sans-serif")
    plt.rcParams.update({
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'legend.fontsize': 10,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'figure.dpi': 300
    })

def plot_accuracy_and_loss_curves(history: Dict, save_dir: str, prefix: str = "global"):
    """Graphs 1 & 2: Accuracy and Loss vs Communication Rounds."""
    set_plot_style()
    rounds = history["round"]
    
    # 1. Accuracy vs Rounds
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rounds, history["val_accuracy"], marker='o', linewidth=2, color="#1f77b4", label="Validation Accuracy")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Global Model Accuracy vs. Communication Rounds ({prefix.capitalize()})")
    ax.set_ylim([0, 1.05])
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_accuracy_vs_rounds.png"))
    plt.close()

    # 2. Loss vs Rounds
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rounds, history["val_loss"], marker='s', linewidth=2, color="#d62728", label="Validation Loss")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Cross Entropy Loss")
    ax.set_title(f"Global Model Loss vs. Communication Rounds ({prefix.capitalize()})")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_loss_vs_rounds.png"))
    plt.close()

def plot_algorithm_comparison(results_dict: Dict[str, Dict], save_dir: str, prefix: str = "aggregation"):
    """Graph 3: FedAvg vs Median vs Trimmed Mean vs Krum."""
    set_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"fedavg": "#d62728", "median": "#2ca02c", "trimmed_mean": "#ff7f0e", "krum": "#1f77b4"}

    for alg_name, history in results_dict.items():
        color = colors.get(alg_name.lower(), "#333333")
        rounds = history["round"]
        ax1.plot(rounds, history["val_accuracy"], marker='o', label=alg_name.upper(), color=color, alpha=0.85)
        ax2.plot(rounds, history["val_loss"], marker='s', label=alg_name.upper(), color=color, alpha=0.85)

    ax1.set_xlabel("Communication Round")
    ax1.set_ylabel("Validation Accuracy")
    ax1.set_title("Accuracy Comparison Under Attack (30% Byzantine)")
    ax1.set_ylim([0, 1.05])
    ax1.legend(loc="lower right")

    ax2.set_xlabel("Communication Round")
    ax2.set_ylabel("Validation Loss")
    ax2.set_title("Loss Trajectory Comparison Under Attack")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_algorithm_comparison.png"))
    plt.close()

def plot_honest_vs_byzantine(honest_hist: Dict, byz_hist: Dict, save_dir: str, prefix: str = "fedavg"):
    """Graph 4: Honest vs Byzantine Training."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(honest_hist["round"], honest_hist["val_accuracy"], 'g-o', linewidth=2, label="Honest (0% Attackers)")
    ax.plot(byz_hist["round"], byz_hist["val_accuracy"], 'r--s', linewidth=2, label="Byzantine (30% Attackers)")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title(f"Honest vs. Byzantine Training Impact ({prefix.upper()})")
    ax.set_ylim([0, 1.05])
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_honest_vs_byzantine.png"))
    plt.close()

def plot_iid_vs_non_iid(iid_acc: List[float], non_iid_acc: List[float], save_dir: str, prefix: str = "distribution"):
    """Graph 5: IID versus Non-IID performance."""
    set_plot_style()
    rounds = range(1, len(iid_acc) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rounds, iid_acc, 'b-o', linewidth=2, label="IID Partitioning")
    ax.plot(rounds, non_iid_acc, 'm--^', linewidth=2, label="Non-IID Partitioning (Dirichlet α=0.5)")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title("Data Heterogeneity: IID vs. Non-IID Performance")
    ax.set_ylim([0, 1.05])
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_iid_vs_non_iid.png"))
    plt.close()

def plot_attack_strategy_comparison(attack_results: Dict[str, Dict], save_dir: str, prefix: str = "attacks"):
    """Graph 6: Attack strategy comparison."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    styles = {
        "none": ("green", "o", "-"),
        "sign_flipping": ("red", "s", "--"),
        "noise": ("orange", "^", "-."),
        "manipulation": ("purple", "v", ":")
    }
    for atk_name, hist in attack_results.items():
        color, marker, ls = styles.get(atk_name, ("blue", "x", "-"))
        ax.plot(hist["round"], hist["val_accuracy"], color=color, marker=marker, linestyle=ls, linewidth=2, label=atk_name.replace("_", " ").title())

    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title("Impact of Different Byzantine Attack Strategies (FedAvg)")
    ax.set_ylim([0, 1.05])
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_attack_comparison.png"))
    plt.close()

def plot_precision_recall_f1(metrics_dict: Dict[str, Dict], save_dir: str, prefix: str = "prf1"):
    """Graph 7: Precision, Recall, and F1-score comparison across methods."""
    set_plot_style()
    methods = list(metrics_dict.keys())
    precisions = [metrics_dict[m]["precision"] for m in methods]
    recalls = [metrics_dict[m]["recall"] for m in methods]
    f1s = [metrics_dict[m]["f1"] for m in methods]

    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, precisions, width, label="Precision", color="#4c72b0")
    ax.bar(x, recalls, width, label="Recall", color="#55a868")
    ax.bar(x + width, f1s, width, label="F1-Score", color="#c44e52")

    ax.set_ylabel("Score")
    ax.set_title("Performance Metrics Across Aggregation Algorithms Under Attack")
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in methods])
    ax.set_ylim([0, 1.1])
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_metrics_comparison.png"))
    plt.close()

def plot_confusion_matrix_heatmap(cm: List[List[int]], class_names: List[str], save_dir: str, prefix: str = "cm"):
    """Graph 8: Annotated Confusion Matrix."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_arr = np.array(cm)
    sns.heatmap(cm_arr, annot=True, fmt='d', cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix ({prefix.replace('_', ' ').title()})")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_confusion_matrix.png"))
    plt.close()

def plot_nsga2_pareto_front(F: np.ndarray, save_dir: str, prefix: str = "nsga2"):
    """
    Graph 9: NSGA-II Pareto Front.
    F[:, 0] = -F1-score (we plot positive F1-score)
    F[:, 1] = Performance Degradation
    F[:, 2] = Communication Overhead (KB)
    """
    set_plot_style()
    # 2D Trade-off: F1-score vs Degradation
    fig, ax = plt.subplots(figsize=(7, 5))
    f1_vals = -F[:, 0]
    degradation = F[:, 1]
    comm_kb = F[:, 2] / 1024.0

    scatter = ax.scatter(degradation, f1_vals, c=comm_kb, cmap="viridis", s=100, edgecolors='black', linewidth=1.5)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Communication Overhead (KB)")
    ax.set_xlabel("Performance Degradation (Lower is Better)")
    ax.set_ylabel("Validation F1-Score Under Attack (Higher is Better)")
    ax.set_title(f"NSGA-II Pareto-Optimal Trade-off Front ({prefix.capitalize()})")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_pareto_front_2d.png"))
    plt.close()

    # 3D Pareto Front
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    p = ax.scatter(degradation, comm_kb, f1_vals, c=f1_vals, cmap="plasma", s=80, edgecolors='k')
    ax.set_xlabel("Degradation")
    ax.set_ylabel("Overhead (KB)")
    ax.set_zlabel("F1-Score")
    ax.set_title(f"3D Pareto Front ({prefix.capitalize()})")
    fig.colorbar(p, ax=ax, label="F1-Score")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_pareto_front_3d.png"))
    plt.close()

def plot_baseline_vs_nsga2(baseline_f1: float, optimized_f1: float, baseline_deg: float, optimized_deg: float, save_dir: str, prefix: str = "nsga2_opt"):
    """Graph 10: Baseline versus NSGA-II Optimized Performance."""
    set_plot_style()
    labels = ["Standard Baseline (FedAvg)", "NSGA-II Optimized Solution"]
    f1_scores = [baseline_f1, optimized_f1]
    degradations = [baseline_deg, optimized_deg]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width/2, f1_scores, width, label="F1-Score Under Attack", color="#2ca02c")
    ax.bar(x + width/2, degradations, width, label="Performance Degradation", color="#d62728")
    ax.set_ylabel("Score")
    ax.set_title(f"Baseline vs. NSGA-II Optimized FL Configuration ({prefix.capitalize()})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim([0, 1.1])
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_baseline_vs_optimized.png"))
    plt.close()

def plot_communication_overhead_and_robustness(comm_bytes_dict: Dict[str, float], robustness_scores: Dict[str, float], save_dir: str, prefix: str = "comm"):
    """Graphs 11 & 12: Communication Overhead & Robustness Trade-off."""
    set_plot_style()
    methods = list(comm_bytes_dict.keys())
    mb_transmitted = [comm_bytes_dict[m] / (1024 * 1024) for m in methods]
    rob_scores = [robustness_scores[m] for m in methods]

    # Graph 11: Bar chart of communication overhead
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(methods, mb_transmitted, color="#17becf", edgecolor="black")
    ax.set_ylabel("Total Transmitted Data (MB)")
    ax.set_title("Total Communication Overhead Across 30 Rounds")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_communication_overhead.png"))
    plt.close()

    # Graph 12: Robustness vs Communication Overhead Scatter
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in methods:
        ax.scatter(comm_bytes_dict[m] / (1024 * 1024), robustness_scores[m], s=180, label=m.upper())
        ax.annotate(m.upper(), (comm_bytes_dict[m] / (1024 * 1024) + 0.05, robustness_scores[m] + 0.01))
    ax.set_xlabel("Communication Overhead (MB)")
    ax.set_ylabel("Robustness Score (F1 Under Attack)")
    ax.set_title("Trade-off: Robustness vs. Communication Cost")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_robustness_vs_overhead.png"))
    plt.close()

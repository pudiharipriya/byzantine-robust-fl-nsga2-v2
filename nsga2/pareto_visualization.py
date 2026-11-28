import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils.visualization import plot_nsga2_pareto_front

def save_pareto_front_visualization(F: np.ndarray, save_dir: str, prefix: str = "nsga2"):
    """Saves 2D and 3D Pareto Front visualizations."""
    os.makedirs(save_dir, exist_ok=True)
    plot_nsga2_pareto_front(F, save_dir, prefix=prefix)

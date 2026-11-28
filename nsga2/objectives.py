import numpy as np
from typing import Dict, Tuple

def compute_objectives(clean_val_f1: float, attack_val_f1: float, total_bytes: float) -> Tuple[float, float, float]:
    """
    Computes the 3 NSGA-II optimization objectives using Macro-F1:
      f1: Maximize Macro-F1 under attack -> minimize -attack_val_f1
      f2: Minimize performance degradation -> max(0, clean_val_f1 - attack_val_f1)
      f3: Minimize communication overhead -> total_bytes transmitted (in KB)
    """
    obj1 = -float(attack_val_f1)
    obj2 = float(max(0.0, clean_val_f1 - attack_val_f1))
    obj3 = float(total_bytes / 1024.0)  # In KB
    return obj1, obj2, obj3

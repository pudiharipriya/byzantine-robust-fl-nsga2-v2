from typing import Dict

def validate_candidate_constraints(agg_id: int, trim_ratio: float, num_clients: int = 10, num_byzantine: int = 3) -> bool:
    """
    Enforces algorithm-specific mathematical constraints:
      1. For Krum: n >= 2f + 3
      2. For Trimmed Mean: 2 * floor(trim_ratio * n) < n (at least 1 client left)
    """
    # 3: Krum
    if agg_id == 3:
        if num_clients < 2 * num_byzantine + 3:
            return False
    # 2: Trimmed Mean
    elif agg_id == 2:
        k = int(trim_ratio * num_clients)
        if 2 * k >= num_clients or k < 1:
            return False
    return True

import pytest
import numpy as np
from nsga2.objectives import compute_objectives
from nsga2.constraints import validate_candidate_constraints

def test_nsga2_objectives_and_constraints():
    # Objectives
    clean_f1 = 0.95
    attack_f1 = 0.85
    bytes_tx = 102400.0
    
    obj1, obj2, obj3 = compute_objectives(clean_f1, attack_f1, bytes_tx)
    assert obj1 == -0.85  # Minimize -F1
    assert abs(obj2 - 0.10) < 1e-4  # Degradation
    assert abs(obj3 - 100.0) < 1e-4  # KB
    
    # Constraints
    # Krum: n >= 2f + 3 -> 10 >= 9 True
    assert validate_candidate_constraints(agg_id=3, trim_ratio=0.3, num_clients=10, num_byzantine=3) is True
    # Krum with impossible f
    assert validate_candidate_constraints(agg_id=3, trim_ratio=0.3, num_clients=10, num_byzantine=5) is False
    
    # Trimmed Mean: valid ratio
    assert validate_candidate_constraints(agg_id=2, trim_ratio=0.3, num_clients=10, num_byzantine=3) is True
    # Trimmed Mean: invalid ratio (trims all)
    assert validate_candidate_constraints(agg_id=2, trim_ratio=0.55, num_clients=10, num_byzantine=3) is False

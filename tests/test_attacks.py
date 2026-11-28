import pytest
import torch
from attacks.byzantine_attacks import ByzantineAttackManager

def test_byzantine_attacks():
    byz_ids = [7, 8, 9]
    mgr = ByzantineAttackManager(byz_ids, attack_strategy="sign_flipping", strength=2.0)
    
    delta = torch.tensor([1.5, -2.0, 3.0])
    
    # Test honest client (id 0) - MUST NOT BE MODIFIED
    honest_res = mgr.apply_attack(client_id=0, delta=delta, round_num=1)
    assert torch.equal(honest_res, delta)
    
    # Test sign-flipping on byzantine client (id 7)
    byz_res = mgr.apply_attack(client_id=7, delta=delta, round_num=1, client_strategy="sign_flipping")
    expected = -2.0 * delta
    assert torch.allclose(byz_res, expected)
    
    # Test noise attack
    noise_res = mgr.apply_attack(client_id=8, delta=delta, round_num=1, client_strategy="noise")
    assert not torch.equal(noise_res, delta)
    assert noise_res.shape == delta.shape
    
    # Verify attack history was logged
    history = mgr.get_attack_history()
    assert len(history) == 2
    assert history[0]["client_id"] == 7
    assert history[1]["client_id"] == 8

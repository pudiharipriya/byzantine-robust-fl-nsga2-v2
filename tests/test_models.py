import pytest
import torch
from models.healthcare_mlp import HealthcareMLP
from models.cifar_cnn import CIFAR10CNN

def test_healthcare_mlp():
    model = HealthcareMLP(input_dim=30, hidden1=64, hidden2=32, num_classes=2)
    dummy_input = torch.randn(8, 30)
    output = model(dummy_input)
    assert output.shape == (8, 2)
    
    flat = model.get_flat_params()
    assert flat.dim() == 1
    # Check parameter count
    count = model.get_param_count()
    assert len(flat) == count
    
    # Test setting parameters
    new_params = flat + 1.0
    model.set_flat_params(new_params)
    assert torch.allclose(model.get_flat_params(), new_params)

def test_cifar10_cnn():
    model = CIFAR10CNN(num_classes=10)
    dummy_img = torch.randn(4, 3, 32, 32)
    output = model(dummy_img)
    assert output.shape == (4, 10)
    
    flat = model.get_flat_params()
    assert flat.dim() == 1
    count = model.get_param_count()
    assert len(flat) == count

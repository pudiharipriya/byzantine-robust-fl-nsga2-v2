import torch
import torch.nn as nn

class HealthcareMLP(nn.Module):
    """
    Multi-Layer Perceptron for Breast Cancer Wisconsin Diagnostic.
    Enhanced with LayerNorm and Dropout to prevent overfitting and majority-class bias.
    Architecture:
      Input: 30 features
      Hidden 1: 64 neurons + LayerNorm + ReLU + Dropout(0.1)
      Hidden 2: 32 neurons + LayerNorm + ReLU
      Output: 2 classes (Malignant=0, Benign=1)
    """
    def __init__(self, input_dim: int = 30, hidden1: int = 64, hidden2: int = 32, num_classes: int = 2):
        super(HealthcareMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden1, hidden2),
            nn.LayerNorm(hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def get_flat_params(self) -> torch.Tensor:
        """Flattens all trainable parameters into a 1D tensor."""
        params = [p.data.view(-1) for p in self.parameters()]
        return torch.cat(params)

    def set_flat_params(self, flat_params: torch.Tensor):
        """Copies flattened parameter tensor back into network layers."""
        offset = 0
        for p in self.parameters():
            numel = p.numel()
            p.data.copy_(flat_params[offset:offset + numel].view_as(p))
            offset += numel

    def get_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

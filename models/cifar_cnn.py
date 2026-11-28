import torch
import torch.nn as nn

class CIFAR10CNN(nn.Module):
    """
    Modern, GroupNorm-stabilized Lightweight CNN for Federated CIFAR-10.
    Uses GroupNorm instead of BatchNorm to eliminate non-IID batch statistic drift.
    Architecture:
      Block 1: Conv2d(3, 32, 3, p=1) + GroupNorm(4, 32) + ReLU + MaxPool(2x2)
      Block 2: Conv2d(32, 64, 3, p=1) + GroupNorm(8, 64) + ReLU + MaxPool(2x2)
      Block 3: Conv2d(64, 128, 3, p=1) + GroupNorm(16, 128) + ReLU + MaxPool(2x2)
      Classifier: Dropout(0.2) + Linear(128*4*4, 128) + ReLU + Linear(128, 10)
    """
    def __init__(self, num_classes: int = 10):
        super(CIFAR10CNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 16x16
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 8x8
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.GroupNorm(16, 128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)   # 4x4
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x)
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out

    def get_flat_params(self) -> torch.Tensor:
        params = [p.data.view(-1) for p in self.parameters()]
        return torch.cat(params)

    def set_flat_params(self, flat_params: torch.Tensor):
        offset = 0
        for p in self.parameters():
            numel = p.numel()
            p.data.copy_(flat_params[offset:offset + numel].view_as(p))
            offset += numel

    def get_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

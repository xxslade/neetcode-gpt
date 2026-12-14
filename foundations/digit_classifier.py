import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        # Architecture: Linear(784, 512) -> ReLU -> Dropout(0.2) -> Linear(512, 10) -> Sigmoid
        self.layer1 = nn.Linear(784, 512)
        self.layer2 = nn.ReLU(512)
        self.layer3 = nn.Dropout(0.2)
        self.layer4 = nn.Linear(512,10)
    
        pass

    def forward(self, x: TensorType[float]) -> TensorType[float]:
        torch.manual_seed(0)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return torch.round(torch.sigmoid(x), decimals = 4)
        # images shape: (batch_size, 784)
        # Return the model's prediction to 4 decimal places
        pass

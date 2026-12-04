import torch
import torch.nn as nn
import math
from typing import List
import numpy as np

class Solution:

    def xavier_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        torch.manual_seed(0)
        std = math.sqrt(2/(fan_in+fan_out))
        wts = torch.randn(fan_out, fan_in)*std
        return torch.round(wts, decimals=4).tolist()
        # Return a (fan_out x fan_in) weight matrix using Xavier/Glorot normal initialization
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        pass

    def kaiming_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        torch.manual_seed(0)
        std = math.sqrt(2/(fan_in))
        wts = torch.randn(fan_out, fan_in)*std
        return torch.round(wts, decimals=4).tolist()
        # Return a (fan_out x fan_in) weight matrix using Kaiming/He normal initialization (for ReLU)
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        pass

    def check_activations(self, num_layers: int, input_dim: int, hidden_dim: int, init_type: str) -> List[float]:
        torch.manual_seed(0)
        wts = []
        for i in range(num_layers):
            outDim = hidden_dim
            inDim = hidden_dim

            if(i==0):
                inDim = input_dim

            std = 1.0
            if(init_type == "xavier"):
                std = math.sqrt(2.0/(inDim+outDim))
            elif(init_type == "kaiming"):
                std = math.sqrt(2.0/(inDim))
            
            wt = torch.randn(outDim, inDim)*std
            wts.append(wt)

        x = torch.randn(1, input_dim)
        stds = []
        for i in range(num_layers):
            x = torch.relu(x@wts[i].T)
            std = x.std().item()
            stds.append(round(std,2))

        return stds
        # Use torch.manual_seed(0) once at the start.
        # Sample all weights in layer order with torch.randn(out_dim, in_dim) * std:
        # first (hidden_dim, input_dim), then (hidden_dim, hidden_dim).
        # Keep weights unrounded; do not call the init helpers, which reset the seed.
        # Then sample x = torch.randn(1, input_dim) without resetting the seed.
        # Apply x = torch.relu(x @ W.T) at every layer, with no biases.
        # Return the std of activations after each layer, rounded to 2 decimals.
        # Use round(x.std().item(), 2) with PyTorch's default sample std.
        pass

import torch
import torch.nn as nn
from typing import List, Dict


class Solution:

    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        # Forward pass through model layer by layer
        # After each nn.Linear, record: mean, std, dead_fraction
        # Run with torch.no_grad(). Round to 4 decimals.
        stats = []
        # print(x.shape)
        with torch.no_grad():
            allLayers = list(model.children())
            #print(allLayers)
            for layer in allLayers:
                #pass
                x = layer(x)
                if(isinstance(layer, nn.Linear) == False):
                    continue
                
                # print(x)
                (n,m) = x.shape
                avg = x.mean().item()
                std = x.std().item()
                activeNeurons  = (x>0).sum(axis=0)

           
                deadNeurons = (activeNeurons==0).sum().item()
                #print(x.shape,avg.shape)
                fractionDead = deadNeurons/m
                stats.append({"mean": round(avg,4), "std":std, "dead_fraction":fractionDead})
                #print(avg, std, dead, n)
            
        return stats

    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        # Forward + backward pass with nn.MSELoss
        # For each nn.Linear layer's weight gradient, record: mean, std, norm
        # Call model.zero_grad() first. Round to 4 decimals.
        model.zero_grad()
        allLayers = model.children()
        
        output = model(x)
        lFunc = nn.MSELoss()
        loss = lFunc(output, y)
        loss.backward()
        
        stats = []
        for layer in allLayers:
            if(isinstance(layer, nn.Linear) == False):
                continue
            wtGrad = layer.weight.grad
            avg = wtGrad.mean().item()
            std = wtGrad.std().item()
            norm = torch.norm(wtGrad).item()

            stats.append({"mean":round(avg,4), "std":round(std,4), "norm":round(norm,4)})
        
        return stats

    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        
        res = ["dead_neurons", "exploding_gradients", "vanishing_gradients"]
        for layer in activation_stats:
            dead = layer["dead_fraction"]
            if(dead>0.5):
                return res[0]

            std = layer["std"]
            if (std<0.1):
                ans = res[2]
            if(std>10):
                ans = res[1]

        ans = "healthy"
        fLayer = None
        for layer in gradient_stats:
            fLayer = layer
            norm = layer["norm"]
            if(norm>1000):
                return res[1]
            
            
        if fLayer["norm"]<1e-5:
            print("here")
            return res[2]

        return ans
        # Classify network health based on the stats
        # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
        # Check in priority order (see problem description for thresholds)
        pass

import torch
import torch.nn as nn
from typing import List


class Solution:

    def detect_dead_neurons(self, model: nn.Module, x: torch.Tensor) -> List[float]:
        with torch.no_grad():
            allLayers = model.children()
            res = []

            for layer in allLayers:
                x = layer(x)
                if(isinstance(layer, nn.ReLU) == False):
                    continue

                deadNeurons = x.sum(axis = 0)
                print(deadNeurons)
                deadNeurons = (deadNeurons==0).sum().item()
                print(deadNeurons, len(x))
                fraction = deadNeurons/len(x[0])
                res.append(fraction)

            return res

        # Forward pass through the model.
        # After each ReLU layer, compute the fraction of neurons that are dead.
        # A neuron is dead if it outputs 0 for ALL samples in the batch.
        # Return a list of dead fractions (one per ReLU layer), rounded to 4 decimals.
        pass

    def suggest_fix(self, v: List[float]) -> str: 
        
        flag = True
        for i in range(len(v)):
            if(v[i]>0.5):
                return "use_leaky_relu"
            if (i>0) and (v[i]<=v[i-1]):
                flag = False

        if(v[0]>0.3):
            return "reinitialize"

        if flag and v[-1] > 0.1:
            return "reduce_learning_rate"

        return "healthy"  
        # Given dead fractions per ReLU layer, suggest a fix.   
        # Check in this order:
        # 1. 'use_leaky_relu' if any layer has dead fraction > 0.5
        # 2. 'reinitialize' if the first layer has dead fraction > 0.3
        # 3. 'reduce_learning_rate' if dead fraction strictly increases
        #    with depth AND the last layer's fraction > 0.1
        # 4. 'healthy' if max dead fraction < 0.1
        # 5. 'healthy' otherwise
        pass

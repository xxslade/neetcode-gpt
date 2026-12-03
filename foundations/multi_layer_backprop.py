import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self,
                              x: List[float],
                              W1: List[List[float]], b1: List[float],
                              W2: List[List[float]], b2: List[float],
                              y_true: List[float]) -> dict:

        n = len(y_true)
        W1 = np.array(W1)
        W2 = np.array(W2)
        b1 = np.array(b1)
        b2 = np.array(b2)
        x = np.array(x)
        yTrue = np.array(y_true)

        #forward
        z1 = W1@x + b1
        a1 = np.maximum(z1, 0)
        z2 = W2@a1 + b2
        Loss = np.mean((z2-yTrue)**2)

        #backward
        dz2 = (2/n) * (z2-yTrue)
        dW2 = dz2.reshape(-1, 1) @ a1.reshape(1,-1)
        db2 = dz2
        da1 = W2.T@dz2
        da1.flatten()
        dz1 = da1 * (a1>0)
        
   
        dW1 = dz1.reshape(-1,1) @ x.reshape(1,-1)
        db1 = dz1
        # Architecture: x -> Linear(W1, b1) -> ReLU -> Linear(W2, b2) -> predictions
        # Loss: MSE = mean((predictions - y_true)^2)
        #
        # Return dict with keys:
        #   'loss':  float (MSE loss, rounded to 4 decimals)
        #   'dW1':   2D list (gradient w.r.t. W1, rounded to 4 decimals)
        #   'db1':   1D list (gradient w.r.t. b1, rounded to 4 decimals)
        #   'dW2':   2D list (gradient w.r.t. W2, rounded to 4 decimals)
        #   'db2':   1D list (gradient w.r.t. b2, rounded to 4 decimals)

    
      
        return {
            "loss": np.round(Loss, 4),
            "dW1": np.round(dW1,4),
            "dW2": np.round(dW2,4),
            "db1": np.round(db1,4),
            "db2": np.round(db2,4)
        }
        pass

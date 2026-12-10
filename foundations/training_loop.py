import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def train(self, x: NDArray[np.float64], y: NDArray[np.float64], epochs: int, lr: float) -> Tuple[NDArray[np.float64], float]:
        n = len(x)
        d = len(x[0])
        m = len(y)
        y = y.reshape(m,1)
        W = np.zeros((d,1))
        b = 0.0

        for _ in range(epochs):
            yPred = x@W + b
            dz = (2/m)*(yPred - y)
            dW = x.T @ dz

            W = W - lr*dW
            b = b - lr*np.sum(dz)
        # X: (n_samples, n_features)
        # y: (n_samples,) targets
        # epochs: number of training iterations
        # lr: learning rate
        #
        # Model: y_hat = X @ w + b
        # Loss: MSE = (1/n) * sum((y_hat - y)^2)
        # Initialize w = zeros, b = 0
        # return (np.round(w, 5), round(b, 5))

        return (np.round(W,5).reshape(-1), np.round(b,5))
        pass

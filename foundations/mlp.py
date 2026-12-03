import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:

        n = len(weights)
        res = 0
        xTemp = x

        print(weights)
        for i in range(n):
            print(weights[i].shape)
            print(xTemp.reshape(-1,1).shape)
            res = weights[i].T @ xTemp.reshape(-1,1) + biases[i].reshape(-1,1)

            if (i == n-1):
                break
            res = np.maximum(0,res)
            xTemp = res

        return np.round(res.flatten(),5)
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)
        pass

import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(self, x: List[List[float]], gamma: List[float], beta: List[float],
                   running_mean: List[float], running_var: List[float],
                   m: float, eps: float, training: bool) -> Tuple[List[List[float]], List[float], List[float]]:
        res = 0
        x = np.array(x)
        gamma = np.array(gamma)
        beta = np.array(beta)
        running_mean = np.array(running_mean) 
        running_var = np.array(running_var)
        if(training):
            xMean = x.mean(axis = 0)
            xVar = x.var(axis = 0)
            xVar += eps
            xStd = np.sqrt(xVar)
            x = (x-xMean)/xStd
            
            res = gamma*x + beta
            
            # print(running_mean.shape)
            running_mean = (1-m)*running_mean + m*xMean
            running_var = (1-m)*running_var + m*xVar

        else:
            xMean = running_mean
            xVar = running_var
            xVar += eps
            
            #print(np.round((x-xMean)/np.sqrt(xVar),6))
            x = (x-xMean)/np.sqrt(xVar)
            res = x

        res = np.round(res, 4)
        running_mean = np.round(running_mean, 4)
        running_var = np.round(running_var, 4)
        return (res, running_mean, running_var)
        # During training: normalize using batch statistics, then update running stats
        # During inference: normalize using running stats (no batch stats needed)
        # Apply affine transform: y = gamma * x_hat + beta
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        pass

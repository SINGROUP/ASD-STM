import torch
import torch.nn as nn
import numpy as np


class Normalize(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        means = X.mean(dim=(1,2))
        stds = X.std(dim=(1,2))

        means = means[:, None, None]
        stds = stds[:, None, None]

        X = (X-means)/(stds+1e-6)
        return X


class AddNoise(nn.Module):
    def __init__(self, c=0.1):
        super().__init__()
        self.c = c

    def forward(self, X):
        blurred = X.clone()
        sh = X.shape
        R = torch.rand(*sh) - 0.5
        amp = torch.abs(torch.normal(0, self.c, size=(sh[0],)))
        for j in range(sh[0]):
            blurred[j] += R[j] * amp[j]*(X[j].max()-X[j].min())
        return blurred


class MinimumToZero(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, Y):
        for j in range(Y.shape[0]):
            Y[j] -= Y[j].min()
        return Y


class Cutout(nn.Module):
    def __init__(self, n=5, maxsize=10) -> None:
        super().__init__()
        self.n = n
        self.maxsize = maxsize
    
    def forward(self, X):
        holes = torch.rand((X.shape[0], self.n))>0.8
        X1 = X.clone()
        im_w = int(X.size(-2))
        im_h = int(X.size(-1))
        
        for i in range(X.shape[0]):
            h = sum(holes[i])
            for j in range(h):
                hw = np.random.randint(self.maxsize)
                hh = np.random.randint(self.maxsize)
                hx = np.random.randint(im_w-hw)
                hy = np.random.randint(im_h-hh)
                X1[i, hx:hx+hw, hy:hy+hh] = 0

        return X1

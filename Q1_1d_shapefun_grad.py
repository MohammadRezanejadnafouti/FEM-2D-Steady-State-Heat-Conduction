import numpy as np
def Q1_1d_shapefun_grad(C):
    J = np.abs(C[1] - C[0]) / 2
    B = np.array([-0.5, 0.5])
    return B, J
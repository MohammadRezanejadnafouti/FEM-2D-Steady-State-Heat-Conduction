import numpy as np
def Q2_1d_shapefun_grad(psi, C):
    J = np.abs(C[2] - C[0]) / 2
    B = np.array([psi - 0.5, -2*psi, psi + 0.5]) / J
    return B, J
import numpy as np

def Q1_1d_shapefun_value(psi):
    N = np.zeros(2)
    N[0] = 0.5 * (1 - psi)
    N[1] = 0.5 * (1 + psi)
    return N
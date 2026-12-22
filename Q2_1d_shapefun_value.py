import numpy as np
def Q2_1d_shapefun_value(psi):
    N = np.zeros(3)
    N[0] = 0.5 * psi * (psi - 1)
    N[1] = (1 - psi**2)
    N[2] = 0.5 * psi * (psi + 1)
    return N
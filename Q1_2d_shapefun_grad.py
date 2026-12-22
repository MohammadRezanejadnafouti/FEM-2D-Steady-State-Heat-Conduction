import numpy as np

def Q1_2d_shapefun_grad(psi, eta, C):
    dN_dpsi = np.array([
        -0.25 * (1 - eta),
         0.25 * (1 - eta),
         0.25 * (1 + eta),
        -0.25 * (1 + eta)
    ])
    dN_deta = np.array([
        -0.25 * (1 - psi),
        -0.25 * (1 + psi),
         0.25 * (1 + psi),
         0.25 * (1 - psi)
    ])
    GN = np.vstack([dN_dpsi, dN_deta])  # (2,4)
    J = GN @ C                          # Jacobian (2,2)
    detJ = np.linalg.det(J)
    invJ = np.linalg.inv(J)
    B = invJ @ GN                       # (2,4)
    return B, detJ

import numpy as np
def Q2_2d_shapefun_value(psi, eta, dofs_per_node=1):
    N1p = 0.5*psi*(psi-1)
    N2p = (1-psi)*(1+psi)
    N3p = 0.5*psi*(psi+1)
    N1e = 0.5*eta*(eta-1)
    N2e = (1-eta)*(1+eta)
    N3e = 0.5*eta*(eta+1)
    N1 = N1p*N1e
    N2 = N3p*N1e
    N3 = N3p*N3e
    N4 = N1p*N3e
    N5 = N2p*N1e
    N6 = N3p*N2e
    N7 = N2p*N3e
    N8 = N1p*N2e
    N9 = N2p*N2e
    N = np.array([N1, N2, N3, N4, N5, N6, N7, N8, N9])
    return N

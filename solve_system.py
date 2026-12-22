import numpy as np

def solve_system(K, f, essential_bc, flags):
    K_mod = K.copy()
    f_mod = f.copy()
    n = len(f_mod)
    for i in range(n):
        if flags[i] == 1:
            for j in range(n):
                if j != i:
                    f_mod[j] -= K_mod[j, i] * essential_bc[i]
            K_mod[i, :] = 0
            K_mod[:, i] = 0
            K_mod[i, i] = 1
            f_mod[i] = essential_bc[i]
    d = np.linalg.solve(K_mod, f_mod)
    return d

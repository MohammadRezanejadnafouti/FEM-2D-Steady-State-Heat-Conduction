# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #

# -------------------------------------------------------------------- #
# FEM for 2D steady-state heat conduction                              #
# Q1 and Q2 quadrilateral elements with Gauss quadrature               #
# Mixed Dirichlet and Neumann boundary conditions                      #
# See Fish and Belytschko (2007), Example 8.3, Figs. 8.9-8.10           #
# -------------------------------------------------------------------- #
import numpy as np
import matplotlib.pyplot as plt
from time import time

from generate_Q1_2d_mesh import generate_Q1_2d_mesh
from generate_Q2_2d_mesh import generate_Q2_2d_mesh
from gauss import gauss
from Q1_2d_shapefun_value import Q1_2d_shapefun_value
from Q1_2d_shapefun_grad import Q1_2d_shapefun_grad
from Q2_2d_shapefun_value import Q2_2d_shapefun_value
from Q2_2d_shapefun_grad import Q2_2d_shapefun_grad
from Q1_1d_shapefun_value import Q1_1d_shapefun_value
from Q1_1d_shapefun_grad import Q1_1d_shapefun_grad
from Q2_1d_shapefun_value import Q2_1d_shapefun_value
from Q2_1d_shapefun_grad import Q2_1d_shapefun_grad
from solve_system import solve_system

start_time = time()

# ------------------------------ Inputs ------------------------------ #
L = 2.0
Nel = 16
el = 'Q1'           
dofs_per_node = 1
Ngp = 2
k = 5.0
s = 6.0
DT = np.array([0.0, 0.0])
Did = ['W', 'S']
Nq = np.array([20.0, 0.0])
Nid = ['N', 'E']
start_time = time()

if el == 'Q1':
    dofs_per_cell, node_position, elemental_node_idx, boundary_node_idx, boundary_element_idx = generate_Q1_2d_mesh(L, Nel)
elif el == 'Q2':
    dofs_per_cell, node_position, elemental_node_idx, boundary_node_idx, boundary_element_idx = generate_Q2_2d_mesh(L, Nel)
else:
    raise ValueError("Only Q1 and Q2 are implemented!")

dofs_per_cell *= dofs_per_node
Nnode = len(node_position)

# --- Mesh transformation (مانند متلب) --- #
node_position[:, 1] = 0.5 * node_position[:, 1]
node_position[:, 1] = ((L / 4) + (L - node_position[:, 0]) / 4) * node_position[:, 1] + node_position[:, 0] / 4

w, gp = gauss(Ngp)

# --- Dirichlet BC setup --- #
Dbc = np.zeros(Nnode)
Dbc_flags = np.zeros(Nnode)
for bidx, boundary in enumerate(Did):
    nodes = boundary_node_idx[boundary]
    Dbc[nodes] = DT[bidx]
    Dbc_flags[nodes] = 1

# --- Assemble global system --- #
K = np.zeros((Nnode, Nnode))
f = np.zeros(Nnode)
for cell in range(Nel):
    cell_matrix = np.zeros((dofs_per_cell, dofs_per_cell))
    cell_rhs = np.zeros(dofs_per_cell)
    C = node_position[elemental_node_idx[cell], :]
    for q1 in range(Ngp):
        for q2 in range(Ngp):
            if el == 'Q1':
                N = Q1_2d_shapefun_value(gp[q1], gp[q2], dofs_per_node)
                B, J = Q1_2d_shapefun_grad(gp[q1], gp[q2], C)
            elif el == 'Q2':
                N = Q2_2d_shapefun_value(gp[q1], gp[q2])
                B, J = Q2_2d_shapefun_grad(gp[q1], gp[q2], C)
            else:
                raise ValueError("Only Q1 and Q2 are implemented!")
            JxW = J * w[q1] * w[q2]
            for i in range(dofs_per_cell):
                cell_rhs[i] += N[i] * s * JxW
                for j in range(dofs_per_cell):
                    cell_matrix[i, j] += np.dot(B[:, i], k * B[:, j]) * JxW
    aidx = elemental_node_idx[cell]
    K[np.ix_(aidx, aidx)] += cell_matrix
    f[aidx] += cell_rhs

# --- Neumann BC (مطابق متلب: علامت منفی) --- #
Nbc = np.zeros(Nnode)
for i, boundary in enumerate(Nid):
    Nq_face = Nq[i]
    nodes = boundary_node_idx[boundary]
    for face in boundary_element_idx[boundary]:
        current_elemental_node_idx = elemental_node_idx[face]
        mask = np.isin(current_elemental_node_idx, nodes)
        current_face_node_idx = current_elemental_node_idx[mask]
        C_full = node_position[current_face_node_idx]
        if boundary in ['N', 'S']:
            C = C_full[:, 0]
        else:
            C = C_full[:, 1]
        num_face_nodes = len(current_face_node_idx)
        face_rhs = np.zeros(num_face_nodes)
        for q in range(Ngp):
            if el == 'Q1':
                N = Q1_1d_shapefun_value(gp[q])
                B, J = Q1_1d_shapefun_grad(C)
            elif el == 'Q2':
                N = Q2_1d_shapefun_value(gp[q])
                B, J = Q2_1d_shapefun_grad(gp[q], C)
            else:
                raise ValueError("Only Q1 and Q2 are implemented!")
            JxW = abs(J) * w[q]
            for j in range(num_face_nodes):
                face_rhs[j] -= N[j] * Nq_face * JxW
        Nbc[current_face_node_idx] += face_rhs

f += Nbc

# --- Solve system --- #
d = solve_system(K, f, Dbc, Dbc_flags)

np.set_printoptions(precision=4, suppress=True)

# مرتب سازی نودها برای نمایش مثل MATLAB:
sort_idx = np.lexsort((-node_position[:,1], node_position[:,0]))

print('Node Coordinates and Temperatures:')
for count, idx in enumerate(sort_idx):
    print(f'Node {count+1:2d}: (x = {node_position[idx,0]:.4f}, y = {node_position[idx,1]:.4f}) --> T = {d[idx]:.4f}')

print(f"Max temperature: {d[sort_idx].max():.4f}")
print(f"Min temperature: {d[sort_idx].min():.4f}")

end_time = time()
print("Elapsed time: %.3f sec" % (end_time - start_time))

# رسم Q2: رسم شبکه به صورت کامل ممکن است نیاز به تنظیم داشته باشد (رسم هر سلول با ۹ گره)
plt.figure(figsize=(8, 5))
plt.scatter(node_position[:, 0], node_position[:, 1], c=d, cmap='jet', marker='o')
plt.xlabel('$x$ [m]', fontsize=15)
plt.ylabel('$y$ [m]', fontsize=15)
plt.colorbar(label="Temperature [°C]")
plt.title(f"2D Heat Conduction Result ({el} FEM, MATLAB-style output)")
plt.tight_layout()
plt.show()
end_time = time()
print("Elapsed time: %.3f sec" % (end_time - start_time))
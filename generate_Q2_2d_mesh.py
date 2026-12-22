import numpy as np

def generate_Q2_2d_mesh(L, Nel):
    n = int(np.sqrt(Nel))
    x_spacing = np.linspace(0, L, n*2 + 1)
    y_spacing = np.linspace(0, L, n*2 + 1)
    xx, yy = np.meshgrid(x_spacing, y_spacing)
    yy = np.flipud(yy)
    node_idx = np.arange(0, xx.size).reshape(xx.shape)
    elemental_node_idx = np.zeros((Nel, 9), dtype=int)
    kk = 0
    for j in range(n):
        for i in range(n):
            # دقیقا مانند MATLAB
            tmp_node_idx = node_idx[2*i:2*i+3, 2*j:2*j+3]
            idx = [
                tmp_node_idx[2,0], # SW
                tmp_node_idx[2,2], # NW
                tmp_node_idx[0,2], # NE
                tmp_node_idx[0,0], # SE
                tmp_node_idx[2,1], # W
                tmp_node_idx[1,2], # N
                tmp_node_idx[0,1], # E
                tmp_node_idx[1,0], # S
                tmp_node_idx[1,1]  # C
            ]
            elemental_node_idx[kk,:] = idx
            kk += 1
    node_position = np.zeros((node_idx.size, 2))
    for i in range(node_position.shape[0]):
        node_position[i, 0] = xx.ravel()[i]
        node_position[i, 1] = yy.ravel()[i]
    tol = 1e-12
    boundary_node_idx = {
        'W': np.where(np.isclose(node_position[:,0], 0, atol=tol))[0],
        'E': np.where(np.isclose(node_position[:,0], L, atol=tol))[0],
        'S': np.where(np.isclose(node_position[:,1], 0, atol=tol))[0],
        'N': np.where(np.isclose(node_position[:,1], L, atol=tol))[0]
    }
    boundary_element_idx_W = []
    boundary_element_idx_E = []
    boundary_element_idx_S = []
    boundary_element_idx_N = []
    for i in range(Nel):
        elem_nodes = elemental_node_idx[i, :]
        if np.any(np.isin(elem_nodes, boundary_node_idx['W'])):
            boundary_element_idx_W.append(i)
        if np.any(np.isin(elem_nodes, boundary_node_idx['E'])):
            boundary_element_idx_E.append(i)
        if np.any(np.isin(elem_nodes, boundary_node_idx['S'])):
            boundary_element_idx_S.append(i)
        if np.any(np.isin(elem_nodes, boundary_node_idx['N'])):
            boundary_element_idx_N.append(i)
    boundary_element_idx = {
        'W': np.unique(boundary_element_idx_W),
        'E': np.unique(boundary_element_idx_E),
        'S': np.unique(boundary_element_idx_S),
        'N': np.unique(boundary_element_idx_N)
    }
    dofs_per_cell = 9
    return dofs_per_cell, node_position, elemental_node_idx, boundary_node_idx, boundary_element_idx